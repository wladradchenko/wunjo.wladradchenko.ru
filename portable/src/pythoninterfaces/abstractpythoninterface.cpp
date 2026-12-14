/*
    SPDX-FileCopyrightText: 2022 Julius Künzel <julius.kuenzel@kde.org>

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "abstractpythoninterface.h"
#include "core.h"
#include "mainwindow.h"
#include "plugins/pluginmanager.h"

#include <KLocalizedString>
#include <KMessageBox>
#include <QAction>
#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QDebug>
#include <QGuiApplication>
#include <QMutex>
#include <QFileInfo>
#include <QHash>

#include <optional>
#include <QProcess>
#include <QStandardPaths>
#include <QtConcurrent/QtConcurrentRun>

static QMutex mutex;

namespace {
/** @brief One lock per environment, for the whole application.
 *
 * A plugin's environment can be asked to install from two places at once: its
 * settings page keeps an interface of its own, and the plugin manager makes
 * another when a plugin is imported or an assistant asks for it. Each guarded
 * itself and not the other, so two installers ran uv into one venv side by
 * side; one pulled packages out from under the other, and the application went
 * down with them. The lock is keyed by the interpreter, which names the venv. */
QMutex *venvInstallLock(const QString &python)
{
    static QMutex guard;
    static QHash<QString, QMutex *> locks;
    QMutexLocker locker(&guard);
    QMutex *&lock = locks[QFileInfo(python).absolutePath()];
    if (lock == nullptr) {
        lock = new QMutex;
    }
    return lock;
}

bool waitForPython(QProcess &process, const std::atomic_bool &cancelled)
{
    if (!process.waitForStarted()) {
        return false;
    }
    while (process.state() != QProcess::NotRunning) {
        if (cancelled.load()) {
            process.kill();
            process.waitForFinished();
            return false;
        }
        process.waitForFinished(100);
    }
    return process.exitStatus() == QProcess::NormalExit && process.exitCode() == 0;
}
} // namespace
static bool installInProgress;

PythonDependencyMessage::PythonDependencyMessage(QWidget *parent, AbstractPythonInterface *interface, bool setupErrorOnly)
    : KMessageWidget(parent)
    , m_interface(interface)
{
    setWordWrap(true);
    setCloseButtonVisible(false);
    if (m_interface->status() == AbstractPythonInterface::Installed) {
        hide();
    }
    setText(i18n("Check configuration"));
    m_installAction = new QAction(QIcon::fromTheme(QStringLiteral("download")), i18n("Install"), this);
    m_abortAction = new QAction(i18n("Abort installation"), this);
    addAction(m_installAction);
    connect(m_abortAction, &QAction::triggered, m_interface, &AbstractPythonInterface::abortScript);
    connect(m_interface, &AbstractPythonInterface::setupError, this, [&](const QString &message) {
        if (m_interface->m_installStatus == AbstractPythonInterface::NotInstalled) {
            removeAction(m_abortAction);
            m_installAction->setEnabled(true);
        }
        doShowMessage(message, KMessageWidget::Warning);
    });
    connect(m_interface, &AbstractPythonInterface::installStatusChanged, this, [&]() {
        switch (m_interface->status()) {
        case AbstractPythonInterface::Installed:
            hide();
            break;
        case AbstractPythonInterface::InProgress:
            setMessageType(KMessageWidget::Information);
            setText(i18n("Installing… please be patient, this can take several minutes"));
            m_installAction->setEnabled(false);
            addAction(m_abortAction);
            show();
            break;
        default:
            setMessageType(KMessageWidget::Warning);
            setText(i18n("Install plugin to use"));
            m_installAction->setEnabled(true);
            removeAction(m_abortAction);
            show();
            break;
        }
    });

    connect(m_interface, &AbstractPythonInterface::setupMessage, this,
            [&](const QString &message, int messageType) { doShowMessage(message, KMessageWidget::MessageType(messageType)); });

    if (!setupErrorOnly) {
        connect(m_interface, &AbstractPythonInterface::checkVersionsResult, this, [&](const QStringList &list) {
            removeAction(m_abortAction);
            if (list.isEmpty()) {
                if (m_interface->featureName().isEmpty()) {
                    doShowMessage(i18n("Everything is properly configured."), KMessageWidget::Positive);
                } else {
                    doShowMessage(i18n("%1 is properly configured.", m_interface->featureName()), KMessageWidget::Positive);
                }
            } else {
                if (m_interface->featureName().isEmpty()) {
                    doShowMessage(i18n("Everything is configured:<br>%1", list.join(QStringLiteral(", "))), KMessageWidget::Positive);
                } else {
                    doShowMessage(i18n("%1 is configured:<br>%2", m_interface->featureName(), list.join(QStringLiteral(", "))), KMessageWidget::Positive);
                }
            }
            m_installAction->setEnabled(false);
            Q_EMIT m_interface->venvSetupChanged();
        });

        connect(m_interface, &AbstractPythonInterface::dependenciesMissing, this, [&](const QStringList &messages) {
            m_installAction->setEnabled(true);
            removeAction(m_abortAction);
            m_installAction->setText(m_interface->installMessage());
            doShowMessage(messages.join(QStringLiteral("\n")), KMessageWidget::Warning);
        });

        connect(m_interface, &AbstractPythonInterface::proposeUpdate, this, [&](const QString &message) {
            // only allow upgrading python modules once
            m_installAction->setText(i18n("Check for update"));
            m_installAction->setEnabled(true);
            removeAction(m_abortAction);
            doShowMessage(message, KMessageWidget::Warning);
        });

        connect(m_interface, &AbstractPythonInterface::dependenciesAvailable, this, [&]() {
            if (!m_updated) {
                // only allow upgrading python modules once
                m_installAction->setEnabled(false);
                removeAction(m_abortAction);
            }
            if (text().isEmpty() && m_interface->status() == AbstractPythonInterface::Installed) {
                hide();
            }
        });

        connect(m_installAction, &QAction::triggered, this, [&]() {
            switch (m_interface->status()) {
            case AbstractPythonInterface::Unknown:
                m_interface->checkVenvConcurrently(false);
                break;
            case AbstractPythonInterface::NotInstalled:
            case AbstractPythonInterface::Broken:
                // Ask first, then leave: building the environment and fetching
                // the packages both take minutes, and neither belongs on the
                // thread that is supposed to be drawing the progress.
                if (m_interface->confirmInstall()) {
                    doShowMessage(i18n("Setting up the environment — this takes a few minutes…"), KMessageWidget::Information);
                    m_interface->checkVenvConcurrently(true);
                }
                break;
            case AbstractPythonInterface::MissingDependencies:
                if (m_interface->confirmInstall()) {
                    doShowMessage(i18n("Downloading the dependencies — this takes a few minutes…"), KMessageWidget::Information);
                    m_interface->installMissingDependencies();
                }
                break;
            case AbstractPythonInterface::InProgress:
                return;
            default:
                // upgrade
                if (m_updated) {
                    return;
                }
                m_updated = true;
                m_interface->updateDependencies();
                break;
            }
        });
    }
}

void PythonDependencyMessage::doShowMessage(const QString &message, KMessageWidget::MessageType messageType)
{
    if (message.isEmpty() && m_interface->status() == AbstractPythonInterface::Installed) {
        hide();
    } else {
        setMessageType(messageType);
        setText(message);
        show();
    }
}

void PythonDependencyMessage::checkAfterInstall()
{
    doShowMessage(i18n("Checking configuration…"), KMessageWidget::Information);
    // Listing what pip has installed shells out once per package; asking for it
    // synchronously froze the window right after a long install, which reads as
    // the application having died at the finish line.
    m_interface->checkDependenciesConcurrently();
}

QString AbstractPythonInterface::cudaRequirementsFor(const QString &baseRequirements)
{
    const double driver = PluginManager::driverCudaVersion();
    if (driver <= 0 || baseRequirements.isEmpty()) {
        return {}; // no usable card: the plain requirements bring a CPU torch
    }
    // Highest line the driver can still run. A wheel built for a newer CUDA
    // than the driver loads without complaint and then finds no device.
    const QDir folder = QFileInfo(baseRequirements).absoluteDir();
    const QStringList variants = folder.entryList({QStringLiteral("requirements-cuda*.txt")}, QDir::Files, QDir::Name);
    QString best;
    double bestVersion = 0;
    const QString prefix = QStringLiteral("requirements-cuda");
    double newestShipped = 0;
    for (const QString &variant : variants) {
        // requirements-cuda126.txt -> 126 -> 12.6
        QString digits = variant;
        digits.remove(0, prefix.length());
        digits.chop(4); // ".txt"
        bool ok = false;
        const int packed = digits.toInt(&ok);
        if (!ok || packed < 100) {
            continue;
        }
        const double version = packed / 10.0;
        newestShipped = qMax(newestShipped, version);
        if (version <= driver && version > bestVersion) {
            bestVersion = version;
            best = folder.absoluteFilePath(variant);
        }
    }

    // A driver newer than anything pinned here needs no pin at all: what pip
    // installs by default is built for the current CUDA, and forcing an older
    // line onto it would swap a working wheel for a slower one. The pins exist
    // for the machines the default has left behind, not for the ones ahead of
    // it.
    if (driver >= newestShipped && newestShipped > 0) {
        return {};
    }
    if (best.isEmpty()) {
        qWarning() << "no CUDA build here matches the driver's" << driver << "— falling back to the processor";
    }
    return best;
}

AbstractPythonInterface::AbstractPythonInterface(QObject *parent)
    : QObject{parent}
    , m_dependencies()
{
    addScript(QStringLiteral("checkpackages.py"));
    addScript(QStringLiteral("checkgpu.py"));
}

AbstractPythonInterface::~AbstractPythonInterface()
{
    stopJobs();
}

void AbstractPythonInterface::stopJobs()
{
    if (m_stopping.exchange(true)) {
        return;
    }
    Q_EMIT abortScript();
    m_setupJob.waitForFinished();
    m_packageJob.waitForFinished();
    if (m_watcher.isRunning()) {
        m_watcher.waitForFinished();
    }
    if (m_depsWatcher.isRunning()) {
        m_depsWatcher.waitForFinished();
    }
    if (m_versionWatcher.isRunning()) {
        m_versionWatcher.waitForFinished();
    }
}

const QString AbstractPythonInterface::getVenvPath()
{
    return QStringLiteral("venv");
}

const QString AbstractPythonInterface::getVenvBinPath()
{
#ifdef Q_OS_WIN
    const QString pythonPath = QStringLiteral("%1/Scripts/").arg(getVenvPath());
#else
    const QString pythonPath = QStringLiteral("%1/bin/").arg(getVenvPath());
#endif
    return pythonPath;
}

bool AbstractPythonInterface::rebuildVenv()
{
    QDir environment(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation));
    if (!environment.cd(getVenvPath()) || m_stopping.load()) {
        return false;
    }
    const QString python = systemPythonExec();
    if (python.isEmpty()) {
        return false;
    }

    QProcess process;
    process.setProcessChannelMode(QProcess::MergedChannels);
    const auto cancelled = std::make_shared<std::atomic_bool>(false);
    connect(this, &AbstractPythonInterface::abortScript, &process, [cancelled] { cancelled->store(true); }, Qt::DirectConnection);
    if (m_stopping.load()) {
        return false;
    }
    process.start(python, {QStringLiteral("-m"), QStringLiteral("venv"), QStringLiteral("--upgrade"), environment.absolutePath()});
    const bool repaired = waitForPython(process, *cancelled);
    const QString output = QString::fromUtf8(process.readAllStandardOutput()).trimmed();
    if (!output.isEmpty()) {
        Q_EMIT installFeedback(output);
    }
    return repaired;
}

void AbstractPythonInterface::deleteVenv()
{
    QDir pluginDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation));
    const QString binaryPath = getVenvPath();
    if (pluginDir.cd(binaryPath)) {
        if (pluginDir.dirName().contains(QLatin1String("venv")) && pluginDir.absolutePath().contains(QLatin1String("wunjo"))) {
            pluginDir.removeRecursively();
        }
        setStatus(NotInstalled);
        calculateVenvSize();
        Q_EMIT venvSetupChanged();
    }
}

AbstractPythonInterface::PythonExec AbstractPythonInterface::venvPythonExecs(bool checkPip)
{
    QDir pluginDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation));
    const QString binaryPath = getVenvBinPath();

    if (!pluginDir.cd(binaryPath)) {
        qDebug() << "Python venv binary folder" << binaryPath << "does not exist in" << pluginDir.absolutePath();
        return {};
    }

#ifdef Q_OS_WIN
    const QString pythonName = QStringLiteral("python");
    const QString pipName = QStringLiteral("pip");
#else
    const QString pythonName = QStringLiteral("python3");
    const QString pipName = QStringLiteral("pip3");
#endif

    const QStringList pythonPaths = {pluginDir.absolutePath()};

    QString pythonExe = QStandardPaths::findExecutable(pythonName, pythonPaths);
    if (pythonExe.isEmpty()) {
        // Try reinstalling the venv
        QFileInfo pyPath(pluginDir.absoluteFilePath(pythonName));
        if (pyPath.isSymLink()) {
            // To recreate the venv, python3 must be removed
            QFile::remove(pyPath.absoluteFilePath());
        }
        pluginDir.cdUp();
        QStringList args = {QStringLiteral("-m"), QStringLiteral("venv"), pluginDir.absolutePath(), QStringLiteral("--upgrade")};
        const QString sPython = systemPythonExec();
        Q_EMIT setupMessage(i18n("Corrupted plugin, trying to reinstall…"), KMessageWidget::Warning);
        QProcess envProcess;
        QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
        envProcess.setProcessEnvironment(env);
        envProcess.start(sPython, args);
        envProcess.waitForStarted();
        envProcess.waitForFinished(-1);
        if (envProcess.exitStatus() != QProcess::NormalExit) {
            Q_EMIT setupMessage(envProcess.readAllStandardError(), KMessageWidget::Warning);
        } else {
            Q_EMIT setupMessage(QString());
        }
    }
    pythonExe = QStandardPaths::findExecutable(pythonName, pythonPaths);
    QString pipExe;
    if (checkPip) {
        pipExe = QStandardPaths::findExecutable(pipName, pythonPaths);
    }

    return {pythonExe, pipExe};
}


namespace {

/** @brief @p path if an interpreter there actually runs, empty otherwise.
 *
 *  Existing is not enough. Contents/MacOS holds a Craft shim named like the
 *  interpreter that redirects to ../lib/Python.framework — a directory the
 *  packager never creates, because it puts the framework in Contents/Frameworks
 *  instead. The shim is a real Mach-O of the right name that exits 255 with
 *  "KShimgen: Failed to locate", and taking it on trust broke every plugin with
 *  an error about creating a virtual environment.
 */
QString runnablePython(const QString &path)
{
    if (path.isEmpty() || !QFileInfo::exists(path)) {
        return {};
    }
    QProcess probe;
    probe.start(path, {QStringLiteral("-c"), QString()});
    if (!probe.waitForFinished(10000) || probe.exitStatus() != QProcess::NormalExit || probe.exitCode() != 0) {
        return {};
    }
    return path;
}

/** @brief Where an interpreter called @p name might be, best first. */
QStringList pythonCandidates(const QString &name)
{
    QStringList candidates;
#ifdef Q_OS_MACOS
    // The interpreter the application ships, at its real location inside the
    // bundle. Newest version first, since the directory names sort that way.
    // Only here: this is a macOS packaging problem, and everywhere else the
    // search that has always worked is left exactly as it was.
    const QString appDir = QCoreApplication::applicationDirPath();
    const QDir versions(appDir + QStringLiteral("/../Frameworks/Python.framework/Versions"));
    const QStringList found = versions.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name | QDir::Reversed);
    for (const QString &version : found) {
        candidates << QDir::cleanPath(versions.absoluteFilePath(version + QStringLiteral("/bin/") + name));
    }
    candidates << QDir::cleanPath(appDir + QLatin1Char('/') + name);
#endif
    candidates << QStandardPaths::findExecutable(name);
    return candidates;
}

} // namespace

QString AbstractPythonInterface::systemPythonExec()
{
#ifdef Q_OS_WIN
    const QString pythonName = QStringLiteral("python");
#else
    QString pythonName = QStringLiteral("python3");
    for (auto i = m_dependencies.cbegin(), end = m_dependencies.cend(); i != end; ++i) {
        QFile deps(i.key());
        if (deps.open(QIODevice::ReadOnly)) {
            QTextStream in(&deps);
            if (!in.atEnd()) {
                const QString line = in.readLine();
                if (line.startsWith(QStringLiteral("#python"))) {
                    QStringList compatiblePython = line.section(QLatin1Char('#'), 1).split(QLatin1Char(','), Qt::SkipEmptyParts);
                    for (auto &p : compatiblePython) {
                        // The interpreter the application ships comes first —
                        // it is the build the plugin environments are made from,
                        // and inside a bundle it is on nobody's PATH — but only
                        // if it runs. See runnablePython above for what is
                        // otherwise picked up and why it is worse than nothing.
                        for (const QString &candidate : pythonCandidates(p)) {
                            const QString working = runnablePython(candidate);
                            if (!working.isEmpty()) {
                                return working;
                            }
                        }
                    }
                    setStatus(Broken);
                    Q_EMIT setupError(
                        i18n("Cannot find a compatible python version:\n%1\nPlease install it on your system.\n", line.section(QLatin1Char('#'), 1)));
                    return QString();
                    break;
                }
            }
        }
        deps.close();
    }
#endif
    const QString path = QStandardPaths::findExecutable(pythonName);
    if (path.isEmpty()) {
        setStatus(Broken);
        Q_EMIT setupError(i18n("Cannot find %1, please install it on your system.\n"
                               "If already installed, check it is installed in a directory "
                               "listed in PATH environment variable",
                               pythonName));
    }
    return path;
}

QString AbstractPythonInterface::uvExec()
{
    // Shipped beside the application binary; the PATH lookup covers the builds
    // that install it as an ordinary system package.
    static const QString path = []() {
        const QString bundled = QCoreApplication::applicationDirPath() + QStringLiteral("/uv")
#ifdef Q_OS_WIN
                                + QStringLiteral(".exe")
#endif
            ;
        if (QFileInfo::exists(bundled)) {
            return bundled;
        }
        return QStandardPaths::findExecutable(QStringLiteral("uv"));
    }();
    return path;
}

QString AbstractPythonInterface::uvCacheDir()
{
    const QString dir = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation) + QStringLiteral("/uv-cache");
    QDir().mkpath(dir);
    return dir;
}

QString AbstractPythonInterface::uvPythonDir()
{
    const QString dir = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation) + QStringLiteral("/uv-python");
    QDir().mkpath(dir);
    return dir;
}

QString AbstractPythonInterface::wantedPythonVersion()
{
    // One version for every platform, and deliberately not "whatever is
    // installed". Asked for nothing in particular uv takes the newest it can
    // find — 3.14 at the time of writing — and the wheels these plugins need do
    // not exist for it. The plugins themselves declare 3.10 or 3.11 in their
    // manifests, so 3.11 is the one they are all built against.
    //
    // Given a version rather than a path, uv uses a matching interpreter that
    // is already on the machine and downloads a standalone build only when
    // there is none. On a Linux runtime carrying a different version that means
    // one download of about thirty megabytes, once, in exchange for every
    // platform building environments against the same interpreter.
    return QStringLiteral("3.11");
}

bool AbstractPythonInterface::useSystemPython()
{
    return false;
}

bool AbstractPythonInterface::checkVenv(bool calculateSize, bool forceInstall)
{
    if (useSystemPython()) {
        return true;
    }
    if (installInProgress) {
        qDebug() << "...... ANOTHER INSTALL IN PROGRESS..";
        return false;
    }

    QMutexLocker bk(&mutex);

    QDir pluginDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation));
    QString binPath = getVenvBinPath();

    qDebug() << "++++++ \n\nCHECKING PYTHON PATH FROM: " << pluginDir.absolutePath() << ", FOLDER: " << binPath << ", FORCING INSTALL: " << forceInstall;

    if (pluginDir.exists(binPath)) {
        PythonExec execs = venvPythonExecs(true);
        if (execs.python.isEmpty() || !QFile::exists(execs.python)) {
            setStatus(Broken);
            Q_EMIT setupError(i18n("Cannot find python3 in the wunjo venv.\n"
                                   "Try to uninstall and then reinstall the plugin."));
            if (calculateSize) {
                Q_EMIT gotPythonSize(QString());
            }
            return false;
        }
        if (execs.pip.isEmpty() || !QFile::exists(execs.pip)) {
            Q_EMIT setupError(i18n("Cannot find pip3 in the wunjo venv.\n"
                                   "Try to uninstall and then reinstall the plugin."));
            if (calculateSize) {
                Q_EMIT gotPythonSize(QString());
            }
            setStatus(Broken);
            return false;
        }

        // Everything ok: calculate the size if requested and quit
        if (calculateSize) {
            calculateVenvSize();
        }
        if (!forceInstall) {
            setStatus(Installed);
            return true;
        }
    } else {
        // Venv folder not found
        setStatus(NotInstalled);
        if (calculateSize) {
            Q_EMIT gotPythonSize(QString());
        }
    }

    if (!forceInstall) {
        return false;
    }
    qDebug() << "================\n\nSTARTING INSTALL\n\n=========================";
    // Setup venv
    if (!setupVenv()) {
        // setup failed
        return false;
    }
    setStatus(InProgress);
    bk.unlock();
    return installMissingDependencies();
}

void AbstractPythonInterface::calculateVenvSize()
{
    QDir pluginDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation));
    if (pluginDir.cd(getVenvPath())) {
        QFuture<KIO::filesize_t> future = QtConcurrent::run(&MainWindow::fetchFolderSize, pCore->window(), pluginDir.absolutePath());
        QFutureWatcher<KIO::filesize_t> *watcher = new QFutureWatcher<KIO::filesize_t>(this);
        watcher->setFuture(future);
        connect(watcher, &QFutureWatcherBase::finished, this, [this, watcher] {
            KIO::filesize_t size = watcher->result();
            Q_EMIT gotPythonSize(KIO::convertSize(size));
            watcher->deleteLater();
        });
    } else {
        Q_EMIT gotPythonSize(QString());
    }
}

bool AbstractPythonInterface::checkSetup(bool requestInstall, bool *newInstall)
{
    PythonExec exes = venvPythonExecs(true);
    qDebug() << "::::: FOUND PYTHON EXECS: " << exes.python << exes.pip;
    if (!exes.python.isEmpty() && !exes.pip.isEmpty() && std::find(m_scripts.cbegin(), m_scripts.cend(), QString()) == m_scripts.cend()) {
        qDebug() << "//// SCRIPT VALUES: " << m_scripts.values();
        if (m_installStatus == Unknown) {
            setStatus(Installed);
        }
        return true;
    }
    if (!checkVenv(false, requestInstall)) {
        return false;
    }
    if (requestInstall) {
        *newInstall = true;
    }

    QMapIterator<QString, QString> i(m_scripts);
    while (i.hasNext()) {
        i.next();
        if (i.value().isEmpty()) {
            return false;
        }
    }
    return true;
}

bool AbstractPythonInterface::setupVenv()
{
    if (installInProgress) {
        return false;
    }
    // uv first, and asked for a *version* rather than for a path. Given one it
    // uses an interpreter already on the machine when it matches and fetches a
    // standalone build when none does, so there is nothing to find beforehand
    // and nothing to ship. That is what makes the macOS bundle possible at all:
    // Apple has shipped no Python since 12.3, /usr/bin/python3 is a stub that
    // offers to install the Command Line Tools, and packaging a Python
    // framework instead meant rewriting load commands inside somebody else's
    // binaries at package time — see the blueprint's history for how that went.
    //
    // Only when this build has no uv does it fall back to hunting for a system
    // interpreter, which is what every version before uv did.
    const QString uv = uvExec();
    QString pythonExec;
    if (uv.isEmpty()) {
        pythonExec = systemPythonExec();
        if (pythonExec.isEmpty()) {
            if (m_installStatus != Broken) {
                Q_EMIT setupError(i18n("Cannot find system python"));
            }
            return false;
        }
    }
    installInProgress = true;
    QDir pluginDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation));
    pluginDir.mkpath(QStringLiteral("."));

    QProcess envProcess;
    const auto cancelled = std::make_shared<std::atomic_bool>(false);
    connect(this, &AbstractPythonInterface::abortScript, &envProcess, [cancelled] { cancelled->store(true); }, Qt::DirectConnection);
    // For some reason, this fails in AppImage, but when extracting the Appimage it works...
    // No workaround found yet for AppImage
    QStringList args = {QStringLiteral("-m"), QStringLiteral("venv"), pluginDir.absoluteFilePath(getVenvPath())};
    QString creator = pythonExec;
    if (!uv.isEmpty()) {
        // The seed packages are asked for because everything downstream — the
        // dependency check, the settings pages — looks for a pip inside the
        // environment and would call it broken without one.
        creator = uv;
        args = {QStringLiteral("venv"), QStringLiteral("--seed"), QStringLiteral("--python"), wantedPythonVersion(),
                pluginDir.absoluteFilePath(getVenvPath())};
        QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
        env.insert(QStringLiteral("UV_CACHE_DIR"), uvCacheDir());
        // Anything uv fetches lands beside the environments rather than in the
        // user's home, so uninstalling the application takes it with it.
        env.insert(QStringLiteral("UV_PYTHON_INSTALL_DIR"), uvPythonDir());
        envProcess.setProcessEnvironment(env);
    }
    if (m_stopping.load()) {
        installInProgress = false;
        return false;
    }
    envProcess.start(creator, args);
    if (waitForPython(envProcess, *cancelled)) {
        PythonExec exes = venvPythonExecs(true);
        if (!exes.python.isEmpty() && !exes.pip.isEmpty()) {
            installPackage({QStringLiteral("importlib")});
            installInProgress = false;
            return true;
        }
    }
    m_installStatus = NotInstalled;
    // ERROR READ JOB OUTPUT
    QString errorLog = envProcess.readAllStandardOutput();
    errorLog.append(QStringLiteral("\n%1").arg(envProcess.readAllStandardError()));
    Q_EMIT setupError(i18n("Cannot create the python virtual environment:\n%1", errorLog));

    // Install failed, remove venv
    const QString venvPath = getVenvPath();
    if (pluginDir.cd(venvPath)) {
        if (pluginDir.dirName() == venvPath) {
            pluginDir.removeRecursively();
        }
    }
    installInProgress = false;
    Q_EMIT venvSetupChanged();
    return false;
}

const QString AbstractPythonInterface::locateScript(const QString &script)
{
    const QString path = QStandardPaths::locate(QStandardPaths::AppDataLocation, QStringLiteral("scripts/%1").arg(script));
    if (path.isEmpty()) {
        Q_EMIT setupError(i18n("The %1 script was not found, check your install.", script));
    }
    return path;
}

void AbstractPythonInterface::addDependency(const QString &pipname, const QString &purpose, bool optional)
{
    m_dependencies.insert(pipname, purpose);
    if (optional) {
        m_optionalDeps << pipname;
    }
}

void AbstractPythonInterface::addScript(const QString &script)
{
    m_scripts.insert(script, locateScript(script));
}

const QString AbstractPythonInterface::getScript(const QString &scriptName) const
{
    if (!m_scripts.contains(scriptName)) {
        return {};
    }
    return m_scripts.value(scriptName);
}

QFuture<bool> AbstractPythonInterface::checkDependenciesConcurrently(bool force)
{
    auto job = QtConcurrent::run(&AbstractPythonInterface::checkDependencies, this, force, false);
    m_depsJob = job;
    m_depsWatcher.setFuture(m_depsJob);
    return job;
}

void AbstractPythonInterface::checkVersionsConcurrently()
{
    m_versionJob = QtConcurrent::run(&AbstractPythonInterface::checkVersions, this, true);
    m_versionWatcher.setFuture(m_versionJob);
}

bool AbstractPythonInterface::checkDependencies(bool force, bool async)
{
    if (m_installStatus == InProgress || (!force && m_dependenciesChecked)) {
        // Don't check twice if dependencies are satisfied
        return true;
    }
    // Force check, reset flag
    m_missing.clear();
    m_optionalMissing.clear();
    // Check if venv is correctly installed
    PythonExec exes = venvPythonExecs(true);
    if (exes.python.isEmpty() || exes.pip.isEmpty()) {
        // Check if venv folder exists
        QDir pluginDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation));
        const QString binaryPath = getVenvPath();
        if (!pluginDir.exists(binaryPath)) {
            setStatus(NotInstalled);
            return false;
        }
        setStatus(Broken);
        return false;
    }
    const QString output = runPackageScript(QStringLiteral("--check"), false, false, force);
    QStringList missingDeps = output.split(QStringLiteral("Missing: "), Qt::SkipEmptyParts);
    QStringList outputMissing;
    for (auto &m : missingDeps) {
        outputMissing << m.simplified();
    }
    const QStringList deps = parseDependencies(m_dependencies.keys(), true);
    QStringList messages;
    if (!output.isEmpty()) {
        // We have missing dependencies
        for (const auto &i : deps) {
            if (outputMissing.contains(i)) {
                if (m_optionalDeps.contains(i)) {
                    m_optionalMissing << i;
                    continue;
                }
                m_missing.append(i);
                messages.append(xi18n("The <application>%1</application> python module is required.", i));
            }
        }
    }
    m_dependenciesChecked = true;
    if (messages.isEmpty()) {
        if (async) {
            checkVersionsConcurrently();
        } else {
            checkVersions(true);
        }
        Q_EMIT dependenciesAvailable();
    } else {
        messages.prepend(i18n("Using python from %1", exes.python));
        Q_EMIT dependenciesMissing(messages);
    }
    return false;
}

QStringList AbstractPythonInterface::missingDependencies(const QStringList &filter)
{
    if (filter.isEmpty()) {
        return m_missing;
    }
    QStringList filtered;
    for (const auto &item : filter) {
        if (m_missing.contains(item)) {
            filtered.append(item);
        }
    }
    return filtered;
};

bool AbstractPythonInterface::confirmInstall()
{
    if (KMessageBox::warningContinueCancel(pCore->window(),
                                           i18n("This requires an internet connection and will take several minutes\nto download all necessary "
                                                "dependencies. After that all processing will happen offline.")) != KMessageBox::Continue) {
        setStatus(NotInstalled);
        return false;
    }
    return true;
}

QFuture<bool> AbstractPythonInterface::checkVenvConcurrently(bool forceInstall)
{
    auto job = QtConcurrent::run([this, forceInstall]() { return checkVenv(false, forceInstall); });
    m_setupJob = job;
    return job;
}

bool AbstractPythonInterface::installMissingDependencies()
{
    setStatus(InProgress);
    runPackageScript(QStringLiteral("--install"), true);
    return true;
}

void AbstractPythonInterface::updateDependencies()
{
    runPackageScript(QStringLiteral("--upgrade"), true);
}

void AbstractPythonInterface::runConcurrentScript(const QString &script, QStringList args, bool feedback)
{
    if (m_dependencies.keys().isEmpty()) {
        qWarning() << "No dependencies specified";
        Q_EMIT setupError(i18n("Installation Issue: Cannot find dependency list for %1", featureName()));
        return;
    }
    if (!checkSetup()) {
        qWarning() << "setup error for script: " << script;
        return;
    }
    m_scriptJob = QtConcurrent::run(&AbstractPythonInterface::runScript, this, script, args, QString(), true, feedback);
    m_watcher.setFuture(m_scriptJob);
}

void AbstractPythonInterface::proposeMaybeUpdate(const QString &dependency, const QString &minVersion)
{
    checkVersions(false);
    const QString currentVersion = m_versions.value(dependency);
    if (currentVersion.isEmpty()) {
        Q_EMIT setupError(i18n("Error while checking version of module %1", dependency));
        return;
    }
    if (versionToInt(currentVersion) < versionToInt(minVersion)) {
        Q_EMIT proposeUpdate(i18n("At least version %1 of module %2 is required, "
                                  "but your current version is %3",
                                  minVersion, dependency, currentVersion));
    } else {
        Q_EMIT proposeUpdate(i18n("Please consider to update your setup."));
    }
}

int AbstractPythonInterface::versionToInt(const QString &version)
{
    QStringList v = version.split(QStringLiteral("."));
    return QT_VERSION_CHECK(v.length() > 0 ? v.at(0).toInt() : 0, v.length() > 1 ? v.at(1).toInt() : 0, v.length() > 2 ? v.at(2).toInt() : 0);
}

void AbstractPythonInterface::checkVersions(bool signalOnResult)
{
    QStringList deps = parseDependencies(m_dependencies.keys(), true);
    const QStringList output = runPackageScript(QStringLiteral("--details"), false, false).split(QLatin1Char('\n'));
    QMutexLocker locker(&m_versionsMutex);
    QStringList versionsText;
    for (auto &o : output) {
        if (o.contains(QLatin1String("=="))) {
            const QString package = o.section(QLatin1String("=="), 0, 0).toLower();
            if (deps.contains(package)) {
                QString version = o.section(QLatin1String("=="), 1);
                if (version == QLatin1String("missing")) {
                    version = i18nc("@item:intext indicates a missing dependency", "missing (optional)");
                }
                m_versions.insert(package, version);
                versionsText.append(QStringLiteral("<b>%1</b> %2").arg(package, version));
            }
        }
    }
    if (m_versions.isEmpty()) {
        Q_EMIT setupMessage(i18nc("@label:textbox", "No version information available."), KMessageWidget::Warning);
        qDebug() << "::: CHECKING DEPENDENCIES... NO VERSION INFO AVAILABLE";
        return;
    }
    if (signalOnResult) {
        Q_EMIT checkVersionsResult(versionsText);
    }
}

QStringList AbstractPythonInterface::parseDependencies(const QStringList deps, bool split)
{
    // Extract requirements files
    if (split == false) {
        return deps;
    }
    QStringList packages;
    QStringList reqFiles;
    for (auto &d : deps) {
        if (d.endsWith(QLatin1String(".txt"))) {
            reqFiles << d;
        } else {
            packages << d;
        }
    }
    for (auto &r : reqFiles) {
        // This is a requirements.txt file, read content
        QFile textFile(r);
        if (textFile.open(QIODevice::ReadOnly | QIODevice::Text)) {
            QTextStream textStream(&textFile);
            while (!textStream.atEnd()) {
                QString line = textStream.readLine();
                if (line.simplified().isEmpty())
                    continue;
                else if (line.contains(QLatin1Char(';')))
                    continue;
                else if (line.simplified().startsWith(QLatin1Char('-')))
                    // pip options (--index-url, --extra-index-url, -r …) steer the
                    // install; they are not packages and must never be checked for
                    continue;
                else if (!line.startsWith(QLatin1Char('#'))) {
                    if (line.contains(QLatin1Char('>'))) {
                        line = line.section(QLatin1Char('>'), 0, 0);
                    } else if (line.contains(QLatin1Char('<'))) {
                        line = line.section(QLatin1Char('<'), 0, 0);
                    } else if (line.contains(QLatin1Char('='))) {
                        line = line.section(QLatin1Char('='), 0, 0);
                    }
                    if (line.contains(QLatin1Char('#'))) {
                        line = line.section(QLatin1Char('#'), 1).simplified();
                    }
                    packages.append(line.simplified());
                }
            }
        }
    }
    return packages;
}

QString AbstractPythonInterface::runPackageScript(QString mode, bool concurrent, bool displayFeedback, bool forceInstall)
{
    if (m_dependencies.keys().isEmpty()) {
        qWarning() << "No dependencies specified";
        Q_EMIT setupError(i18n("Installation Issue: Cannot find dependency list for %1", featureName()));
        return {};
    }
    qDebug() << "=== CHECKING SETUP...";
    bool newInstall = false;
    if (!checkSetup(forceInstall, &newInstall)) {
        qDebug() << "=== CHECKING SETUP...NO!!!";
        return {};
    }
    qDebug() << "=== CHECKING SETUP...OK";
    bool installAction = mode.contains(QLatin1String("install")) || mode == QLatin1String("--upgrade");
    QStringList deps = parseDependencies(m_dependencies.keys(), !installAction);

    if (concurrent) {
        m_packageJob = QtConcurrent::run(&AbstractPythonInterface::runScript, this, QStringLiteral("checkpackages.py"), deps, mode, concurrent, displayFeedback);
        return {};
    } else {
        return runScript(QStringLiteral("checkpackages.py"), deps, mode, concurrent, displayFeedback);
    }
}

bool AbstractPythonInterface::installRequirements(QString reqFile)
{
    if (!QFile::exists(reqFile)) {
        Q_EMIT setupError(i18n("Installation issue: Cannot find %1 for %2", reqFile, featureName()));
        return false;
    }

    bool newInstall = false;
    if (!checkSetup(false, &newInstall)) {
        qDebug() << "=== CHECKING SETUP...NO!!!";
        return {};
    }
    qDebug() << "=== CHECKING SETUP...OK";

    const QStringList deps = {reqFile};
    m_packageJob = QtConcurrent::run(&AbstractPythonInterface::runScript, this, QStringLiteral("checkpackages.py"), deps, QStringLiteral("--force-install"), true, true);
    return true;
}

QString AbstractPythonInterface::installPackage(const QStringList packageNames)
{
    if (!checkSetup()) {
        return {};
    }
    return runScript(QStringLiteral("checkpackages.py"), packageNames, "--install", false, true);
}

const QStringList AbstractPythonInterface::listDependencies()
{
    return parseDependencies(m_dependencies.keys(), true);
}

QString AbstractPythonInterface::runScript(const QString &script, QStringList args, const QString &firstarg, bool concurrent, bool packageFeedback)
{
    const QString scriptpath = m_scripts.value(script);
    qDebug() << "=== CHECKING RUNNING SCRIPT: " << scriptpath;
    const QString pythonExe = venvPythonExecs().python;
    if (pythonExe.isEmpty()) {
        Q_EMIT setupError(i18n("Python exec not found"));
        return {};
    }
    if (scriptpath.isEmpty()) {
        Q_EMIT setupError(i18n("Failed to find script file %1", script));
        return {};
    }

    bool installAction = firstarg.contains(QLatin1String("install")) || firstarg == QLatin1String("--upgrade");

    if (concurrent && installAction) {
        Q_EMIT scriptStarted();
    }
    args = parseDependencies(args, !installAction);
    if (!firstarg.isEmpty()) {
        args.prepend(firstarg);
    }
    args.prepend(scriptpath);
    QProcess scriptJob;
    const auto cancelled = std::make_shared<std::atomic_bool>(false);
    connect(this, &AbstractPythonInterface::abortScript, &scriptJob, [cancelled] { cancelled->store(true); }, Qt::DirectConnection);
    if (installAction) {
        setStatus(InProgress);
        // checkpackages.py installs with whichever of the two it is handed. uv
        // is passed by path rather than found by the script: it belongs to this
        // application, not to whatever happens to be on the user's PATH.
        const QString uv = uvExec();
        if (!uv.isEmpty()) {
            QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
            env.insert(QStringLiteral("WUNJO_UV"), uv);
            env.insert(QStringLiteral("UV_CACHE_DIR"), uvCacheDir());
            scriptJob.setProcessEnvironment(env);
        }
    }

    if (packageFeedback) {
        if (concurrent) {
            scriptJob.setProcessChannelMode(QProcess::MergedChannels);
        }
        // The context is the process, not this: this object lives in the main
        // thread while the process lives in whichever thread runs the script, so
        // naming `this` made the handler run in the main thread and read the
        // same QProcess the worker was about to read below. Two threads in one
        // QIODevice buffer is undefined behaviour, and it showed: the ring
        // buffer would spin forever with the window frozen, or fall over
        // outright. It survived pip only because output arrived rarely enough
        // for the two rarely to meet; uv writes often, and it met every time.
        connect(&scriptJob, &QProcess::readyReadStandardOutput, &scriptJob, [this, &scriptJob]() {
            const QString processData = QString::fromUtf8(scriptJob.readAllStandardOutput());
            if (!processData.isEmpty()) {
                Q_EMIT installFeedback(processData.simplified());
            }
        });
    }

    // An install waits for any other install into the same environment to end
    // first; the second then finds most of its work already done.
    std::optional<QMutexLocker<QMutex>> venvLocker;
    if (installAction) {
        venvLocker.emplace(venvInstallLock(pythonExe));
    }
    if (m_stopping.load()) {
        return {};
    }
    scriptJob.start(pythonExe, args);
    qDebug() << "::: RUNNING SCRIPT: " << pythonExe << " = " << args;
    if (!waitForPython(scriptJob, *cancelled)) {
        const QString errorMessage = concurrent ? scriptJob.readAllStandardOutput() : scriptJob.readAllStandardError();
        Q_EMIT setupError(i18n("Error while running python3 script:\n %1\n%2", scriptpath, errorMessage));
        if (installAction) {
            setStatus(Broken);
        }
        return {};
    }

    if (concurrent && !packageFeedback) {
        const QString processData = QString::fromUtf8(scriptJob.readAllStandardOutput());
        Q_EMIT scriptFeedback(script, args, processData.split(QLatin1Char('\n'), Qt::SkipEmptyParts));
    }
    qDebug() << "// RAN CONCURRENT SCRIPT: " << concurrent << ", SCRIPT: " << script << ", firstARG: " << firstarg;
    if (installAction) {
        setStatus(Installed);
    }
    if (script.contains(QLatin1String("checkgpu.py")) || script.contains(QLatin1String("whisperquery")) || script.contains(QLatin1String("seamlessquery"))) {
        Q_EMIT concurrentScriptFinished(script, args);
    } else if (concurrent && installAction) {
        Q_EMIT scriptFinished(args);
    }
    return scriptJob.readAllStandardOutput();
}

bool AbstractPythonInterface::installInProcess() const
{
    return installInProgress;
}

bool AbstractPythonInterface::optionalDependencyAvailable(const QString &dependency) const
{
    return !m_optionalMissing.contains(dependency);
}

const QString AbstractPythonInterface::installMessage() const
{
    return i18n("Install missing dependencies");
}

void AbstractPythonInterface::setStatus(AbstractPythonInterface::InstallStatus status)
{
    if (m_installStatus != status) {
        m_installStatus = status;
        Q_EMIT installStatusChanged();
    }
}

AbstractPythonInterface::InstallStatus AbstractPythonInterface::status() const
{
    return m_installStatus;
}
