/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#include "objectdetectionsettings.h"

#include "core.h"
#include "mainwindow.h"
#include "plugins/filedownloadjob.h"
#include "plugins/pluginmanager.h"
#include "wunjosettings.h"

#include <KIO/Global>
#include <KLocalizedString>
#include <QDesktopServices>
#include <QDir>
#include <QFile>
#include <QStandardPaths>
#include <QtConcurrent/QtConcurrentRun>
#include <algorithm>
#include <utility>

namespace {
const QStringList supportedCuda{QStringLiteral("11.8"), QStringLiteral("12.4"), QStringLiteral("12.6"), QStringLiteral("12.8")};

QVariantMap choice(const QString &label, const QString &value)
{
    return {{QStringLiteral("label"), label}, {QStringLiteral("value"), value}};
}

QStringList missingPackageMessages(const QStringList &messages)
{
    QStringList result;
    for (QString message : messages) {
        result.append(message.remove(QStringLiteral("<application>")).remove(QStringLiteral("</application>")));
    }
    return result;
}

QVariantMap storageLocation(MainWindow *window, const QString &path)
{
    if (!QFileInfo(path).isDir()) {
        return {};
    }
    return {{QStringLiteral("path"), path}, {QStringLiteral("size"), KIO::convertSize(window->fetchFolderSize(path))}};
}
} // namespace

ObjectDetectionSettings::ObjectDetectionSettings(QObject *parent)
    : QObject(parent)
    , m_saved(readSettings())
    , m_settings(m_saved)
    , m_catalog(SamInterface::modelCatalog())
    , m_modelFolder(m_sam.modelFolder())
    , m_environment(QDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation)).absoluteFilePath(m_sam.getVenvPath()))
{
    configurePython();
    readDevices({});

    connect(&m_sam, &SamInterface::setupError, this, [this](const QString &message) {
        if (!busy() || m_operation == Operation::Models) {
            return;
        }
        m_log.append(message + QLatin1Char('\n'));
        Q_EMIT logChanged();
        if (m_operation != Operation::Repair) {
            m_autoDownload = false;
            m_installSuggested = !systemPython();
            finish(m_cancelled ? i18n("Operation cancelled.") : i18n("Python setup failed. See the log for details."),
                   m_cancelled ? Notice::Information : Notice::Warning);
        }
    });
    connect(&m_sam, &SamInterface::installFeedback, this, [this](const QString &message) {
        m_log.append(message + QLatin1Char('\n'));
        Q_EMIT logChanged();
    });
    connect(&m_sam, &SamInterface::checkVersionsResult, this, [this](const QStringList &versions) {
        if (!versions.isEmpty()) {
            m_log.append(versions.join(QLatin1Char('\n')).remove(QStringLiteral("<b>")).remove(QStringLiteral("</b>")) + QLatin1Char('\n'));
            Q_EMIT logChanged();
        }
    });
    connect(&m_sam, &SamInterface::dependenciesAvailable, this, [this] {
        if (m_operation == Operation::Check) {
            pythonReady();
        }
    });
    connect(&m_sam, &SamInterface::dependenciesMissing, this, [this](const QStringList &messages) {
        if (m_operation == Operation::Check) {
            m_autoDownload = false;
            m_installSuggested = !systemPython();
            finish(missingPackageMessages(messages).join(QLatin1Char('\n')), Notice::Warning);
        }
    });
    connect(&m_sam, &SamInterface::scriptFinished, this, [this] {
        if (m_operation == Operation::Install || m_operation == Operation::Cuda) {
            checkPython();
        }
    });
    connect(&m_sam, &SamInterface::venvSetupChanged, this, &ObjectDetectionSettings::refreshStorage);
    connect(&m_check, &QFutureWatcher<bool>::finished, this, [this] {
        if (m_operation == Operation::Check) {
            m_autoDownload = false;
            m_installSuggested = !systemPython();
            finish(i18n("Python could not be checked. Check your interpreter and pip installation."), Notice::Warning);
        }
    });
    connect(&m_setup, &QFutureWatcher<bool>::finished, this, [this] {
        if (m_operation == Operation::Install && !m_setup.result()) {
            m_autoDownload = false;
            m_installSuggested = true;
            finish(m_cancelled ? i18n("Installation cancelled.") : i18n("Could not set up the plugin. Check its Python environment and try again."),
                   m_cancelled ? Notice::Information : Notice::Warning);
        }
    });
    connect(&m_repair, &QFutureWatcher<bool>::finished, this, [this] {
        if (m_repair.result()) {
            checkPython();
        } else {
            finish(m_cancelled ? i18n("Repair cancelled.") : i18n("The Python environment could not be repaired. See the log for details."),
                   m_cancelled ? Notice::Information : Notice::Warning);
        }
    });
    connect(&m_sizes, &QFutureWatcher<QVariantMap>::finished, this, [this] {
        m_storage = m_sizes.result();
        Q_EMIT storageChanged();
        if (std::exchange(m_storageDirty, false)) {
            refreshStorage();
        }
    });
    connect(&m_gpuProbe, &QProcess::finished, this, [this](int code, QProcess::ExitStatus exitStatus) {
        if (code == 0 && exitStatus == QProcess::NormalExit) {
            readDevices(QString::fromUtf8(m_gpuProbe.readAllStandardOutput()).split(QLatin1Char('\n'), Qt::SkipEmptyParts));
        }
    });
}

ObjectDetectionSettings::~ObjectDetectionSettings()
{
    if (m_download) {
        disconnect(m_download, nullptr, this, nullptr);
        m_download->kill();
    }
    if (m_gpuProbe.state() != QProcess::NotRunning) {
        m_gpuProbe.kill();
        m_gpuProbe.waitForFinished();
    }
    m_sam.stopJobs();
    m_repair.waitForFinished();
    m_sizes.waitForFinished();
}

QVariantMap ObjectDetectionSettings::readSettings(bool defaults)
{
    auto *config = WunjoSettings::self();
    QString python = defaults ? QString() : WunjoSettings::sam_system_python_path();
    if (python.isEmpty()) {
#ifdef Q_OS_WIN
        python = QStandardPaths::findExecutable(QStringLiteral("python"));
#else
        python = QStandardPaths::findExecutable(QStringLiteral("python3"));
#endif
    }
    return {{QStringLiteral("systemPython"), defaults ? config->defaultSam_system_pythonValue() : WunjoSettings::sam_system_python()},
            {QStringLiteral("python"), python},
            {QStringLiteral("model"), defaults ? QString() : WunjoSettings::samModelFile()},
            {QStringLiteral("device"), defaults ? config->defaultSamDeviceValue() : WunjoSettings::samDevice()},
            {QStringLiteral("offload"), defaults ? config->defaultSam_offload_videoValue() : WunjoSettings::sam_offload_video()}};
}

void ObjectDetectionSettings::activate()
{
    if (m_active) {
        return;
    }
    m_active = true;
    refreshModels();
    refreshStorage();
    if (systemPython() || environmentExists()) {
        checkConfiguration();
    }
}

bool ObjectDetectionSettings::hasChanges() const { return m_settings != m_saved; }
bool ObjectDetectionSettings::isDefault() const { return m_settings == readSettings(true); }
QVariantMap ObjectDetectionSettings::settings() const { return m_settings; }
QVariantList ObjectDetectionSettings::devices() const { return m_devices; }
QVariantMap ObjectDetectionSettings::storage() const { return m_storage; }
QString ObjectDetectionSettings::log() const { return m_log; }
QStringList ObjectDetectionSettings::cudaVersions() const { return supportedCuda; }
QString ObjectDetectionSettings::dependencies() { return m_sam.listDependencies().join(QStringLiteral(", ")); }
bool ObjectDetectionSettings::busy() const { return m_operation != Operation::Idle; }
bool ObjectDetectionSettings::systemPython() const { return m_settings.value(QStringLiteral("systemPython")).toBool(); }
bool ObjectDetectionSettings::environmentExists() const { return QFileInfo(m_environment).isDir(); }

int ObjectDetectionSettings::recommendedCuda() const
{
    const double version = PluginManager::driverCudaVersion();
    for (int index = supportedCuda.size() - 1; index >= 0; --index) {
        if (version >= supportedCuda.at(index).toDouble()) {
            return index;
        }
    }
    return -1;
}

QVariantMap ObjectDetectionSettings::status() const
{
    return {{QStringLiteral("busy"), busy()}, {QStringLiteral("ready"), m_pythonReady}, {QStringLiteral("hasEnvironment"), environmentExists()},
            {QStringLiteral("canInstall"), !systemPython() && (!environmentExists() || m_installSuggested)},
            {QStringLiteral("canCancel"), busy() && m_operation != Operation::Check}, {QStringLiteral("progress"), m_progress},
            {QStringLiteral("message"), m_message}, {QStringLiteral("warning"), m_notice == Notice::Warning},
            {QStringLiteral("positive"), m_notice == Notice::Success}};
}

void ObjectDetectionSettings::apply()
{
    if (!hasChanges()) {
        return;
    }
    WunjoSettings::setSam_system_python(systemPython());
    WunjoSettings::setSam_system_python_path(m_settings.value(QStringLiteral("python")).toString());
    WunjoSettings::setSamModelFile(m_settings.value(QStringLiteral("model")).toString());
    WunjoSettings::setSamDevice(m_settings.value(QStringLiteral("device")).toString());
    WunjoSettings::setSam_offload_video(m_settings.value(QStringLiteral("offload")).toBool());
    WunjoSettings::self()->save();
    m_saved = m_settings;
    Q_EMIT settingsChanged();
    Q_EMIT pCore->samConfigUpdated();
}

void ObjectDetectionSettings::reset(bool defaults)
{
    if (busy()) {
        m_pendingReset = defaults;
        return;
    }
    m_saved = readSettings();
    const QVariantMap restored = defaults ? readSettings(true) : m_saved;
    if (restored == m_settings) {
        return;
    }
    const bool pythonChanged = restored.value(QStringLiteral("systemPython")) != m_settings.value(QStringLiteral("systemPython"))
        || restored.value(QStringLiteral("python")) != m_settings.value(QStringLiteral("python"));
    m_settings = restored;
    if (pythonChanged) {
        configurePython();
    }
    Q_EMIT settingsChanged();
}

void ObjectDetectionSettings::setSetting(const QString &key, const QVariant &value)
{
    if (busy() || !m_settings.contains(key) || m_settings.value(key) == value) {
        return;
    }
    m_settings[key] = value;
    if (key == QLatin1String("systemPython") || key == QLatin1String("python")) {
        configurePython();
    }
    Q_EMIT settingsChanged();
}

void ObjectDetectionSettings::configurePython()
{
    if (m_gpuProbe.state() != QProcess::NotRunning) {
        m_gpuProbe.kill();
        m_gpuProbe.waitForFinished();
    }
    m_sam.setPythonConfiguration(systemPython(), m_settings.value(QStringLiteral("python")).toString());
    m_pythonReady = false;
    m_installSuggested = false;
    readDevices({});
    report({}, Notice::Information);
}

void ObjectDetectionSettings::checkConfiguration()
{
    if (!busy()) {
        checkPython();
    }
}

void ObjectDetectionSettings::checkPython()
{
    begin(Operation::Check, i18n("Checking the Object Detection configuration…"));
    m_pythonReady = false;
    if (!systemPython() && !environmentExists()) {
        finish(i18n("Install the plugin to set up Python for Object Detection."), Notice::Warning);
        return;
    }
    if (systemPython() && m_sam.venvPythonExecs(true).pip.isEmpty()) {
        finish(i18n("Choose a Python interpreter with pip, then check the configuration again."), Notice::Warning);
        return;
    }
    m_check.setFuture(m_sam.checkDependenciesConcurrently(true));
}

void ObjectDetectionSettings::pythonReady()
{
    m_pythonReady = true;
    m_installSuggested = false;
    refreshStorage();
    probeDevices();
    const bool download = std::exchange(m_autoDownload, false);
    finish(m_installed.isEmpty() ? i18n("Python is ready. Download a model to use Object Detection.") : i18n("Object Detection is ready."), Notice::Success);
    if (download && m_installed.isEmpty() && m_pythonReady) {
        downloadRecommendedModel();
    }
}

void ObjectDetectionSettings::probeDevices()
{
    const QString script = m_sam.getScript(QStringLiteral("checkgpu.py"));
    const QString python = m_sam.venvPythonExecs().python;
    if (m_gpuProbe.state() == QProcess::NotRunning && !script.isEmpty() && !python.isEmpty()) {
        m_gpuProbe.start(python, {script});
    }
}

void ObjectDetectionSettings::readDevices(const QStringList &output)
{
    QVariantList devices{choice(i18n("Automatic"), {})};
    QStringList values{QString()};
    for (const QString &line : output) {
        const QString value = line.section(QLatin1Char('#'), 0, 0).simplified();
        if (!value.isEmpty() && !values.contains(value)) {
            values.append(value);
            devices.append(choice(line.contains(QLatin1Char('#')) ? line.section(QLatin1Char('#'), 1).simplified() : value, value));
        }
    }
    const QString saved = m_settings.value(QStringLiteral("device")).toString();
    if (!values.contains(saved)) {
        devices.append(choice(saved == QLatin1String("cpu") ? QStringLiteral("CPU") : saved, saved));
    }
    m_devices = devices;
    Q_EMIT devicesChanged();
}

void ObjectDetectionSettings::installPlugin()
{
    if (busy() || systemPython()) {
        return;
    }
    m_autoDownload = true;
    begin(Operation::Install, i18n("Installing Object Detection…"));
    m_setup.setFuture(m_sam.checkVenvConcurrently(true));
}

void ObjectDetectionSettings::repairPlugin()
{
    if (busy() || systemPython() || !environmentExists()) {
        return;
    }
    begin(Operation::Repair, i18n("Repairing the Python environment…"));
    m_repair.setFuture(QtConcurrent::run([this] { return m_sam.rebuildVenv(); }));
}

void ObjectDetectionSettings::uninstallPlugin()
{
    if (busy() || systemPython() || !environmentExists()) {
        return;
    }
    m_sam.deleteVenv();
    refreshStorage();
    if (environmentExists()) {
        report(i18n("The Python environment could not be removed. Check the folder permissions."), Notice::Warning);
    } else {
        configurePython();
        report(i18n("Object Detection was uninstalled. Your downloaded models are still on disk."), Notice::Success);
    }
}

void ObjectDetectionSettings::installCuda(int index)
{
    if (busy() || !m_pythonReady || index < 0 || index >= supportedCuda.size()) {
        return;
    }
    QString version = supportedCuda.at(index);
    version.remove(QLatin1Char('.'));
    begin(Operation::Cuda, i18n("Installing GPU support…"));
    if (!m_sam.installRequirements(QStringLiteral("requirements-cuda%1.txt").arg(version))) {
        finish(i18n("GPU support could not be installed. See the log for details."), Notice::Warning);
    }
}

QString ObjectDetectionSettings::modelLabel(const QString &file)
{
    return QFileInfo(file).completeBaseName();
}

QVariantList ObjectDetectionSettings::models() const
{
    QVariantList result;
    for (const QString &path : m_installed) {
        result.append(choice(modelLabel(path), path));
    }
    return result;
}

QVariantList ObjectDetectionSettings::catalog() const
{
    QVariantList result;
    const QDir folder(m_modelFolder);
    for (const QString &link : m_catalog) {
        const QUrl url(link);
        const QString file = url.fileName();
        if (url.scheme() == QLatin1String("https") && file.endsWith(QLatin1String(".pt")) && !m_installed.contains(folder.absoluteFilePath(file))) {
            result.append(choice(modelLabel(file), file));
        }
    }
    return result;
}

void ObjectDetectionSettings::refreshModels()
{
    m_installed = m_sam.getInstalledModels();
    const QString model = m_settings.value(QStringLiteral("model")).toString();
    if (!m_installed.contains(model)) {
        const QString migrated = QDir(m_modelFolder).absoluteFilePath(QFileInfo(model).fileName());
        m_settings[QStringLiteral("model")] = m_installed.contains(migrated) ? migrated : m_installed.value(0);
        Q_EMIT settingsChanged();
    }
    Q_EMIT modelsChanged();
}

void ObjectDetectionSettings::downloadRecommendedModel()
{
    for (const QString &link : m_catalog) {
        const QString file = QUrl(link).fileName();
        if (file.endsWith(QLatin1String("_tiny.pt"))) {
            downloadModels({file});
            return;
        }
    }
}

void ObjectDetectionSettings::downloadModels(const QStringList &files)
{
    if (busy() || !m_pythonReady || files.isEmpty()) {
        return;
    }
    const auto available = catalog();
    for (const auto &row : available) {
        const QString name = row.toMap().value(QStringLiteral("value")).toString();
        if (files.contains(name)) {
            m_downloadQueue.append(name);
        }
    }
    if (!m_downloadQueue.isEmpty()) {
        begin(Operation::Models, i18n("Preparing the model downloads…"));
        downloadNextModel();
    }
}

void ObjectDetectionSettings::downloadNextModel()
{
    if (m_downloadQueue.isEmpty()) {
        finish(i18n("Model downloads are complete. Click Apply to use the selected model."), Notice::Success);
        return;
    }
    const QString file = m_downloadQueue.takeFirst();
    const auto matchingUrl = std::find_if(m_catalog.cbegin(), m_catalog.cend(), [&file](const QString &entry) { return QUrl(entry).fileName() == file; });
    if (matchingUrl == m_catalog.cend()) {
        m_downloadQueue.clear();
        finish(i18n("The selected model could not be found in the download catalog."), Notice::Warning);
        return;
    }
    const QUrl url(*matchingUrl);
    auto *job = new FileDownloadJob(url, QDir(m_modelFolder).absoluteFilePath(file), this);
    m_download = job;
    m_progress = -1;
    report(i18n("Downloading %1…", modelLabel(file)), Notice::Information);
    connect(job, &KJob::percentChanged, this, [this](KJob *, unsigned long value) {
        m_progress = int(value);
        Q_EMIT statusChanged();
    });
    connect(job, &KJob::result, this, [this, job] {
        m_download.clear();
        refreshModels();
        refreshStorage();
        if (m_cancelled || job->error()) {
            m_downloadQueue.clear();
            finish(m_cancelled ? i18n("Download cancelled.") : job->errorString(), m_cancelled ? Notice::Information : Notice::Warning);
        } else {
            downloadNextModel();
        }
    });
    job->start();
}

void ObjectDetectionSettings::removeModels()
{
    if (busy() || m_installed.isEmpty()) {
        return;
    }
    bool removedAll = true;
    for (const QString &path : std::as_const(m_installed)) {
        if (!QFile::remove(path)) {
            removedAll = false;
        }
    }
    refreshModels();
    refreshStorage();
    Q_EMIT pCore->samConfigUpdated();
    report(removedAll ? i18n("The models were removed. Use Download models to install them again.") : i18n("Some model files could not be removed."),
           removedAll ? Notice::Success : Notice::Warning);
}

void ObjectDetectionSettings::refreshStorage()
{
    if (!m_active) {
        return;
    }
    if (m_sizes.isRunning()) {
        m_storageDirty = true;
        return;
    }
    auto *window = pCore->window();
    m_sizes.setFuture(QtConcurrent::run([window, models = m_modelFolder, environment = m_environment] {
        return QVariantMap{{QStringLiteral("models"), storageLocation(window, models)},
                           {QStringLiteral("environment"), storageLocation(window, environment)}};
    }));
}

void ObjectDetectionSettings::cancelOperation()
{
    if (!busy() || m_operation == Operation::Check) {
        return;
    }
    m_cancelled = true;
    if (m_download) {
        m_download->kill(KJob::EmitResult);
    } else {
        Q_EMIT m_sam.abortScript();
    }
}

void ObjectDetectionSettings::openFolder(const QString &path) const
{
    if (QFileInfo(path).isDir()) {
        QDesktopServices::openUrl(QUrl::fromLocalFile(path));
    }
}

void ObjectDetectionSettings::choosePython(const QUrl &url)
{
    setSetting(QStringLiteral("python"), url.toLocalFile());
}

void ObjectDetectionSettings::begin(Operation operation, const QString &message)
{
    m_operation = operation;
    m_cancelled = false;
    m_progress = -1;
    if (operation != Operation::Check) {
        m_log.clear();
        Q_EMIT logChanged();
    }
    report(message, Notice::Information);
}

void ObjectDetectionSettings::finish(const QString &message, Notice notice)
{
    m_operation = Operation::Idle;
    m_progress = -1;
    report(message, notice);
    if (const auto pendingReset = std::exchange(m_pendingReset, std::nullopt)) {
        reset(*pendingReset);
    }
}

void ObjectDetectionSettings::report(const QString &message, Notice notice)
{
    m_message = message;
    m_notice = notice;
    Q_EMIT statusChanged();
}
