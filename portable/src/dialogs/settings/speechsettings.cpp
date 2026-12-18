/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "speechsettings.h"

#include "core.h"
#include "mainwindow.h"
#include "plugins/filedownloadjob.h"
#include "plugins/pluginmanager.h"
#include "pythoninterfaces/speechtotextvosk.h"
#include "pythoninterfaces/speechtotextwhisper.h"
#include "wunjosettings.h"

#include <KArchiveDirectory>
#include <KIO/Global>
#include <KLocalizedString>
#include <KTar>
#include <KZip>

#include <QCryptographicHash>
#include <QDesktopServices>
#include <QDir>
#include <QFile>
#include <QMimeDatabase>
#include <QRegularExpression>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QtConcurrent/QtConcurrentRun>
#include <algorithm>
#include <utility>

namespace {
const QString whisperQuery = QStringLiteral("whisper/whisperquery.py");
const QString seamlessQuery = QStringLiteral("whisper/seamlessquery.py");
const QString seamlessRequirements = QStringLiteral("requirements-seamless.txt");
const QStringList cudaVersions{QStringLiteral("11.8"), QStringLiteral("12.4"), QStringLiteral("12.6"), QStringLiteral("12.8")};

QString dataFolder()
{
    return QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation);
}

QString automaticDevice()
{
    return i18n("Automatic");
}

QVariantMap choice(const QString &label, const QString &value)
{
    return {{QStringLiteral("label"), label}, {QStringLiteral("value"), value}};
}

bool isLocalName(const QString &name)
{
    return !name.isEmpty() && name != QStringLiteral(".") && name != QStringLiteral("..") && !name.contains(QLatin1Char('/'))
        && !name.contains(QLatin1Char('\\')) && !name.contains(QLatin1Char(':'));
}

bool safeModelArchive(const KArchiveDirectory &directory)
{
    for (const QString &name : directory.entries()) {
        const KArchiveEntry *entry = directory.entry(name);
        if (!entry || !isLocalName(name) || !entry->symLinkTarget().isEmpty()) {
            return false;
        }
        if (entry->isDirectory() && !safeModelArchive(*static_cast<const KArchiveDirectory *>(entry))) {
            return false;
        }
    }
    return true;
}

QString importVoskArchive(const QString &archivePath, const QString &target)
{
    const QMimeType type = QMimeDatabase().mimeTypeForFile(archivePath);
    std::unique_ptr<KArchive> archive;
    if (type.inherits(QStringLiteral("application/zip"))) {
        archive = std::make_unique<KZip>(archivePath);
    } else {
        archive = std::make_unique<KTar>(archivePath);
    }
    if (!archive->open(QIODevice::ReadOnly) || !archive->directory() || !safeModelArchive(*archive->directory())) {
        return i18n("Cannot open the model archive.");
    }
    if (!QDir().mkpath(target)) {
        return i18n("Cannot access dictionary folder.");
    }
    QTemporaryDir staging(QDir(target).filePath(QStringLiteral(".wunjo-import-XXXXXX")));
    if (!staging.isValid() || !archive->directory()->copyTo(staging.path())) {
        return i18n("Cannot extract the model archive.");
    }

    const auto models = SpeechToTextVosk::modelsInFolder(staging.path());
    if (models.isEmpty()) {
        return i18n("The archive contains no VOSK model.");
    }
    const QDir destination(target);
    for (const QString &name : models) {
        if (destination.exists(name)) {
            return i18n("The model %1 is already installed.", name);
        }
    }
    QStringList installed;
    for (const QString &name : models) {
        if (!QDir().rename(staging.filePath(name), destination.filePath(name))) {
            for (const QString &installedName : std::as_const(installed)) {
                QDir().rename(destination.filePath(installedName), staging.filePath(installedName));
            }
            return i18n("Cannot install the model %1.", name);
        }
        installed.append(name);
    }
    return {};
}

bool fileMatches(const QString &path, const QByteArray &checksum)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        return false;
    }
    QCryptographicHash hash(QCryptographicHash::Sha256);
    return hash.addData(&file) && hash.result().toHex() == checksum;
}
} // namespace

SpeechSettings::SpeechSettings(QObject *parent)
    : QObject(parent)
    , m_vosk(std::make_unique<SpeechToTextVosk>())
    , m_whisper(std::make_unique<SpeechToTextWhisper>())
{
    m_hasGpu = WunjoSettings::whisperDevice().startsWith(QLatin1String("cuda")) || PluginManager::driverCudaVersion() > 0;
    m_recommendedModel = m_hasGpu ? QStringLiteral("turbo") : QStringLiteral("small");
    const auto languages = m_whisper->speechLanguages();
    for (auto language = languages.cbegin(); language != languages.cend(); ++language) {
        m_languages.append(choice(language.key(), language.value()));
    }
    m_devices.append(choice(automaticDevice(), {}));
    m_saved = readSettings();
    m_settings = m_saved;
    if (!m_settings.value(QStringLiteral("device")).toString().isEmpty()) {
        const QString device = m_settings.value(QStringLiteral("device")).toString();
        m_devices.append(choice(device == QLatin1String("cpu") ? QStringLiteral("CPU") : device, device));
    }
    configureEngines();
    wireEngine(m_vosk.get());
    wireEngine(m_whisper.get());

    m_process.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_process, &QProcess::readyReadStandardOutput, this, &SpeechSettings::readProcess);
    connect(&m_process, &QProcess::finished, this, [this](int code, QProcess::ExitStatus result) {
        processFinished(result == QProcess::NormalExit && code == 0);
    });
    connect(&m_process, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) {
            appendLog(m_process.errorString());
            processFinished(false);
        }
    });
    connect(&m_deviceProbe, &QProcess::finished, this, [this](int code, QProcess::ExitStatus result) {
        if (result == QProcess::NormalExit && code == 0) {
            readDevices();
        }
    });
    connect(&m_hash, &QFutureWatcher<bool>::finished, this, [this] { hashChecked(m_hash.result()); });
    connect(&m_sizes, &QFutureWatcher<QVariantMap>::finished, this, [this] {
        m_locations = m_sizes.result();
        Q_EMIT modelsChanged();
        const QVariantMap folders{{QStringLiteral("whisper"), whisperFolder()}, {QStringLiteral("vosk"), voskFolder()},
                                  {QStringLiteral("translation"), m_whisper->modelFolder(false)}, {QStringLiteral("python"), environmentPath()}};
        for (auto folder = folders.cbegin(); folder != folders.cend(); ++folder) {
            if (m_locations.value(folder.key()).toMap().value(QStringLiteral("path")) != folder.value()) {
                refreshLocations();
                break;
            }
        }
    });
    connect(&m_dictionaryImport, &QFutureWatcher<QString>::finished, this, [this] {
        const QString error = m_dictionaryImport.result();
        if (error.isEmpty()) {
            refreshModels();
            publishModels();
            end(i18n("New dictionary installed."), Notice::Success);
        } else {
            end(error, Notice::Warning);
        }
    });

    refreshModels();
    if (systemPython() && isWhisper()) {
        probeDevices();
    }
}

SpeechSettings::~SpeechSettings()
{
    if (m_download) {
        disconnect(m_download, nullptr, this, nullptr);
        m_download->kill();
    }
    for (auto *process : {&m_process, &m_deviceProbe}) {
        disconnect(process, nullptr, this, nullptr);
        if (process->state() != QProcess::NotRunning) {
            process->kill();
            process->waitForFinished();
        }
    }
    m_hash.waitForFinished();
    m_sizes.waitForFinished();
    m_dictionaryImport.waitForFinished();
    m_vosk->stopJobs();
    m_whisper->stopJobs();
}

QVariantMap SpeechSettings::readSettings(bool defaults)
{
    auto *settings = WunjoSettings::self();
    QString python = defaults ? QString() : WunjoSettings::speech_system_python_path();
    if (python.isEmpty()) {
#ifdef Q_OS_WIN
        const auto executable = QStringLiteral("python");
#else
        const auto executable = QStringLiteral("python3");
#endif
        python = QStandardPaths::findExecutable(executable);
    }
    const QString engine = defaults ? settings->defaultSpeechEngineValue() : WunjoSettings::speechEngine();
    return {{QStringLiteral("whisper"), engine == QLatin1String("whisper")},
            {QStringLiteral("systemPython"), defaults ? settings->defaultSpeech_system_pythonValue() : WunjoSettings::speech_system_python()},
            {QStringLiteral("python"), python},
            {QStringLiteral("voskFolder"), defaults ? QString() : WunjoSettings::vosk_folder_path()},
            {QStringLiteral("model"), defaults ? settings->defaultWhisperModelValue() : WunjoSettings::whisperModel()},
            {QStringLiteral("language"), defaults ? QString() : WunjoSettings::whisperLanguage()},
            {QStringLiteral("device"), defaults ? settings->defaultWhisperDeviceValue() : WunjoSettings::whisperDevice()},
            {QStringLiteral("disableFp16"), defaults ? settings->defaultWhisperDisableFP16Value() : WunjoSettings::whisperDisableFP16()},
            {QStringLiteral("translate"), defaults ? settings->defaultWhisperTranslateValue() : WunjoSettings::whisperTranslate()}};
}

bool SpeechSettings::hasChanges() const
{
    return m_settings != m_saved;
}

bool SpeechSettings::isDefault() const
{
    return m_settings == readSettings(true);
}

void SpeechSettings::reset(bool defaults)
{
    if (busy()) {
        return;
    }
    m_saved = readSettings();
    m_settings = defaults ? readSettings(true) : m_saved;
    configureEngines();
    refreshModels();
    Q_EMIT settingsChanged();
    Q_EMIT statusChanged();
}

void SpeechSettings::apply()
{
    if (!hasChanges()) {
        return;
    }
    const QString engine = isWhisper() ? QStringLiteral("whisper") : QStringLiteral("vosk");
    const bool changedEngine = engine != WunjoSettings::speechEngine()
        || systemPython() != WunjoSettings::speech_system_python()
        || m_settings.value(QStringLiteral("python")).toString() != WunjoSettings::speech_system_python_path();

    WunjoSettings::setSpeechEngine(engine);
    WunjoSettings::setSpeech_system_python(systemPython());
    WunjoSettings::setSpeech_system_python_path(m_settings.value(QStringLiteral("python")).toString());
    WunjoSettings::setVosk_folder_path(m_settings.value(QStringLiteral("voskFolder")).toString());
    WunjoSettings::setWhisperModel(m_settings.value(QStringLiteral("model")).toString());
    WunjoSettings::setWhisperLanguage(m_settings.value(QStringLiteral("language")).toString());
    WunjoSettings::setWhisperDevice(m_settings.value(QStringLiteral("device")).toString());
    WunjoSettings::setWhisperDisableFP16(m_settings.value(QStringLiteral("disableFp16")).toBool());
    WunjoSettings::setWhisperTranslate(m_settings.value(QStringLiteral("translate")).toBool());
    WunjoSettings::self()->save();
    m_saved = m_settings;
    if (changedEngine) {
        Q_EMIT pCore->speechEngineChanged();
    }
    publishModels();
    Q_EMIT settingsChanged();
}

QVariantMap SpeechSettings::settings() const { return m_settings; }
QVariantList SpeechSettings::languages() const { return m_languages; }
QVariantList SpeechSettings::devices() const { return m_devices; }
QStringList SpeechSettings::whisperModels() const { return m_whisperModels; }
QStringList SpeechSettings::voskModels() const { return m_voskModels; }
QVariantMap SpeechSettings::locations() const { return m_locations; }
QString SpeechSettings::log() const { return m_log; }
QString SpeechSettings::recommendedModel() const { return m_recommendedModel; }
bool SpeechSettings::seamlessInstalled() const { return WunjoSettings::enableSeamless(); }
bool SpeechSettings::busy() const { return m_operation != Operation::Idle; }

QVariantMap SpeechSettings::status() const
{
    const bool usesManagedPython = !systemPython();
    const bool needsEnvironment = usesManagedPython && !QFileInfo(environmentPath()).isDir();
    return {{QStringLiteral("message"), m_message},
            {QStringLiteral("warning"), m_notice == Notice::Warning},
            {QStringLiteral("positive"), m_notice == Notice::Success},
            {QStringLiteral("needsEnvironment"), needsEnvironment},
            {QStringLiteral("canInstall"), usesManagedPython && m_canInstall},
            {QStringLiteral("canUpdate"), usesManagedPython && !needsEnvironment && m_canUpdate},
            {QStringLiteral("progress"), m_progress},
            {QStringLiteral("canAbort"), m_operation != Operation::Check && m_operation != Operation::Verify
                 && !(m_operation == Operation::Dictionary && m_dictionaryImport.isRunning())},
            {QStringLiteral("dependencies"), activeEngine()->listDependencies().join(QStringLiteral(", "))}};
}

QVariantList SpeechSettings::catalog() const
{
    QVariantList rows;
    rows.reserve(m_catalog.size());
    for (const Model &model : m_catalog) {
        QString label = model.name;
        label[0] = label.at(0).toUpper();
        rows.append(QVariantMap{{QStringLiteral("label"), label}, {QStringLiteral("name"), model.name},
                                {QStringLiteral("installed"), m_whisperModels.contains(model.name)},
                                {QStringLiteral("available"), model.availableOnCpu || m_hasGpu}});
    }
    return rows;
}

bool SpeechSettings::isWhisper() const { return m_settings.value(QStringLiteral("whisper")).toBool(); }
bool SpeechSettings::systemPython() const { return m_settings.value(QStringLiteral("systemPython")).toBool(); }

SpeechToText *SpeechSettings::activeEngine() const
{
    return isWhisper() ? static_cast<SpeechToText *>(m_whisper.get()) : static_cast<SpeechToText *>(m_vosk.get());
}

QString SpeechSettings::voskFolder() const
{
    const QString chosen = m_settings.value(QStringLiteral("voskFolder")).toString();
    return chosen.isEmpty() ? QDir(dataFolder()).absoluteFilePath(QStringLiteral("speechmodels")) : chosen;
}

QString SpeechSettings::whisperFolder() const
{
    return m_whisper->modelFolder();
}

QString SpeechSettings::environmentPath() const
{
    return QDir(dataFolder()).absoluteFilePath(m_whisper->getVenvPath());
}

QString SpeechSettings::localPath(const QUrl &url) const
{
    return url.toLocalFile();
}

QUrl SpeechSettings::folderUrl(const QString &path) const
{
    return QFileInfo(path).isDir() ? QUrl::fromLocalFile(path) : QUrl{};
}

void SpeechSettings::openFolder(const QString &path) const
{
    if (QFileInfo(path).isDir()) {
        QDesktopServices::openUrl(QUrl::fromLocalFile(path));
    }
}

void SpeechSettings::setSetting(const QString &key, const QVariant &value)
{
    if (busy() || !m_settings.contains(key) || m_settings.value(key) == value) {
        return;
    }
    m_settings[key] = value;
    Q_EMIT settingsChanged();
    if (key == QLatin1String("whisper") || key == QLatin1String("systemPython") || key == QLatin1String("python")) {
        configureEngines();
        m_canInstall = false;
        m_canUpdate = false;
        notice({}, Notice::Information);
        if (key != QLatin1String("python")) {
            if (!systemPython() && QFileInfo(environmentPath()).isDir()) {
                checkConfig();
            } else if (systemPython() && isWhisper()) {
                probeDevices();
            }
        }
    } else if (key == QLatin1String("voskFolder")) {
        refreshModels();
    }
}

void SpeechSettings::configureEngines()
{
    const QString path = m_settings.value(QStringLiteral("python")).toString();
    m_vosk->setPythonConfiguration(systemPython(), path);
    m_whisper->setPythonConfiguration(systemPython(), path);
}

void SpeechSettings::refreshModels()
{
    m_whisperModels = m_whisper->getInstalledModels();
    m_voskModels = SpeechToTextVosk::modelsInFolder(voskFolder());
    Q_EMIT modelsChanged();
    Q_EMIT catalogChanged();
    refreshLocations();
}

void SpeechSettings::publishModels()
{
    Q_EMIT pCore->speechModelUpdate(SpeechToTextEngine::EngineWhisper, m_whisperModels);
    Q_EMIT pCore->speechModelUpdate(SpeechToTextEngine::EngineVosk, m_vosk->getInstalledModels());
}

void SpeechSettings::refreshLocations()
{
    if (m_sizes.isRunning()) {
        return;
    }
    const QVariantMap folders{{QStringLiteral("whisper"), whisperFolder()}, {QStringLiteral("vosk"), voskFolder()},
                              {QStringLiteral("translation"), m_whisper->modelFolder(false)}, {QStringLiteral("python"), environmentPath()}};
    auto *window = pCore->window();
    m_sizes.setFuture(QtConcurrent::run([folders, window] {
        QVariantMap sizes;
        for (auto folder = folders.cbegin(); folder != folders.cend(); ++folder) {
            const QString path = folder.value().toString();
            const QString size = !path.isEmpty() && QFileInfo(path).isDir() ? KIO::convertSize(window->fetchFolderSize(path)) : QString();
            sizes.insert(folder.key(), QVariantMap{{QStringLiteral("path"), path}, {QStringLiteral("size"), size}});
        }
        return sizes;
    }));
}

void SpeechSettings::wireEngine(SpeechToText *engine)
{
    connect(engine, &SpeechToText::setupError, this, [this, engine](const QString &error) {
        if (engine == activeEngine() && busy()) {
            m_canInstall = engine->status() != AbstractPythonInterface::Installed;
            appendLog(error);
            end(m_cancelled ? i18n("Installation cancelled.") : error, Notice::Warning);
        }
    });
    using SetupMessageType = AbstractPythonInterface::SetupMessageType;
    connect(engine, &SpeechToText::setupMessage, this, [this, engine](const QString &message, SetupMessageType type) {
        if (engine == activeEngine() && !message.isEmpty()) {
            const bool warning = type == SetupMessageType::Warning;
            notice(message, warning ? Notice::Warning : Notice::Information);
            if (m_operation == Operation::Check && warning) {
                end(message, Notice::Warning);
            }
        }
    });
    connect(engine, &SpeechToText::installStatusChanged, this, [this, engine] {
        if (engine != activeEngine()) {
            return;
        }
        const auto status = engine->status();
        if (status == AbstractPythonInterface::NotInstalled || status == AbstractPythonInterface::Broken) {
            m_canInstall = !systemPython();
            if (m_operation == Operation::Check || m_operation == Operation::Packages) {
                end(m_cancelled ? i18n("Installation cancelled.") : i18n("Install the speech plugin to continue."), Notice::Warning);
            }
        }
    });
    connect(engine, &SpeechToText::checkVersionsResult, this, [this, engine](const QStringList &versions) {
        if (engine == activeEngine() && m_operation == Operation::Check) {
            appendLog(versions.join(QLatin1String(", ")).remove(QLatin1String("<b>")).remove(QLatin1String("</b>")));
        }
    });
    connect(engine, &SpeechToText::dependenciesMissing, this, [this, engine](const QStringList &messages) {
        if (engine != activeEngine() || m_operation != Operation::Check) {
            return;
        }
        m_canInstall = !systemPython();
        m_canUpdate = false;
        QString message = messages.join(QLatin1Char('\n'));
        message.remove(QLatin1String("<application>")).remove(QLatin1String("</application>"));
        end(message, Notice::Warning);
    });
    connect(engine, &SpeechToText::dependenciesAvailable, this, [this, engine] {
        if (engine == activeEngine() && m_operation == Operation::Check) {
            m_canInstall = false;
            const bool hasModel = !(isWhisper() ? m_whisperModels : m_voskModels).isEmpty();
            end(hasModel ? i18n("Speech recognition is ready.") : i18n("The Python configuration is ready."), Notice::Success);
            if (isWhisper()) {
                probeDevices();
            }
        }
    });
    connect(engine, &SpeechToText::proposeUpdate, this, [this, engine](const QString &message) {
        if (engine == activeEngine()) {
            m_canUpdate = !systemPython();
            notice(message, Notice::Information);
        }
    });
    connect(engine, &SpeechToText::installFeedback, this, [this, engine](const QString &log) {
        if (engine == activeEngine() && busy()) {
            appendLog(log);
        }
    });
    connect(engine, &SpeechToText::scriptFinished, this, [this, engine] {
        if (engine == activeEngine()) {
            finishPackages();
        }
    });
    connect(engine, &SpeechToText::venvSetupChanged, this, &SpeechSettings::refreshLocations);
}

void SpeechSettings::checkConfig()
{
    if (busy()) {
        return;
    }
    begin(Operation::Check, i18n("Checking configuration…"));
    if (systemPython() && !QFileInfo(m_settings.value(QStringLiteral("python")).toString()).isExecutable()) {
        end(i18n("Select an executable Python interpreter."), Notice::Warning);
        return;
    }
    if (!systemPython() && !QFileInfo(environmentPath()).isDir()) {
        m_canInstall = true;
        end(i18n("Python is not configured for speech recognition. Click Install plugin to continue."), Notice::Warning);
        return;
    }
    if (activeEngine()->venvPythonExecs(true).pip.isEmpty()) {
        m_canInstall = !systemPython();
        end(i18n("The Python installation is missing pip."), Notice::Warning);
        return;
    }
    activeEngine()->checkDependenciesConcurrently(true);
}

void SpeechSettings::probeDevices()
{
    if (m_deviceProbe.state() != QProcess::NotRunning) {
        m_deviceProbe.kill();
        m_deviceProbe.waitForFinished();
    }
    const QString script = m_whisper->getScript(QStringLiteral("checkgpu.py"));
    const QString python = m_whisper->venvPythonExecs().python;
    if (!script.isEmpty() && !python.isEmpty()) {
        m_deviceProbe.start(python, {script});
    }
}

void SpeechSettings::readDevices()
{
    QVariantList devices{choice(automaticDevice(), {})};
    const QString output = QString::fromUtf8(m_deviceProbe.readAllStandardOutput());
    for (const QString &line : output.split(QLatin1Char('\n'), Qt::SkipEmptyParts)) {
        const QString value = line.section(QLatin1Char('#'), 0, 0).simplified();
        const QString label = line.contains(QLatin1Char('#')) ? line.section(QLatin1Char('#'), 1).simplified() : value;
        if (!value.isEmpty()) {
            devices.append(choice(label, value));
        }
    }
    const QString current = m_settings.value(QStringLiteral("device")).toString();
    if (!current.isEmpty() && std::none_of(devices.cbegin(), devices.cend(), [&](const QVariant &device) {
            return device.toMap().value(QStringLiteral("value")).toString() == current;
        })) {
        devices.append(choice(current, current));
    }
    m_devices = std::move(devices);
    Q_EMIT modelsChanged();
}

void SpeechSettings::installDependencies()
{
    if (busy() || systemPython()) {
        return;
    }
    if (m_canUpdate) {
        begin(Operation::Upgrade, i18n("Updating the speech plugin…"));
        activeEngine()->updateDependencies();
    } else {
        begin(Operation::Packages, i18n("Installing the speech plugin…"));
        const auto status = activeEngine()->status();
        if (!QFileInfo(environmentPath()).isDir() || status == AbstractPythonInterface::Broken || status == AbstractPythonInterface::NotInstalled) {
            activeEngine()->checkVenvConcurrently(true);
        } else {
            activeEngine()->installMissingDependencies();
        }
    }
}

void SpeechSettings::uninstallWhisper()
{
    if (busy() || systemPython()) {
        return;
    }
    m_whisper->deleteVenv();
    refreshLocations();
    if (QFileInfo::exists(environmentPath())) {
        notice(i18n("The Python environment could not be removed. Check that you have permission to delete its folder."), Notice::Warning);
        return;
    }
    m_canInstall = true;
    m_canUpdate = false;
    notice(i18n("The speech plugin was uninstalled. Your downloaded models are still on disk."), Notice::Success);
}

void SpeechSettings::installSeamless()
{
    if (busy() || !isWhisper() || systemPython() || seamlessInstalled()) {
        return;
    }
    const QString requirements = QStandardPaths::locate(QStandardPaths::AppDataLocation, QStringLiteral("scripts/whisper/%1").arg(seamlessRequirements));
    if (requirements.isEmpty()) {
        notice(i18n("Cannot find the multilingual translation requirements."), Notice::Warning);
        return;
    }
    begin(Operation::SeamlessPackages, i18n("Installing multilingual translation dependencies…"));
    m_whisper->addDependency(requirements, {});
    m_whisper->installMissingDependencies();
}

int SpeechSettings::recommendedCuda() const
{
    const double driver = PluginManager::driverCudaVersion();
    for (int i = cudaVersions.size() - 1; i >= 0; --i) {
        if (driver >= cudaVersions.at(i).toDouble()) {
            return i;
        }
    }
    return -1;
}

void SpeechSettings::installCuda(int index)
{
    if (busy() || !isWhisper() || index < 0 || index >= cudaVersions.size()) {
        return;
    }
    QString version = cudaVersions.at(index);
    version.remove(QLatin1Char('.'));
    begin(Operation::Cuda, i18n("Installing GPU support…"));
    if (!m_whisper->installRequirements(QStringLiteral("requirements-cuda%1.txt").arg(version))) {
        end(i18n("GPU support could not be installed."), Notice::Warning);
    }
}

void SpeechSettings::finishPackages()
{
    if (m_operation == Operation::SeamlessPackages) {
        if (m_cancelled) {
            end(i18n("Installation cancelled."), Notice::Information);
            return;
        }
        m_operation = Operation::SeamlessModel;
        notice(i18n("Downloading multilingual model…"), Notice::Information);
        startProcess(seamlessQuery, {QStringLiteral("task=download")});
    } else if (m_operation == Operation::Packages || m_operation == Operation::Upgrade || m_operation == Operation::Cuda) {
        const bool cancelled = m_cancelled;
        end(cancelled ? i18n("Installation cancelled.") : i18n("Installation complete."), Notice::Information);
        refreshLocations();
        if (!cancelled) {
            checkConfig();
        }
    }
}

void SpeechSettings::loadCatalog(const QString &modelToInstall)
{
    if (busy()) {
        return;
    }
    m_requestedModel = modelToInstall;
    begin(Operation::Catalog, i18n("Checking available models…"));
    startProcess(whisperQuery, {QStringLiteral("task=list")});
}

const SpeechSettings::Model *SpeechSettings::findModel(const QString &id) const
{
    const auto match = std::find_if(m_catalog.cbegin(), m_catalog.cend(), [&id](const Model &model) { return model.name == id; });
    return match == m_catalog.cend() ? nullptr : &*match;
}

void SpeechSettings::downloadModel(const QString &name)
{
    const Model *model = findModel(name);
    if (busy() || !model || (!model->availableOnCpu && !m_hasGpu) || m_whisperModels.contains(name)) {
        return;
    }
    const QString folder = m_whisper->modelFolder(true, true);
    if (folder.isEmpty()) {
        notice(i18n("Cannot access the Whisper models folder."), Notice::Warning);
        return;
    }
    auto work = std::make_unique<QTemporaryDir>(QDir(folder).filePath(QStringLiteral(".wunjo-download-XXXXXX")));
    if (!work->isValid()) {
        notice(i18n("Cannot prepare the model download."), Notice::Warning);
        return;
    }
    m_workFiles = std::move(work);
    m_currentModel = name;
    begin(Operation::Model, i18n("Downloading %1…", name));
    startProcess(whisperQuery, {QStringLiteral("task=download"), QStringLiteral("model=%1").arg(name),
                               QStringLiteral("download_root=%1").arg(m_workFiles->path()), QStringLiteral("url=%1").arg(model->source.toString())});
}

void SpeechSettings::verifyModel(const QString &name)
{
    const Model *model = findModel(name);
    if (busy() || !model || !m_whisperModels.contains(name)) {
        return;
    }
    m_currentModel = name;
    begin(Operation::Verify, i18n("Checking model integrity…"));
    startHashCheck(*model, QDir(whisperFolder()).absoluteFilePath(model->source.fileName()));
}

void SpeechSettings::removeModel(const QString &name)
{
    const Model *model = findModel(name);
    if (busy() || !model || !m_whisperModels.contains(name)) {
        return;
    }
    const QString folder = whisperFolder();
    if (folder.isEmpty() || !QFile::remove(QDir(folder).absoluteFilePath(model->source.fileName()))) {
        notice(i18n("Cannot remove the model %1.", name), Notice::Warning);
        return;
    }
    refreshModels();
    publishModels();
    notice(i18n("The model %1 was removed.", name), Notice::Success);
}

void SpeechSettings::startProcess(const QString &script, const QStringList &arguments)
{
    QString path = m_whisper->getScript(script);
    if (path.isEmpty()) {
        path = QStandardPaths::locate(QStandardPaths::AppDataLocation, QStringLiteral("scripts/%1").arg(script));
    }
    const QString python = m_whisper->venvPythonExecs().python;
    if (path.isEmpty() || python.isEmpty()) {
        end(i18n("Configure Python before managing speech models."), Notice::Warning);
        return;
    }
    QStringList args = arguments;
    args.prepend(path);
    m_processOutput.clear();
    m_process.start(python, args);
}

void SpeechSettings::readProcess()
{
    const QByteArray output = m_process.readAllStandardOutput();
    if (m_operation == Operation::Catalog) {
        m_processOutput += output;
        return;
    }
    const QString text = QString::fromUtf8(output);
    static const QRegularExpression progress(QStringLiteral("(\\d+)\\s*%"));
    auto matches = progress.globalMatch(text);
    int latest = -1;
    while (matches.hasNext()) {
        latest = matches.next().capturedView(1).toInt();
    }
    if (latest >= 0) {
        setProgress(latest);
    }
    appendLog(text.trimmed());
}

bool SpeechSettings::parseCatalog()
{
    static const QRegularExpression checksum(QStringLiteral("^[a-f0-9]{64}$"));
    const auto lines = QString::fromUtf8(m_processOutput).split(QLatin1Char('\n'), Qt::SkipEmptyParts);
    const QStringList aliases{QStringLiteral("large-v1"), QStringLiteral("large-v2"), QStringLiteral("large-v3"), QStringLiteral("large-v3-turbo")};
    QList<Model> models;
    QStringList advertised;
    QStringList hashes;
    QString directory;
    for (const QString &line : lines) {
        const QString name = line.section(QLatin1Char(':'), 0, 0).trimmed();
        const QString value = line.section(QLatin1Char(':'), 1).trimmed();
        if (name == QLatin1String("root_folder")) {
            directory = value;
            continue;
        }
        const QUrl url(value);
        const QString file = url.fileName();
        const QString hash = url.path().section(QLatin1Char('/'), -2, -2);
        if (!isLocalName(name) || url.scheme() != QLatin1String("https") || !isLocalName(file) || !checksum.match(hash).hasMatch()) {
            continue;
        }
        advertised.append(QStringLiteral("%1=%2").arg(name, file));
        hashes.append(QStringLiteral("%1=%2").arg(file, hash));
        if (!aliases.contains(name)) {
            const QString size = name.section(QLatin1Char('.'), 0, 0);
            models.append({name, url, hash, size == QLatin1String("tiny") || size == QLatin1String("base") || size == QLatin1String("small")});
        }
    }
    if (models.isEmpty()) {
        return false;
    }
    m_catalog = std::move(models);
    if (WunjoSettings::whisperModelFolder().isEmpty() && QDir::isAbsolutePath(directory)) {
        WunjoSettings::setWhisperModelFolder(directory);
    }
    WunjoSettings::setWhisperAvailableModels(advertised);
    WunjoSettings::setWhisperAvailableModelsHash(hashes);
    WunjoSettings::self()->save();
    refreshModels();
    publishModels();
    return true;
}

void SpeechSettings::processFinished(bool success)
{
    readProcess();
    if (m_cancelled) {
        end(i18n("Download cancelled."), Notice::Information);
    } else if (!success) {
        if (m_operation == Operation::Catalog) {
            appendLog(QString::fromUtf8(m_processOutput).trimmed());
        }
        end(i18n("The model operation failed."), Notice::Warning);
    } else if (m_operation == Operation::Catalog) {
        const bool loaded = parseCatalog();
        const QString requested = std::exchange(m_requestedModel, {});
        end(loaded ? QString() : i18n("No Whisper models were found."), loaded ? Notice::Information : Notice::Warning);
        if (loaded && !requested.isEmpty()) {
            downloadModel(requested);
        }
    } else if (m_operation == Operation::Model) {
        if (const Model *model = findModel(m_currentModel)) {
            notice(i18n("Checking model integrity…"), Notice::Information);
            startHashCheck(*model, m_workFiles->filePath(model->source.fileName()));
        }
    } else if (m_operation == Operation::SeamlessModel) {
        WunjoSettings::setEnableSeamless(true);
        WunjoSettings::self()->save();
        refreshLocations();
        end(i18n("Multilingual translation installed."), Notice::Success);
    }
}

void SpeechSettings::startHashCheck(const Model &model, const QString &path)
{
    m_hash.setFuture(QtConcurrent::run(fileMatches, path, model.sha256.toLatin1()));
}

void SpeechSettings::hashChecked(bool valid)
{
    if (m_cancelled) {
        end(i18n("Download cancelled."), Notice::Information);
        return;
    }
    if (!valid) {
        end(i18n("The model failed its integrity check."), Notice::Warning);
        return;
    }
    if (m_operation == Operation::Verify) {
        end(i18n("The model passed its integrity check."), Notice::Success);
        return;
    }
    const Model *model = findModel(m_currentModel);
    const QString folder = whisperFolder();
    if (!model || folder.isEmpty() || !QFile::rename(m_workFiles->filePath(model->source.fileName()), QDir(folder).absoluteFilePath(model->source.fileName()))) {
        end(i18n("Cannot save the downloaded model."), Notice::Warning);
        return;
    }
    refreshModels();
    publishModels();
    end(i18n("The model was installed."), Notice::Success);
}

void SpeechSettings::addDictionary(const QString &path)
{
    if (busy() || path.trimmed().isEmpty()) {
        return;
    }
    const QString input = path.trimmed();
    const QUrl url = QUrl::fromUserInput(input, QDir::homePath(), QUrl::AssumeLocalFile);
    if (url.isLocalFile() && QFileInfo(url.toLocalFile()).isFile()) {
        begin(Operation::Dictionary, i18n("Extracting archive…"));
        finishDictionary(url.toLocalFile());
    } else if (url.scheme() == QLatin1String("https") || url.scheme() == QLatin1String("http")) {
        auto directory = std::make_unique<QTemporaryDir>();
        if (!directory->isValid() || !isLocalName(url.fileName())) {
            notice(i18n("Cannot prepare the model download."), Notice::Warning);
            return;
        }
        const QString destination = directory->filePath(url.fileName());
        m_workFiles = std::move(directory);
        auto *download = new FileDownloadJob(url, destination, this);
        m_download = download;
        begin(Operation::Dictionary, i18n("Downloading model…"));
        connect(download, &KJob::percentChanged, this, [this](KJob *, unsigned long progress) { setProgress(int(progress)); });
        connect(download, &KJob::result, this, [this, download] {
            m_download.clear();
            if (m_cancelled) {
                end(i18n("Download cancelled."), Notice::Information);
            } else if (download->error() != 0) {
                end(download->errorString(), Notice::Warning);
            } else {
                finishDictionary(download->destination());
            }
        });
        download->start();
    } else {
        notice(i18n("Choose a VOSK archive or enter its download URL."), Notice::Warning);
    }
}

void SpeechSettings::finishDictionary(const QString &archive)
{
    m_progress = -1;
    notice(i18n("Extracting archive…"), Notice::Information);
    m_dictionaryImport.setFuture(QtConcurrent::run(importVoskArchive, archive, voskFolder()));
    Q_EMIT statusChanged();
}

void SpeechSettings::removeDictionary(const QString &name)
{
    if (busy() || !isLocalName(name) || !m_voskModels.contains(name)) {
        return;
    }
    if (!m_settings.value(QStringLiteral("voskFolder")).toString().isEmpty()) {
        notice(i18n("Remove models in a custom folder using your file manager."), Notice::Warning);
        return;
    }
    const QString path = QDir(voskFolder()).absoluteFilePath(name);
    if (QFileInfo(path).isSymLink() || !QDir(path).removeRecursively()) {
        notice(i18n("Cannot remove the model %1.", name), Notice::Warning);
        return;
    }
    refreshModels();
    publishModels();
    notice(i18n("The model %1 was removed.", name), Notice::Success);
}

void SpeechSettings::abort()
{
    if (!busy() || m_operation == Operation::Check || m_operation == Operation::Verify || m_dictionaryImport.isRunning()) {
        return;
    }
    m_cancelled = true;
    if (m_download) {
        m_download->kill(KJob::EmitResult);
    } else if (m_process.state() != QProcess::NotRunning) {
        m_process.kill();
    } else if (!m_hash.isRunning()) {
        Q_EMIT activeEngine()->abortScript();
    }
}

void SpeechSettings::begin(Operation operation, const QString &message)
{
    m_operation = operation;
    m_cancelled = false;
    m_progress = -1;
    m_log.clear();
    Q_EMIT logChanged();
    notice(message, Notice::Information);
}

void SpeechSettings::end(const QString &message, Notice type)
{
    m_operation = Operation::Idle;
    m_progress = -1;
    m_workFiles.reset();
    notice(message, type);
}

void SpeechSettings::notice(const QString &message, Notice type)
{
    m_message = message;
    m_notice = type;
    Q_EMIT statusChanged();
}

void SpeechSettings::appendLog(const QString &text)
{
    if (!text.isEmpty()) {
        m_log.append(text + QLatin1Char('\n'));
        Q_EMIT logChanged();
    }
}

void SpeechSettings::setProgress(int value)
{
    const int progress = qBound(0, value, 100);
    if (m_progress != progress) {
        m_progress = progress;
        Q_EMIT statusChanged();
    }
}
