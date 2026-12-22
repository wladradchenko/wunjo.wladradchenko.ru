/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#include "pluginsettingstab.h"

#include "filedownloader.h"
#include "filedownloadjob.h"
#include "pluginabout.h"
#include "plugincatalog.h"
#include "pluginmanager.h"
#include "pluginpythonenv.h"

#include <KAboutData>
#include <KConfig>
#include <KConfigGroup>
#include <KIO/Global>
#include <KLocalizedString>
#include <QDesktopServices>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSet>
#include <algorithm>
#include <cmath>

namespace {
QVariantMap choice(const QString &label, const QString &value)
{
    return {{QStringLiteral("label"), label}, {QStringLiteral("value"), value}};
}

bool deletePath(const QString &path)
{
    const QFileInfo info(path);
    if (info.isSymLink()) {
        return QFile::remove(path);
    }
    return !info.exists() || (info.isDir() ? QDir(path).removeRecursively() : QFile::remove(path));
}
}

PluginSettingsTab::PluginSettingsTab(const PluginManifest &manifest, QObject *parent)
    : QObject(parent)
    , m_manifest(manifest)
    , m_environment(std::make_unique<PluginPythonEnv>(manifest), manifest.hasDependencies())
    , m_about(PluginAbout::html(manifest))
    , m_variant(PluginManager::selectedVariant(manifest))
{
    KConfig config(QStringLiteral("wunjopluginsrc"), KConfig::SimpleConfig);
    m_device = KConfigGroup(&config, manifest.id()).readEntry("device", QString());
    readDevices({});
    refreshParameters();
    refreshModels();
    connect(&PluginCatalog::instance(), &PluginCatalog::changed, this, &PluginSettingsTab::infoChanged);
    connect(&m_environment, &PluginEnvironmentSettings::ready, this, &PluginSettingsTab::probeDevices);
    connect(m_environment.pythonInterface(), &AbstractPythonInterface::scriptFeedback, this,
            [this](const QString &script, const QStringList &, const QStringList &output) {
                if (script == QLatin1String("checkgpu.py")) {
                    readDevices(output);
                }
            });
}

PluginSettingsTab::~PluginSettingsTab()
{
    for (const Transfer &transfer : std::as_const(m_jobs)) {
        if (transfer.job) {
            disconnect(transfer.job, nullptr, this, nullptr);
            transfer.job->kill();
        }
    }
}

void PluginSettingsTab::activate() { m_environment.activate(); }
bool PluginSettingsTab::busy() const { return m_environment.busy() || !m_jobs.isEmpty(); }
QVariantList PluginSettingsTab::parameters() const { return m_parameters; }
QVariantList PluginSettingsTab::devices() const { return m_devices; }
QVariantList PluginSettingsTab::modelRows() const { return m_models; }
QVariantList PluginSettingsTab::variants() const { return m_variants; }
QString PluginSettingsTab::modelMessage() const { return m_modelMessage; }

QString PluginSettingsTab::licenseText() const
{
    const auto license = KAboutLicense::byKeyword(m_manifest.license());
    return license.key() == KAboutLicense::Unknown || license.key() == KAboutLicense::Custom ? QString() : license.text();
}

QVariantMap PluginSettingsTab::info() const
{
    const auto update = PluginCatalog::instance().updateFor(m_manifest);
    const QString provider = m_manifest.kind() == QLatin1String("api") ? m_manifest.providerName() : QString();
    const QString recommendation = m_manifest.defaultVariant(PluginManager::gpuVramGb());
    return {{QStringLiteral("name"), m_manifest.name()}, {QStringLiteral("about"), m_about},
            {QStringLiteral("homepage"), m_manifest.homepage()}, {QStringLiteral("contact"), m_manifest.authorEmail()},
            {QStringLiteral("updateUrl"), update.url}, {QStringLiteral("provider"), provider},
            {QStringLiteral("browserSignIn"), !m_manifest.devicePage().isEmpty()},
            {QStringLiteral("accountPending"), m_accountPending}, {QStringLiteral("accountMessage"), m_accountMessage},
            {QStringLiteral("signupUrl"), m_manifest.providerSignupUrl()},
            {QStringLiteral("keyStored"), !provider.isEmpty() && !PluginManager::instance().apiKey(provider).isEmpty()},
            {QStringLiteral("device"), m_device}, {QStringLiteral("variant"), m_variant},
            {QStringLiteral("recommended"), m_manifest.variant(recommendation).label}};
}

QVariantList PluginSettingsTab::requirements() const
{
    QVariantList choices;
    for (const auto &version : m_manifest.requirementsVariants()) {
        auto item = choice(version.minDriverCuda > 0 ? i18n("CUDA %1", version.minDriverCuda) : i18n("Processor only"), version.file);
        item.insert(QStringLiteral("supported"), PluginManager::driverCudaVersion() >= version.minDriverCuda);
        choices.append(item);
    }
    return choices;
}

QVariantMap PluginSettingsTab::transfers() const
{
    QVariantMap result;
    for (auto it = m_jobs.cbegin(); it != m_jobs.cend(); ++it) {
        result.insert(it.key(), QVariantMap{{QStringLiteral("progress"), it->progress}, {QStringLiteral("paused"), it->paused},
                                          {QStringLiteral("detail"), it->detail}});
    }
    return result;
}

void PluginSettingsTab::refreshParameters()
{
    KConfig config(QStringLiteral("wunjopluginsrc"), KConfig::SimpleConfig);
    const KConfigGroup group(&config, m_manifest.id());
    QStringList sections;
    QHash<QString, QVariantList> rows;
    for (const auto &param : m_manifest.params()) {
        if (!rows.contains(param.group)) {
            sections.append(param.group);
        }
        rows[param.group].append(QVariantMap{{QStringLiteral("key"), param.key}, {QStringLiteral("label"), param.label.isEmpty() ? param.key : param.label},
                                             {QStringLiteral("group"), param.group}, {QStringLiteral("type"), param.type},
                                             {QStringLiteral("value"), group.readEntry(param.key, param.defaultValue)}, {QStringLiteral("options"), param.options},
                                             {QStringLiteral("filter"), param.filter}, {QStringLiteral("min"), param.min},
                                             {QStringLiteral("max"), param.max}, {QStringLiteral("step"), param.step}});
    }
    for (const QString &section : sections) {
        m_parameters.append(rows.value(section));
    }
}

void PluginSettingsTab::saveParameter(const QString &key, const QVariant &value)
{
    const auto params = m_manifest.params();
    const auto param = std::find_if(params.cbegin(), params.cend(), [&key](const PluginParam &item) { return item.key == key; });
    if (param == params.cend()) {
        return;
    }
    QVariant normalized = value.toString();
    if (param->type == QLatin1String("bool")) {
        normalized = value.toBool();
    } else if (param->type == QLatin1String("number")) {
        bool valid = false;
        const double number = value.toDouble(&valid);
        if (!valid || !std::isfinite(number)) {
            return;
        }
        normalized = qBound(qMin(param->min, param->max), number, qMax(param->min, param->max));
    } else if (param->type == QLatin1String("enum") && !param->options.contains(value.toString())) {
        return;
    }
    for (auto &entry : m_parameters) {
        auto row = entry.toMap();
        if (row.value(QStringLiteral("key")) == key && row.value(QStringLiteral("value")) != normalized) {
            writeSetting(key, normalized);
            row[QStringLiteral("value")] = normalized;
            entry = row;
            Q_EMIT parametersChanged();
            return;
        }
    }
}

void PluginSettingsTab::chooseFile(const QString &key, const QUrl &url)
{
    if (url.isLocalFile()) {
        saveParameter(key, url.toLocalFile());
    }
}

void PluginSettingsTab::requestAccount(bool disconnectAccount)
{
    if (m_accountPending || m_manifest.devicePage().isEmpty() || m_environment.busy()
        || (m_manifest.hasDependencies() && !m_environment.state().value(QStringLiteral("ready")).toBool())) {
        return;
    }
    m_accountPending = true;
    m_accountMessage.clear();
    Q_EMIT infoChanged();
    const auto mode = disconnectAccount ? PluginManager::AccountAction::Disconnect : PluginManager::AccountAction::Connect;
    const auto action = disconnectAccount ? QStringLiteral("disconnect") : QStringLiteral("connect");
    PluginManager::instance().queryPlugin(m_manifest.id(), {{QStringLiteral("action"), action}}, this,
        [this, disconnectAccount](bool ok, const QString &message, const QJsonObject &) {
            m_accountPending = false;
            m_accountMessage = message;
            if (ok && disconnectAccount) {
                Q_EMIT PluginManager::instance().accountChanged(m_manifest.id());
            }
            Q_EMIT infoChanged();
        }, mode);
}

void PluginSettingsTab::saveKey(const QString &value)
{
    const QString provider = m_manifest.providerName();
    if (m_manifest.kind() == QLatin1String("api") && !provider.isEmpty()) {
        PluginManager::instance().setApiKey(provider, value.trimmed());
        m_accountMessage.clear();
        Q_EMIT PluginManager::instance().accountChanged(m_manifest.id());
        Q_EMIT infoChanged();
    }
}

void PluginSettingsTab::setDevice(const QString &device)
{
    if (m_device == device) {
        return;
    }
    const bool offered = std::any_of(m_devices.cbegin(), m_devices.cend(), [&device](const QVariant &item) {
        return item.toMap().value(QStringLiteral("value")) == device;
    });
    if (offered) {
        m_device = device;
        writeSetting(QStringLiteral("device"), device);
        Q_EMIT infoChanged();
    }
}

void PluginSettingsTab::setVariant(const QString &variant)
{
    if (variant != m_variant && !m_manifest.variant(variant).id.isEmpty() && PluginManager::instance().variantReady(m_manifest, variant)) {
        m_variant = variant;
        writeSetting(QStringLiteral("variant"), variant);
        refreshModels();
    }
}

void PluginSettingsTab::writeSetting(const QString &key, const QVariant &value) const
{
    KConfig config(QStringLiteral("wunjopluginsrc"), KConfig::SimpleConfig);
    KConfigGroup(&config, m_manifest.id()).writeEntry(key, value);
    config.sync();
}

void PluginSettingsTab::useRequirements(const QString &file)
{
    const auto versions = m_manifest.requirementsVariants();
    if (std::any_of(versions.cbegin(), versions.cend(), [&file](const PluginRequirements &entry) { return entry.file == file; })) {
        m_environment.installRequirements(QDir(m_manifest.rootDir()).absoluteFilePath(file));
    }
}

void PluginSettingsTab::probeDevices()
{
    if (!m_manifest.requirementsVariants().isEmpty()) {
        m_environment.pythonInterface()->runConcurrentScript(QStringLiteral("checkgpu.py"), {});
    }
}

void PluginSettingsTab::readDevices(const QStringList &lines)
{
    QVariantList choices{choice(i18n("Automatic"), {})};
    QSet<QString> seen;
    for (const QString &line : lines) {
        const QString id = line.section(QLatin1Char('#'), 0, 0).simplified();
        if (line.contains(QLatin1Char('#')) && !id.isEmpty() && !seen.contains(id)) {
            choices.append(choice(line.section(QLatin1Char('#'), 1).simplified(), id));
            seen.insert(id);
        }
    }
    if (!m_device.isEmpty() && !seen.contains(m_device)) {
        choices.append(choice(m_device, m_device));
    }
    m_devices = std::move(choices);
    Q_EMIT infoChanged();
}

QString PluginSettingsTab::variantKey(const QString &id) { return QStringLiteral("variant:") + id; }

QList<PluginModel> PluginSettingsTab::weightsFor(const PluginVariant &variant) const
{
    auto weights = m_manifest.modelsFor(PluginManager::gpuVramGb(), PluginManager::gpuBackend(), variant.id);
    weights.removeIf([&variant](const PluginModel &model) { return model.variant != variant.id; });
    return weights;
}

void PluginSettingsTab::refreshModels()
{
    auto &manager = PluginManager::instance();
    m_downloads.clear();
    m_models.clear();
    m_variants.clear();
    const auto addRow = [this, &manager](const QString &key, const QString &label, const QString &group, const QList<PluginModel> &weights) {
        bool ready = true;
        bool incomplete = false;
        qint64 bytes = 0;
        qint64 partial = 0;
        for (const auto &model : weights) {
            const auto state = manager.modelState(m_manifest.id(), model);
            if (state != PluginManager::ModelReady) {
                ready = false;
                incomplete |= state == PluginManager::ModelIncomplete;
                partial += FileDownloader::resumableBytes(manager.downloadTarget(m_manifest.id(), model));
                if (!model.url.isEmpty()) {
                    bytes += qMax<qint64>(0, model.sizeMb) * 1024 * 1024;
                    m_downloads[key].append(model);
                }
            }
        }
        return QVariantMap{{QStringLiteral("key"), key}, {QStringLiteral("label"), label}, {QStringLiteral("group"), group},
                           {QStringLiteral("ready"), ready}, {QStringLiteral("downloadable"), m_downloads.contains(key)},
                           {QStringLiteral("resume"), partial > 0}, {QStringLiteral("size"), bytes > 0 ? KIO::convertSize(bytes) : QString()},
                           {QStringLiteral("status"), ready ? i18n("Installed") : partial > 0 ? i18n("%1 downloaded", KIO::convertSize(partial))
                                                           : incomplete ? i18n("Incomplete download") : QString()}};
    };
    QStringList optionalGroups;
    QHash<QString, QList<PluginModel>> optionalWeights;
    for (const auto &model : PluginManager::applicableModels(m_manifest)) {
        if (!model.variant.isEmpty()) {
            continue;
        }
        if (model.optional) {
            if (!optionalWeights.contains(model.group)) {
                optionalGroups.append(model.group);
            }
            optionalWeights[model.group].append(model);
        } else {
            m_models.append(addRow(QStringLiteral("file:") + model.name, model.name,
                                   model.group.isEmpty() ? i18n("Models") : i18n("Models — %1", model.group), {model}));
        }
    }
    for (const auto &group : optionalGroups) {
        m_models.append(addRow(QStringLiteral("optional:") + group, group.isEmpty() ? i18n("Optional") : group,
                               i18n("Optional models"), optionalWeights.value(group)));
    }
    QString firstInstalled;
    bool selectedInstalled = false;
    const double vram = PluginManager::gpuVramGb();
    for (const auto &variant : m_manifest.variants()) {
        QVariantMap row = addRow(variantKey(variant.id), variant.label, {}, weightsFor(variant));
        const bool ready = manager.variantReady(m_manifest, variant.id);
        const QString blocker = PluginManifest::variantBlocker(variant, vram);
        row.insert(QStringLiteral("id"), variant.id);
        row.insert(QStringLiteral("ready"), ready);
        row.insert(QStringLiteral("blocker"), blocker);
        row.insert(QStringLiteral("note"), variant.note);
        if (!blocker.isEmpty()) {
            m_downloads.remove(variantKey(variant.id));
            row.insert(QStringLiteral("downloadable"), false);
        }
        if (ready) {
            if (firstInstalled.isEmpty()) {
                firstInstalled = variant.id;
            }
            selectedInstalled |= (m_variant == variant.id);
        }
        m_variants.append(row);
    }
    if (!selectedInstalled && !firstInstalled.isEmpty()) {
        m_variant = firstInstalled;
        writeSetting(QStringLiteral("variant"), m_variant);
    }
    Q_EMIT modelsChanged();
    Q_EMIT infoChanged();
}

void PluginSettingsTab::startDownload(const QString &key)
{
    if (m_jobs.contains(key) || !m_downloads.contains(key)) {
        return;
    }
    const auto queue = m_downloads.value(key);
    qint64 bytes = 0;
    for (const auto &model : queue) {
        const QString target = PluginManager::instance().downloadTarget(m_manifest.id(), model);
        for (const auto &job : std::as_const(m_jobs)) {
            if (std::any_of(job.queue.cbegin(), job.queue.cend(), [&](const PluginModel &other) {
                    return PluginManager::instance().downloadTarget(m_manifest.id(), other) == target;
                })) {
                setModelMessage(i18n("A model file is already being downloaded."));
                return;
            }
        }
        bytes += qMax<qint64>(0, model.sizeMb) * 1024 * 1024;
    }
    if (const QString blocker = PluginManager::downloadBlocker(bytes); !blocker.isEmpty()) {
        setModelMessage(blocker);
        return;
    }
    setModelMessage({});
    Transfer transfer;
    transfer.queue = queue;
    m_jobs.insert(key, transfer);
    nextFile(key);
}

void PluginSettingsTab::nextFile(const QString &key)
{
    auto &transfer = m_jobs[key];
    if (transfer.done >= transfer.queue.size()) {
        finishDownload(key, {});
        return;
    }
    const PluginModel model = transfer.queue.at(transfer.done);
    const QString target = PluginManager::instance().downloadTarget(m_manifest.id(), model);
    if (!QDir().mkpath(QFileInfo(target).absolutePath())) {
        finishDownload(key, i18n("Could not create the folder for %1.", model.name));
        return;
    }
    auto *job = new FileDownloadJob(QUrl(model.url), target, this);
    transfer.job = job;
    transfer.detail.clear();
    connect(job, &KJob::percentChanged, this, [this, key](KJob *, unsigned long percent) {
        auto &transfer = m_jobs[key];
        transfer.progress = int((transfer.done * 100 + percent) / transfer.queue.size());
        Q_EMIT transfersChanged();
    });
    connect(job, &KJob::infoMessage, this, [this, key](KJob *, const QString &message) {
        m_jobs[key].detail = message;
        Q_EMIT transfersChanged();
    });
    connect(job, &KJob::result, this, [this, key, model, target](KJob *result) {
        m_jobs[key].job.clear();
        if (result->error()) {
            finishDownload(key, result->error() == KJob::KilledJobError ? QString() : i18n("Could not download %1: %2", model.name, result->errorString()));
            return;
        }
        auto &manager = PluginManager::instance();
        if (!model.unpack.isEmpty()) {
            QString error;
            const bool unpacked = manager.unpackModel(m_manifest.id(), model, target, &error);
            QFile::remove(target);
            if (!unpacked) {
                finishDownload(key, error);
                return;
            }
        } else if (manager.modelState(m_manifest.id(), model, true) != PluginManager::ModelReady) {
            QFile::remove(target);
            finishDownload(key, i18n("%1 arrived damaged. Download it again.", model.name));
            return;
        }
        ++m_jobs[key].done;
        nextFile(key);
    });
    Q_EMIT transfersChanged();
    job->start();
}

void PluginSettingsTab::finishDownload(const QString &key, const QString &error)
{
    m_jobs.remove(key);
    m_modelMessage = error;
    refreshModels();
    Q_EMIT transfersChanged();
}

void PluginSettingsTab::cancelDownload(const QString &key)
{
    if (const auto job = m_jobs.value(key).job) {
        job->kill(KJob::EmitResult);
    }
}

void PluginSettingsTab::pauseDownload(const QString &key)
{
    auto it = m_jobs.find(key);
    if (it != m_jobs.end() && it->job) {
        const bool changed = it->paused ? it->job->resume() : it->job->suspend();
        if (changed) {
            it->paused = !it->paused;
            Q_EMIT transfersChanged();
        }
    }
}

void PluginSettingsTab::setModelMessage(const QString &text)
{
    m_modelMessage = text;
    Q_EMIT modelsChanged();
}

void PluginSettingsTab::removeAllModels()
{
    if (!m_jobs.isEmpty()) {
        return;
    }
    QDir directory(PluginManager::instance().modelsDir(m_manifest.id()));
    bool removed = true;
    for (const QFileInfo &entry : directory.entryInfoList(QDir::Files | QDir::Dirs | QDir::NoDotAndDotDot | QDir::Hidden)) {
        removed = deletePath(entry.absoluteFilePath()) && removed;
    }
    m_modelMessage = removed ? QString() : i18n("Some model files could not be removed.");
    refreshModels();
}

bool PluginSettingsTab::removeWeight(const PluginModel &weight) const
{
    auto &manager = PluginManager::instance();
    const QString path = manager.modelPath(m_manifest.id(), weight);
    const QString target = manager.downloadTarget(m_manifest.id(), weight);
    const bool removed = deletePath(path);
    const bool targetRemoved = deletePath(target);
    QDir().rmdir(QFileInfo(path).absolutePath());
    return removed && targetRemoved;
}

void PluginSettingsTab::removeVariant(const QString &id)
{
    const auto variant = m_manifest.variant(id);
    if (variant.id.isEmpty() || !m_jobs.isEmpty()) {
        return;
    }
    QSet<QString> stillNeeded;
    for (const auto &other : m_manifest.variants()) {
        if (other.id != id && PluginManager::instance().variantReady(m_manifest, other.id)) {
            for (const auto &weight : weightsFor(other)) {
                stillNeeded.insert(weight.name);
            }
        }
    }
    bool removed = true;
    for (const auto &weight : weightsFor(variant)) {
        if (!stillNeeded.contains(weight.name)) {
            removed = removeWeight(weight) && removed;
        }
    }
    m_modelMessage = removed ? QString() : i18n("Some model files could not be removed.");
    refreshModels();
}

void PluginSettingsTab::openModelsFolder() const
{
    QDesktopServices::openUrl(QUrl::fromLocalFile(PluginManager::instance().modelsDir(m_manifest.id())));
}

void PluginSettingsTab::openLink(const QUrl &url) const
{
    if (url.scheme() == QLatin1String("https") || url.scheme() == QLatin1String("http") || url.scheme() == QLatin1String("mailto")) {
        QDesktopServices::openUrl(url);
    }
}
