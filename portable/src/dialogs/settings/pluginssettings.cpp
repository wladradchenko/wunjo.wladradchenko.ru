/*
 * SPDX-FileCopyrightText: 2024 Jean-Baptiste Mardelle <jb@kdenlive.org>
 * SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
 */
#include "pluginssettings.h"

#include "chat/mcppythonenv.h"
#include "core.h"
#include "objectdetectionsettings.h"
#include "plugins/plugincatalog.h"
#include "plugins/pluginenvironmentsettings.h"
#include "plugins/pluginsettingstab.h"
#include "speechsettings.h"

#include <KLocalizedString>
#include <QDesktopServices>
#include <QDir>
#include <QFile>

namespace {
const QString speechPage = QStringLiteral("built-in:speech");
const QString objectDetectionPage = QStringLiteral("built-in:object-detection");
const QString mcpPage = QStringLiteral("built-in:mcp");

QByteArray readManifest(const QString &folder)
{
    QFile file(QDir(folder).filePath(QStringLiteral("plugin.json")));
    return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
}
}

PluginsSettings::PluginsSettings(QObject *parent)
    : QObject(parent)
    , m_speech(new SpeechSettings(this))
    , m_objectDetection(new ObjectDetectionSettings(this))
    , m_mcp(new PluginEnvironmentSettings(std::make_unique<McpPythonEnv>(), true, this))
    , m_currentPage(speechPage)
{
    connect(m_speech, &SpeechSettings::settingsChanged, this, &PluginsSettings::settingsChanged);
    connect(m_objectDetection, &ObjectDetectionSettings::settingsChanged, this, &PluginsSettings::settingsChanged);
    connect(&PluginManager::instance(), &PluginManager::pluginsChanged, this, &PluginsSettings::updatePlugins);
    connect(&PluginCatalog::instance(), &PluginCatalog::changed, this, &PluginsSettings::refreshEntries);
    updatePlugins();
    PluginCatalog::instance().refresh();
}

QObject *PluginsSettings::speech() const { return m_speech; }
QObject *PluginsSettings::objectDetection() const { return m_objectDetection; }
QObject *PluginsSettings::mcp() const { return m_mcp; }
QObject *PluginsSettings::currentPlugin() const { return m_plugins.value(m_currentPage).settings; }
QString PluginsSettings::currentPage() const { return m_currentPage; }
QVariantList PluginsSettings::entries() const { return m_entries; }
QString PluginsSettings::message() const { return m_message; }

QVariantMap PluginsSettings::pendingImport() const
{
    if (!m_import.valid()) {
        return {};
    }
    const auto &manifest = m_import.manifest;
    return {{QStringLiteral("name"), manifest.name()}, {QStringLiteral("version"), manifest.version()},
            {QStringLiteral("description"), manifest.description()}, {QStringLiteral("fields"), manifest.summaryFields()},
            {QStringLiteral("replace"), m_plugins.contains(manifest.id())}};
}

void PluginsSettings::updatePlugins()
{
    const auto manifests = PluginManager::instance().installedPlugins();
    QHash<QString, Page> updated;
    for (const auto &manifest : manifests) {
        const QString id = manifest.id();
        auto old = m_plugins.take(id);
        const auto contents = readManifest(manifest.rootDir());
        if (!old.settings || old.folder != manifest.rootDir() || old.manifest != contents) {
            if (old.settings) {
                old.settings->deleteLater();
            }
            old = {new PluginSettingsTab(manifest, this), contents, manifest.rootDir()};
        }
        updated.insert(id, std::move(old));
    }
    for (const auto &removed : std::as_const(m_plugins)) {
        removed.settings->deleteLater();
    }
    m_plugins = std::move(updated);
    if (auto *settings = m_plugins.value(m_currentPage).settings) {
        settings->activate();
    } else if (m_currentPage != speechPage && m_currentPage != objectDetectionPage && m_currentPage != mcpPage) {
        m_currentPage = speechPage;
    }
    refreshEntries();
    Q_EMIT selectionChanged();
}

void PluginsSettings::refreshEntries()
{
    const QString builtIn = i18nc("plugins that ship with the application", "Built in");
    const QString installed = i18nc("plugins the user added", "Installed");
    const QString recommended = i18nc("plugins offered on the website", "Recommended");
    const auto row = [this](const QString &id, const QString &name, const QStringList &targets, const QString &group) {
        if ((!m_search.isEmpty() && !name.contains(m_search, Qt::CaseInsensitive)) || (!m_target.isEmpty() && !targets.contains(m_target))) {
            return QVariantMap();
        }
        return QVariantMap{{QStringLiteral("id"), id}, {QStringLiteral("name"), name}, {QStringLiteral("group"), group}};
    };
    QVariantList builtInRows;
    QVariantList installedRows;
    const auto addStandard = [&row, &builtIn, &builtInRows](const QString &id, const QString &name, const QString &target) {
        auto entry = row(id, name, {target}, builtIn);
        if (!entry.isEmpty()) {
            builtInRows.append(entry);
        }
    };
    addStandard(speechPage, i18n("Speech To Text"), QStringLiteral("audio"));
    addStandard(objectDetectionPage, i18n("Object Detection"), QStringLiteral("video"));
    addStandard(mcpPage, i18n("MCP"), QStringLiteral("agent"));

    auto &manager = PluginManager::instance();
    for (const auto &manifest : manager.installedPlugins()) {
        const bool bundled = manager.isBundled(manifest.id());
        auto entry = row(manifest.id(), manifest.name(), manifest.targets(), bundled ? builtIn : installed);
        if (!entry.isEmpty()) {
            entry.insert(QStringLiteral("removable"), !bundled);
            entry.insert(QStringLiteral("update"), !PluginCatalog::instance().updateFor(manifest).id.isEmpty());
            (bundled ? builtInRows : installedRows).append(entry);
        }
    }
    m_entries = builtInRows + installedRows;
    const auto catalogue = PluginCatalog::instance().entries();
    const QString os = PluginManifest::currentOs();
    for (const auto &entry : catalogue) {
        if (m_plugins.contains(entry.id) || (!entry.os.isEmpty() && !entry.os.contains(os)) || !entry.fitsThisApp()) {
            continue;
        }
        QStringList targets = entry.topics;
        targets.replaceInStrings(QStringLiteral("agents"), QStringLiteral("agent"));
        targets.replaceInStrings(QStringLiteral("photo"), QStringLiteral("video"));
        auto available = row(entry.id, entry.name, targets, recommended);
        if (!available.isEmpty()) {
            available.insert(QStringLiteral("url"), entry.url);
            available.insert(QStringLiteral("description"), entry.description);
            m_entries.append(available);
        }
    }
    Q_EMIT entriesChanged();
}

void PluginsSettings::setFilter(const QString &search, const QString &target)
{
    if (m_search != search.trimmed() || m_target != target) {
        m_search = search.trimmed();
        m_target = target;
        refreshEntries();
    }
}

void PluginsSettings::selectPage(const QString &id)
{
    if (id != speechPage && id != objectDetectionPage && id != mcpPage && !m_plugins.contains(id)) {
        return;
    }
    m_currentPage = id;
    if (id == objectDetectionPage) {
        m_objectDetection->activate();
    } else if (id == mcpPage) {
        m_mcp->activate();
    } else if (auto *settings = m_plugins.value(id).settings) {
        settings->activate();
    }
    Q_EMIT selectionChanged();
}

void PluginsSettings::setActiveTab(int index)
{
    switch (index) {
    case 0: selectPage(speechPage); break;
    case 1: selectPage(objectDetectionPage); break;
    case 2: selectPage(mcpPage); break;
    default: break;
    }
}

void PluginsSettings::showPluginTab(const QString &id) { selectPage(id); }

void PluginsSettings::inspectArchive(const QUrl &url)
{
    notifyMessage({});
    discardImport();
    if (!url.isLocalFile()) {
        return;
    }
    auto candidate = PluginManager::instance().inspect(url.toLocalFile());
    if (candidate.sourceDir.isEmpty()) {
        notifyMessage(i18n("This file is not a readable plugin."));
    } else if (!candidate.valid()) {
        notifyMessage(i18n("This plugin cannot be installed.\n%1", candidate.manifest.errors().join(QLatin1Char('\n'))));
    } else if (!candidate.manifest.osSupported()) {
        notifyMessage(i18n("This plugin does not support %1.", PluginManifest::currentOs()));
    } else {
        m_import = std::move(candidate);
        Q_EMIT importChanged();
    }
}

void PluginsSettings::discardImport()
{
    m_import = {};
    Q_EMIT importChanged();
}

void PluginsSettings::importPlugin()
{
    if (!m_import.valid()) {
        return;
    }
    const auto candidate = std::exchange(m_import, {});
    const QString id = candidate.manifest.id();
    Q_EMIT importChanged();
    const auto existing = m_plugins.value(id);
    if (existing.settings && existing.settings->busy()) {
        notifyMessage(i18n("Wait for this plugin’s current operation before replacing it."));
        return;
    }
    QString error;
    if (!PluginManager::instance().install(candidate, &error)) {
        notifyMessage(i18n("Import failed: %1", error));
        return;
    }
    // An explicit replacement can keep the same manifest but change its files.
    if (existing.settings && m_plugins.value(id).settings == existing.settings) {
        m_plugins.take(id).settings->deleteLater();
    }
    updatePlugins();
    setFilter({}, {});
    selectPage(id);
}

void PluginsSettings::openRecommended(const QUrl &url)
{
    if (url.scheme() == QLatin1String("https") || url.scheme() == QLatin1String("http")) {
        pCore->openLink(url);
    }
}

void PluginsSettings::openPluginFolder(const QString &id)
{
    const auto manifest = PluginManager::instance().plugin(id);
    if (!manifest.id().isEmpty() && !PluginManager::instance().isBundled(id)) {
        QDesktopServices::openUrl(QUrl::fromLocalFile(manifest.rootDir()));
    }
}

void PluginsSettings::deletePlugin(const QString &id)
{
    const auto existing = m_plugins.value(id);
    if (!existing.settings || PluginManager::instance().isBundled(id)) {
        return;
    }
    if (existing.settings->busy()) {
        notifyMessage(i18n("Wait for this plugin’s current operation before deleting it."));
        return;
    }
    QString error;
    if (!PluginManager::instance().uninstall(id, &error)) {
        notifyMessage(error);
    }
}

void PluginsSettings::notifyMessage(const QString &message)
{
    m_message = message;
    Q_EMIT messageChanged();
}

void PluginsSettings::checkSpeechDependencies() { m_speech->checkConfig(); }
bool PluginsSettings::hasChanges() const { return m_speech->hasChanges() || m_objectDetection->hasChanges(); }
bool PluginsSettings::isDefault() const { return m_speech->isDefault() && m_objectDetection->isDefault(); }

void PluginsSettings::resetSettings(bool defaults)
{
    m_speech->reset(defaults);
    m_objectDetection->reset(defaults);
}

void PluginsSettings::applySettings()
{
    m_speech->apply();
    m_objectDetection->apply();
}
