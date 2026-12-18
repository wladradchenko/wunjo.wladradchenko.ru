// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "definitions.h"
#include <QMap>
#include <QObject>
#include <memory>

class QQuickView;
class MiscSettings;
class ProjectDefaultsSettings;
class ProxySettings;
class TimelineSettings;
class ToolsSettings;
class PluginsSettings;
class AppearanceSettings;
class EnvironmentSettings;
class ColorsSettings;
class MediaSettings;
class JogSettings;
class TranscodeSettings;

class WunjoSettingsDialog : public QObject
{
    Q_OBJECT
    Q_PROPERTY(bool modified READ hasChanges NOTIFY changed)
    Q_PROPERTY(bool atDefaults READ isDefault NOTIFY changed)

public:
    WunjoSettingsDialog(QMap<QString, QString> actions, bool gpuAllowed, QObject *parent);
    ~WunjoSettingsDialog() override;
    static WunjoSettingsDialog *instance();
    void show();
    void showPage(Wunjo::ConfigPage page, int option);
    void showPluginTab(const QString &pluginId);
    void filterPlugins(const QString &target);
    void checkProfile();
    void updateExternalApps();

    Q_INVOKABLE void showHelp();
    Q_INVOKABLE void restoreDefaults();
    Q_INVOKABLE QString apply(bool close, const QString &page, bool restart);
    Q_INVOKABLE void cancel();

Q_SIGNALS:
    void changed();
    void settingsChanged();
    void doResetConsumer(bool fullReset);
    void updateLibraryFolder();
    void restartWunjo(bool resetConfig = false);
    void checkTabPosition();
    void resetView();
    void navigate(const QString &page, int option);

private:
    bool hasChanges() const;
    bool isDefault() const;

    MiscSettings *m_misc;
    ProjectDefaultsSettings *m_project;
    ProxySettings *m_proxy;
    TimelineSettings *m_timeline;
    ToolsSettings *m_tools;
    EnvironmentSettings *m_environment;
    ColorsSettings *m_colors;
    AppearanceSettings *m_appearance;
    PluginsSettings *m_plugins;
    MediaSettings *m_media;
    JogSettings *m_jog;
    TranscodeSettings *m_transcode;
    std::unique_ptr<QQuickView> m_view;
};
