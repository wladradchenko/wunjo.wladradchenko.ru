/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#pragma once

#include "plugins/pluginmanager.h"

#include <QHash>
#include <QObject>
#include <QUrl>
#include <QVariant>

class ObjectDetectionSettings;
class PluginEnvironmentSettings;
class PluginSettingsTab;
class SpeechSettings;

class PluginsSettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QObject *speech READ speech CONSTANT)
    Q_PROPERTY(QObject *objectDetection READ objectDetection CONSTANT)
    Q_PROPERTY(QObject *mcp READ mcp CONSTANT)
    Q_PROPERTY(QObject *currentPlugin READ currentPlugin NOTIFY selectionChanged)
    Q_PROPERTY(QString currentPage READ currentPage NOTIFY selectionChanged)
    Q_PROPERTY(QVariantList entries READ entries NOTIFY entriesChanged)
    Q_PROPERTY(QVariantMap pendingImport READ pendingImport NOTIFY importChanged)
    Q_PROPERTY(QString message READ message NOTIFY messageChanged)

public:
    explicit PluginsSettings(QObject *parent = nullptr);
    QObject *speech() const;
    QObject *objectDetection() const;
    QObject *mcp() const;
    QObject *currentPlugin() const;
    QString currentPage() const;
    QVariantList entries() const;
    QVariantMap pendingImport() const;
    QString message() const;

    void checkSpeechDependencies();
    void applySettings();
    bool hasChanges() const;
    bool isDefault() const;
    void resetSettings(bool defaults = false);
    void setActiveTab(int index);
    void showPluginTab(const QString &pluginId);

    Q_INVOKABLE void selectPage(const QString &id);
    Q_INVOKABLE void setFilter(const QString &search, const QString &target);
    Q_INVOKABLE void inspectArchive(const QUrl &url);
    Q_INVOKABLE void discardImport();
    Q_INVOKABLE void importPlugin();
    Q_INVOKABLE void openRecommended(const QUrl &url);
    Q_INVOKABLE void openPluginFolder(const QString &id);
    Q_INVOKABLE void deletePlugin(const QString &id);

Q_SIGNALS:
    void filterRequested(const QString &target);
    void settingsChanged();
    void entriesChanged();
    void selectionChanged();
    void importChanged();
    void messageChanged();

private:
    struct Page {
        PluginSettingsTab *settings;
        QByteArray manifest;
        QString folder;
    };
    void updatePlugins();
    void refreshEntries();
    void notifyMessage(const QString &message);

    SpeechSettings *m_speech;
    ObjectDetectionSettings *m_objectDetection;
    PluginEnvironmentSettings *m_mcp;
    QHash<QString, Page> m_plugins;
    QString m_currentPage;
    QString m_search;
    QString m_target;
    QString m_message;
    QVariantList m_entries;
    PluginManager::ImportCandidate m_import;
};
