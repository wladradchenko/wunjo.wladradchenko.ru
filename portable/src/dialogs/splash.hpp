/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "plugins/pluginmanager.h"
#include <QQmlApplicationEngine>
#include <QSet>

class QQmlComponent;

class Splash : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap pendingImport READ pendingImport NOTIFY importChanged)

public:
    Splash(const QString version, const QStringList urls, const QStringList profileIds, const QStringList profileNames, bool showWelcome, bool firstRun,
           bool showCrashRecovery, bool wasUpgraded, QObject *parent = Q_NULLPTR);
    bool welcomeDisplayed() const;
    bool hasCrashRecovery() const;
    bool wasUpgraded() const;
    bool hasEventLoop() const;
    void setReady();
    Q_INVOKABLE void refreshCatalog();
    QVariantMap pendingImport() const { return m_import.summary(); }
    Q_INVOKABLE void inspectArchive(const QUrl &url);
    Q_INVOKABLE void discardImport();
    Q_INVOKABLE void importPlugin();
    Q_INVOKABLE QVariantMap checkHardware(bool decoding);
    Q_INVOKABLE QString setDecoding(bool enabled, const QStringList &selected);

private:
    void updatePlugins();
    PluginManager::ImportCandidate m_import;
    void updateCatalog();
    QSet<QString> m_installedIds;
    QQmlApplicationEngine *m_engine;
    QObject *m_rootObject{nullptr};
    bool m_showWelcome;
    bool m_hasCrashRecovery;
    bool m_wasUpgraded;

public Q_SLOTS:
    void fadeOut();
    void fadeOutAndDelete();
    void showProgressMessage(const QString &message, int max = -1);

private Q_SLOTS:
    void updateWelcomeDisplay(bool show);
    void switchPalette(bool dark);
    void clearHistory();
    void forgetFile(const QString &path);
    void clearProfiles();
    void forgetProfile(const QString &path);

Q_SIGNALS:
    void importChanged();
    void importMessage(const QString &message, bool warning);
    void openBlank();
    void openTool(QString target, QString plugin, QString generator);
    void openOtherFile();
    void closeApp();
    void openFile(QString);
    void openLink(QString);
    void openTemplate(QString);
    void firstStart(QString resolution, QString fps, bool interlaced, int vTracks, int aTracks);
    void resetConfig();
    void releaseLock();
};
