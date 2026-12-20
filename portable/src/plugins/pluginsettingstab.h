/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#pragma once

#include "pluginmanifest.h"
#include "pluginenvironmentsettings.h"

#include <QObject>
#include <QPointer>
#include <QUrl>

class FileDownloadJob;

class PluginSettingsTab : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap info READ info NOTIFY infoChanged)
    Q_PROPERTY(PluginEnvironmentSettings *environment READ environment CONSTANT)
    Q_PROPERTY(QString licenseText READ licenseText CONSTANT)
    Q_PROPERTY(QVariantList parameters READ parameters NOTIFY parametersChanged)
    Q_PROPERTY(QVariantList devices READ devices NOTIFY infoChanged)
    Q_PROPERTY(QVariantList requirements READ requirements CONSTANT)
    Q_PROPERTY(QVariantList modelRows READ modelRows NOTIFY modelsChanged)
    Q_PROPERTY(QVariantList variants READ variants NOTIFY modelsChanged)
    Q_PROPERTY(QVariantMap transfers READ transfers NOTIFY transfersChanged)
    Q_PROPERTY(QString modelMessage READ modelMessage NOTIFY modelsChanged)

public:
    explicit PluginSettingsTab(const PluginManifest &manifest, QObject *parent = nullptr);
    ~PluginSettingsTab() override;

    QVariantMap info() const;
    PluginEnvironmentSettings *environment() { return &m_environment; }
    QString licenseText() const;
    QVariantList parameters() const;
    QVariantList devices() const;
    QVariantList requirements() const;
    QVariantList modelRows() const;
    QVariantList variants() const;
    QVariantMap transfers() const;
    QString modelMessage() const;
    bool busy() const;
    void activate();

    Q_INVOKABLE void saveParameter(const QString &key, const QVariant &value);
    Q_INVOKABLE void chooseFile(const QString &key, const QUrl &url);
    Q_INVOKABLE void requestAccount(bool disconnectAccount);
    Q_INVOKABLE void saveKey(const QString &value);
    Q_INVOKABLE void setDevice(const QString &device);
    Q_INVOKABLE void setVariant(const QString &variant);
    Q_INVOKABLE void useRequirements(const QString &file);
    Q_INVOKABLE void openModelsFolder() const;
    Q_INVOKABLE void openLink(const QUrl &url) const;
    Q_INVOKABLE void startDownload(const QString &key);
    Q_INVOKABLE void cancelDownload(const QString &key);
    Q_INVOKABLE void pauseDownload(const QString &key);
    Q_INVOKABLE void removeAllModels();
    Q_INVOKABLE void removeVariant(const QString &variant);

Q_SIGNALS:
    void infoChanged();
    void parametersChanged();
    void modelsChanged();
    void transfersChanged();

private:
    struct Transfer {
        QList<PluginModel> queue;
        QPointer<FileDownloadJob> job;
        int done{0};
        int progress{0};
        bool paused{false};
        QString detail;
    };

    void refreshModels();
    void refreshParameters();
    void probeDevices();
    void readDevices(const QStringList &lines);
    void writeSetting(const QString &key, const QVariant &value) const;
    void setModelMessage(const QString &text);
    QList<PluginModel> weightsFor(const PluginVariant &variant) const;
    static QString variantKey(const QString &id);
    void nextFile(const QString &key);
    void finishDownload(const QString &key, const QString &error);
    bool removeWeight(const PluginModel &weight) const;

    const PluginManifest m_manifest;
    PluginEnvironmentSettings m_environment;
    const QString m_about;
    QVariantList m_parameters;
    QVariantList m_devices;
    QVariantList m_models;
    QVariantList m_variants;
    QHash<QString, QList<PluginModel>> m_downloads;
    QHash<QString, Transfer> m_jobs;
    QString m_variant;
    QString m_device;
    QString m_modelMessage;
    QString m_accountMessage;
    bool m_accountPending{false};
};
