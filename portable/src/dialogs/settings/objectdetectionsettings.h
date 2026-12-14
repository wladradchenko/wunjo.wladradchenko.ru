/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#pragma once

#include "pythoninterfaces/saminterface.h"

#include <QFutureWatcher>
#include <QPointer>
#include <QProcess>
#include <QUrl>
#include <QVariant>
#include <optional>

class FileDownloadJob;

class ObjectDetectionSettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap settings READ settings NOTIFY settingsChanged)
    Q_PROPERTY(QVariantList models READ models NOTIFY modelsChanged)
    Q_PROPERTY(QVariantList catalog READ catalog NOTIFY modelsChanged)
    Q_PROPERTY(QVariantList devices READ devices NOTIFY devicesChanged)
    Q_PROPERTY(QVariantMap storage READ storage NOTIFY storageChanged)
    Q_PROPERTY(QVariantMap status READ status NOTIFY statusChanged)
    Q_PROPERTY(QString log READ log NOTIFY logChanged)
    Q_PROPERTY(QStringList cudaVersions READ cudaVersions CONSTANT)
    Q_PROPERTY(int recommendedCuda READ recommendedCuda CONSTANT)
    Q_PROPERTY(QString dependencies READ dependencies CONSTANT)

public:
    explicit ObjectDetectionSettings(QObject *parent = nullptr);
    ~ObjectDetectionSettings() override;

    void activate();
    bool hasChanges() const;
    bool isDefault() const;
    void apply();
    void reset(bool defaults);

    QVariantMap settings() const;
    QVariantList models() const;
    QVariantList catalog() const;
    QVariantList devices() const;
    QVariantMap storage() const;
    QVariantMap status() const;
    QString log() const;
    QStringList cudaVersions() const;
    int recommendedCuda() const;
    QString dependencies();

    Q_INVOKABLE void setSetting(const QString &key, const QVariant &value);
    Q_INVOKABLE void checkConfiguration();
    Q_INVOKABLE void installPlugin();
    Q_INVOKABLE void repairPlugin();
    Q_INVOKABLE void uninstallPlugin();
    Q_INVOKABLE void installCuda(int index);
    Q_INVOKABLE void downloadModels(const QStringList &files);
    Q_INVOKABLE void removeModels();
    Q_INVOKABLE void cancelOperation();
    Q_INVOKABLE void openFolder(const QString &path) const;
    Q_INVOKABLE void choosePython(const QUrl &url);

Q_SIGNALS:
    void settingsChanged();
    void modelsChanged();
    void devicesChanged();
    void storageChanged();
    void statusChanged();
    void logChanged();

private:
    enum class Operation { Idle, Check, Install, Repair, Cuda, Models };
    enum class Notice { Information, Warning, Success };

    static QVariantMap readSettings(bool defaults = false);
    static QString modelLabel(const QString &file);
    bool busy() const;
    bool systemPython() const;
    bool environmentExists() const;
    void configurePython();
    void checkPython();
    void pythonReady();
    void probeDevices();
    void readDevices(const QStringList &output);
    void refreshModels();
    void refreshStorage();
    void downloadRecommendedModel();
    void downloadNextModel();
    void begin(Operation operation, const QString &message);
    void finish(const QString &message, Notice notice = Notice::Information);
    void report(const QString &message, Notice notice);

    SamInterface m_sam;
    QVariantMap m_saved;
    QVariantMap m_settings;
    const QMap<QString, QString> m_catalog;
    QString m_modelFolder;
    QString m_environment;
    QStringList m_installed;
    QVariantList m_devices;
    QVariantMap m_storage;
    QString m_message;
    QString m_log;
    Operation m_operation{Operation::Idle};
    Notice m_notice{Notice::Information};
    bool m_active{false};
    bool m_pythonReady{false};
    bool m_installSuggested{false};
    bool m_autoDownload{false};
    bool m_cancelled{false};
    bool m_storageDirty{false};
    std::optional<bool> m_pendingReset;
    int m_progress{-1};
    QFutureWatcher<QVariantMap> m_sizes;
    QFutureWatcher<bool> m_repair;
    QFutureWatcher<bool> m_check;
    QFutureWatcher<bool> m_setup;
    QProcess m_gpuProbe;
    QPointer<FileDownloadJob> m_download;
    QStringList m_downloadQueue;
};
