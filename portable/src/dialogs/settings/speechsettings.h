/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QFutureWatcher>
#include <QPointer>
#include <QProcess>
#include <QUrl>
#include <QVariant>
#include <memory>

class FileDownloadJob;
class QTemporaryDir;
class SpeechToText;
class SpeechToTextVosk;
class SpeechToTextWhisper;

class SpeechSettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap settings READ settings NOTIFY settingsChanged)
    Q_PROPERTY(QVariantList languages READ languages CONSTANT)
    Q_PROPERTY(QVariantList devices READ devices NOTIFY modelsChanged)
    Q_PROPERTY(QStringList whisperModels READ whisperModels NOTIFY modelsChanged)
    Q_PROPERTY(QStringList voskModels READ voskModels NOTIFY modelsChanged)
    Q_PROPERTY(QVariantList catalog READ catalog NOTIFY catalogChanged)
    Q_PROPERTY(QVariantMap locations READ locations NOTIFY modelsChanged)
    Q_PROPERTY(QVariantMap status READ status NOTIFY statusChanged)
    Q_PROPERTY(QString log READ log NOTIFY logChanged)
    Q_PROPERTY(QString recommendedModel READ recommendedModel CONSTANT)
    Q_PROPERTY(bool seamlessInstalled READ seamlessInstalled NOTIFY statusChanged)
    Q_PROPERTY(bool busy READ busy NOTIFY statusChanged)

public:
    explicit SpeechSettings(QObject *parent = nullptr);
    ~SpeechSettings() override;
    bool hasChanges() const;
    bool isDefault() const;
    void reset(bool defaults = false);
    void apply();

    QVariantMap settings() const;
    QVariantList languages() const;
    QVariantList devices() const;
    QStringList whisperModels() const;
    QStringList voskModels() const;
    QVariantList catalog() const;
    QVariantMap locations() const;
    QVariantMap status() const;
    QString log() const;
    QString recommendedModel() const;
    bool seamlessInstalled() const;
    bool busy() const;

    Q_INVOKABLE void setSetting(const QString &key, const QVariant &value);
    Q_INVOKABLE void checkConfig();
    Q_INVOKABLE void installDependencies();
    Q_INVOKABLE void uninstallWhisper();
    Q_INVOKABLE void installSeamless();
    Q_INVOKABLE int recommendedCuda() const;
    Q_INVOKABLE void installCuda(int index);
    Q_INVOKABLE void abort();
    Q_INVOKABLE void loadCatalog(const QString &modelToInstall = {});
    Q_INVOKABLE void downloadModel(const QString &model);
    Q_INVOKABLE void verifyModel(const QString &model);
    Q_INVOKABLE void removeModel(const QString &model);
    Q_INVOKABLE void addDictionary(const QString &path);
    Q_INVOKABLE void removeDictionary(const QString &name);
    Q_INVOKABLE QString localPath(const QUrl &url) const;
    Q_INVOKABLE QUrl folderUrl(const QString &localPath) const;
    Q_INVOKABLE void openFolder(const QString &localPath) const;

Q_SIGNALS:
    void settingsChanged();
    void modelsChanged();
    void catalogChanged();
    void statusChanged();
    void logChanged();

private:
    enum class Operation { Idle, Check, Packages, Upgrade, SeamlessPackages, Cuda, Catalog, Model, Verify, SeamlessModel, Dictionary };
    enum class Notice { Information, Warning, Success };
    struct Model {
        QString name;
        QUrl source;
        QString sha256;
        bool availableOnCpu;
    };

    static QVariantMap readSettings(bool defaults = false);
    SpeechToText *activeEngine() const;
    bool isWhisper() const;
    bool systemPython() const;
    QString voskFolder() const;
    QString whisperFolder() const;
    QString environmentPath() const;
    void configureEngines();
    void wireEngine(SpeechToText *engine);
    void refreshModels();
    void refreshLocations();
    void probeDevices();
    void readDevices();
    void publishModels();
    void begin(Operation operation, const QString &message);
    void end(const QString &message, Notice type);
    void notice(const QString &message, Notice type);
    void appendLog(const QString &text);
    void startProcess(const QString &script, const QStringList &arguments);
    void readProcess();
    void processFinished(bool success);
    bool parseCatalog();
    void finishPackages();
    void startHashCheck(const Model &model, const QString &path);
    void hashChecked(bool valid);
    const Model *findModel(const QString &id) const;
    void finishDictionary(const QString &archive);
    void setProgress(int value);

    std::unique_ptr<SpeechToTextVosk> m_vosk;
    std::unique_ptr<SpeechToTextWhisper> m_whisper;
    std::unique_ptr<QTemporaryDir> m_workFiles;
    QPointer<FileDownloadJob> m_download;
    QProcess m_process;
    QProcess m_deviceProbe;
    QFutureWatcher<bool> m_hash;
    QFutureWatcher<QVariantMap> m_sizes;
    QFutureWatcher<QString> m_dictionaryImport;
    QVariantMap m_saved;
    QVariantMap m_settings;
    QVariantMap m_locations;
    QVariantList m_languages;
    QVariantList m_devices;
    QStringList m_whisperModels;
    QStringList m_voskModels;
    QList<Model> m_catalog;
    QString m_recommendedModel;
    QString m_requestedModel;
    QString m_currentModel;
    QString m_message;
    QString m_log;
    QByteArray m_processOutput;
    Operation m_operation{Operation::Idle};
    Notice m_notice{Notice::Information};
    int m_progress{-1};
    bool m_canInstall{false};
    bool m_canUpdate{false};
    bool m_cancelled{false};
    bool m_hasGpu{false};
};
