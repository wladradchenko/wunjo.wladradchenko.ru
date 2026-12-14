/*
    SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QFutureWatcher>
#include <QPointer>
#include <QPoint>
#include <QProcess>
#include <QVariant>
#include <atomic>
#include <memory>

class QTemporaryDir;
class QWindow;
class SpeechToText;
class TimelineItemModel;
class WunjoDoc;

class SpeechDialog : public QObject
{
    Q_OBJECT
    Q_PROPERTY(bool whisper READ whisper CONSTANT)
    Q_PROPERTY(QVariantList models READ models NOTIFY modelsChanged)
    Q_PROPERTY(int modelIndex READ modelIndex NOTIFY modelsChanged)
    Q_PROPERTY(QVariantList languages READ languages CONSTANT)
    Q_PROPERTY(QVariantList seamlessLanguages READ seamlessLanguages CONSTANT)
    Q_PROPERTY(QVariantMap defaults READ defaults CONSTANT)
    Q_PROPERTY(int sourceMode READ sourceMode NOTIFY sourceChanged)
    Q_PROPERTY(QString sourceError READ sourceError NOTIFY sourceChanged)
    Q_PROPERTY(bool checkingDependencies READ checkingDependencies NOTIFY stateChanged)
    Q_PROPERTY(bool requiresConfiguration READ requiresConfiguration NOTIFY stateChanged)
    Q_PROPERTY(bool canLimitLineWidth READ canLimitLineWidth NOTIFY stateChanged)
    Q_PROPERTY(bool canProcess READ canProcess NOTIFY stateChanged)
    Q_PROPERTY(bool busy READ busy NOTIFY stateChanged)
    Q_PROPERTY(bool exporting READ exporting NOTIFY stateChanged)
    Q_PROPERTY(int progress READ progress NOTIFY progressChanged)
    Q_PROPERTY(QString message READ message NOTIFY messageChanged)
    Q_PROPERTY(bool warning READ warning NOTIFY messageChanged)
    Q_PROPERTY(bool succeeded READ succeeded NOTIFY messageChanged)
    Q_PROPERTY(QString log READ log NOTIFY logChanged)

public:
    SpeechDialog(std::shared_ptr<TimelineItemModel> timeline, QPoint zone, int track, QObject *parent = nullptr);
    ~SpeechDialog() override;

    void exec(QWindow *owner);
    /** @brief Start recognition for the full timeline with scripting options. */
    bool startHeadless(const QString &modelName, const QString &language, int maxLineWidth);

    bool whisper() const;
    QVariantList models() const;
    int modelIndex() const;
    QVariantList languages() const;
    QVariantList seamlessLanguages() const;
    QVariantMap defaults() const;
    int sourceMode() const;
    QString sourceError() const;
    bool checkingDependencies() const;
    bool requiresConfiguration() const;
    bool canLimitLineWidth() const;
    bool canProcess() const;
    bool busy() const;
    bool exporting() const;
    int progress() const;
    QString message() const;
    bool warning() const;
    bool succeeded() const;
    QString log() const;

    Q_INVOKABLE void selectSource(int mode);
    Q_INVOKABLE void selectModel(int index);
    Q_INVOKABLE void configure();
    Q_INVOKABLE void process(int language, bool translate, bool seamless, int seamlessInput, int seamlessOutput, int maxLineWidth);
    Q_INVOKABLE void abort();

Q_SIGNALS:
    void modelsChanged();
    void sourceChanged();
    void stateChanged();
    void progressChanged();
    void messageChanged();
    void logChanged();
    void configureRequested();

private:
    enum class Source { FullProject = 1, TimelineZone, TrackZone, SelectedClip };
    enum class Message { None, Information, Warning, Success };

    struct Range {
        QPoint frames;
        int track{-1};
        QString error;
    };

    struct Options {
        QString model;
        QString language;
        QString seamlessInput;
        QString seamlessOutput;
        QString seamlessOutputLabel;
        int maxLineWidth{0};
        bool translate{false};
    };

    void updateModels(QStringList names);
    void checkDependencies();
    Range analysisRange(Source mode) const;
    int audioTrack(int track) const;
    bool prepareJob(const Range &range, const Options &options);
    void audioExportFinished(bool exported);
    bool launchRecognition();
    QStringList recognitionArguments() const;
    void readOutput(bool flush = false);
    void processOutputLine(const QByteArray &line);
    void finishRecognition(int exitCode, QProcess::ExitStatus status);
    void resetJob();
    void setProgress(int percent);
    void setMessage(const QString &message, Message type);

    const std::shared_ptr<TimelineItemModel> m_timeline;
    const QPoint m_sourceZone;
    const int m_selectedTrack;
    const QPointer<WunjoDoc> m_project;
    std::unique_ptr<SpeechToText> m_stt;
    std::unique_ptr<QTemporaryDir> m_jobFiles;
    QFutureWatcher<bool> m_audioExport;
    QProcess m_speechJob;
    std::shared_ptr<std::atomic_bool> m_cancelled;
    QStringList m_models;
    int m_modelIndex{-1};
    QVariantList m_languages;
    QVariantList m_seamlessLanguages;
    QVariantMap m_defaults;
    Source m_source{Source::TimelineZone};
    Range m_range;
    Range m_jobRange;
    Options m_options;
    QString m_python;
    QString m_message;
    QString m_log;
    QByteArray m_outputBuffer;
    Message m_messageType{Message::None};
    int m_progress{0};
    bool m_checkingDependencies{false};
    bool m_dependenciesReady{false};
    bool m_lineWidthAvailable{false};
    bool m_headless{false};
    bool m_exporting{false};
};
