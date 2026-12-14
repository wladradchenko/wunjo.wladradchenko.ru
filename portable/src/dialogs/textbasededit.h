/*
    SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QPointer>
#include <QProcess>
#include <QQuickWidget>
#include <QTemporaryFile>
#include <QTimer>
#include <QVariantMap>
#include <memory>

class ProjectClip;
class SpeechToText;
class SpeechTranscript;
class QTextCursor;

class TextBasedEdit : public QQuickWidget
{
    Q_OBJECT
    Q_PROPERTY(QString clipName READ clipName NOTIFY clipNameChanged)
    Q_PROPERTY(bool canTranscribe READ canTranscribe NOTIFY recognitionOptionsChanged)
    Q_PROPERTY(bool whisper READ whisper NOTIFY recognitionOptionsChanged)
    Q_PROPERTY(QStringList models READ models NOTIFY recognitionOptionsChanged)
    Q_PROPERTY(QString selectedModel READ selectedModel NOTIFY recognitionOptionsChanged)
    Q_PROPERTY(QVariantList languages READ languages NOTIFY recognitionOptionsChanged)
    Q_PROPERTY(int languageIndex READ languageIndex NOTIFY recognitionOptionsChanged)
    Q_PROPERTY(bool languageEnabled READ languageEnabled NOTIFY recognitionOptionsChanged)
    Q_PROPERTY(bool translationEnabled READ translationEnabled NOTIFY recognitionOptionsChanged)
    Q_PROPERTY(bool translate READ translate NOTIFY recognitionOptionsChanged)
    Q_PROPERTY(bool zoneOnly READ zoneOnly NOTIFY recognitionOptionsChanged)
    Q_PROPERTY(bool busy READ busy NOTIFY progressChanged)
    Q_PROPERTY(int progress READ progress NOTIFY progressChanged)
    Q_PROPERTY(QVariantMap message READ message NOTIFY messageChanged)
    Q_PROPERTY(QVariantList paragraphs READ paragraphs NOTIFY transcriptChanged)
    Q_PROPERTY(QList<int> selectedParagraphs READ selectedParagraphs NOTIFY paragraphSelectionChanged)
    Q_PROPERTY(qreal transcriptFontSize READ transcriptFontSize NOTIFY transcriptFontSizeChanged)

public:
    explicit TextBasedEdit(QWidget *parent = nullptr);
    ~TextBasedEdit() override;
    void openClip(const std::shared_ptr<ProjectClip> &clip);

    QString clipName() const;
    bool canTranscribe() const;
    bool whisper() const;
    QStringList models() const;
    QString selectedModel() const;
    QVariantList languages() const;
    int languageIndex() const;
    bool languageEnabled() const;
    bool translationEnabled() const;
    bool translate() const;
    bool zoneOnly() const;
    bool busy() const;
    int progress() const;
    QVariantMap message() const;
    QVariantList paragraphs() const;
    QList<int> selectedParagraphs() const;
    qreal transcriptFontSize() const;

    Q_INVOKABLE void startRecognition();
    Q_INVOKABLE void abortRecognition();
    Q_INVOKABLE void selectModel(const QString &model);
    Q_INVOKABLE void selectLanguage(int index);
    Q_INVOKABLE void setTranslate(bool enabled);
    Q_INVOKABLE void setZoneOnly(bool enabled);
    Q_INVOKABLE void configure();
    Q_INVOKABLE void clearMessage();
    Q_INVOKABLE QString errorLog() const;
    Q_INVOKABLE void zoom(bool increase);
    Q_INVOKABLE bool findText(const QString &text, bool backwards, bool incremental);
    Q_INVOKABLE void selectParagraph(int row, bool toggle, bool extend, bool play);
    Q_INVOKABLE void clearParagraphSelection();
    Q_INVOKABLE void selectWholeWords();
    Q_INVOKABLE void seekWord(int position);
    Q_INVOKABLE void removeSilence();
    Q_INVOKABLE void deleteItem();
    Q_INVOKABLE void insertToTimeline();
    Q_INVOKABLE void createSequence();
    Q_INVOKABLE void addBookmark();
    Q_INVOKABLE QString suggestedPlaylistPath() const;
    Q_INVOKABLE QUrl playlistFolder() const;
    Q_INVOKABLE QUrl resolvePlaylistPath(const QString &path) const;
    Q_INVOKABLE bool playlistExists(const QUrl &url) const;
    Q_INVOKABLE void savePlaylist(const QUrl &url);

Q_SIGNALS:
    void clipNameChanged();
    void recognitionOptionsChanged();
    void progressChanged();
    void messageChanged();
    void transcriptChanged();
    void paragraphSelectionChanged();
    void transcriptFontSizeChanged();

protected:
    bool event(QEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void changeEvent(QEvent *event) override;

private:
    enum class MessageType { Information, Positive, Warning };
    enum class MessageAction { None, Configure, ShowLog };

    void updateEngine();
    void updateModels(QStringList models);
    void setClipName(const QString &name);
    void setProgress(bool running, int percent = 0);
    void showMessage(const QString &text, MessageType type = MessageType::Information, MessageAction action = MessageAction::None);
    void startAudioExtraction();
    void launchRecognition(const QString &source);
    void finishRecognition(int exitCode, QProcess::ExitStatus status);
    void endRecognition();
    void readRecognitionOutput(bool finished = false);
    void readRecognitionError();
    void parseWhisperOutput(const QByteArray &line);
    void parseVoskOutput(const QByteArray &data);
    void appendSilence(double nextStart);
    void appendWord(QTextCursor &cursor, const QString &word, double start, double end);
    void refreshTranscript(bool resetSelection = false);
    QTextCursor textSelection() const;
    void setTextSelection(int start, int end, bool reveal = true);
    void removeRanges(const QVector<QPair<int, int>> &ranges, const QString &description);
    void updatePlaylist(const QString &path, bool createNew);
    bool loadReferencePlaylist(const std::shared_ptr<ProjectClip> &clip);

    std::unique_ptr<SpeechTranscript> m_transcript;
    std::weak_ptr<ProjectClip> m_currentClip;
    std::unique_ptr<SpeechToText> m_stt;
    QProcess m_speechJob;
    QProcess m_audioExtraction;
    QTemporaryFile m_playlistWav;
    QTemporaryFile m_zoneWav;
    QTimer m_hideTimer;
    QStringList m_models;
    QString m_selectedModel;
    QVariantList m_languages;
    int m_languageIndex{0};
    QString m_clipName;
    QString m_binId;
    QString m_playlistId;
    QString m_playlist;
    QString m_sourceUrl;
    QString m_errorString;
    QByteArray m_stdout;
    QByteArray m_extractionProgress;
    QVariantMap m_message;
    double m_clipDuration{0.};
    double m_clipOffset{0.};
    double m_lastSpeechEnd{0.};
    double m_whisperSegmentEnd{0.};
    int m_progress{0};
    int m_transcriptRevision{0};
    bool m_busy{false};
    bool m_aborted{false};
    bool m_clipHasAudio{false};
    bool m_analyzeZone{false};
    bool m_inWhisperSegment{false};
    bool m_segmentHasWords{false};
    bool m_engineUpdatePending{false};
    qreal m_transcriptFontSize{0.};
};
