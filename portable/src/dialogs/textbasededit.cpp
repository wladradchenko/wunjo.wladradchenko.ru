/*
    SPDX-FileCopyrightText: 2020 Jean-Baptiste Mardelle
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "textbasededit.h"
#include "bin/bin.h"
#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "bin/projectsubclip.h"
#include "core.h"
#include "mainwindow.h"
#include "monitor/monitor.h"
#include "pythoninterfaces/speechtotextvosk.h"
#include "pythoninterfaces/speechtotextwhisper.h"
#include "timeline2/view/timelinecontroller.h"
#include "timeline2/view/timelinewidget.h"
#include "wunjosettings.h"

#include <KLocalizedString>

#include <QDir>
#include <QEvent>
#include <QFileInfo>
#include <QFontDatabase>
#include <QFontInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QKeyEvent>
#include <QQuickItem>
#include <QQuickTextDocument>
#include <QRegularExpression>
#include <QSyntaxHighlighter>
#include <QTextBlock>
#include <QTextDocumentFragment>
#include <algorithm>
#include <cmath>
#include <optional>

namespace {
struct Timing {
    double start;
    double end;

    QPoint frames() const
    {
        const double fps = pCore->getCurrentFps();
        return {GenTime(start).frames(fps), GenTime(end).frames(fps)};
    }
};

std::optional<Timing> parseTiming(const QString &href)
{
    const qsizetype separator = href.lastIndexOf(QLatin1Char('#'));
    if (separator < 0) {
        return std::nullopt;
    }
    const auto time = QStringView(href).mid(separator + 1);
    const qsizetype delimiter = time.indexOf(QLatin1Char(':'));
    if (delimiter < 0) {
        return std::nullopt;
    }
    bool startOk, endOk;
    const Timing timing{time.left(delimiter).toDouble(&startOk), time.mid(delimiter + 1).toDouble(&endOk)};
    return startOk && endOk && std::isfinite(timing.start) && std::isfinite(timing.end) && timing.start <= timing.end
        ? std::optional<Timing>(timing)
        : std::nullopt;
}

class TranscriptFormatting final : public QSyntaxHighlighter
{
public:
    using QSyntaxHighlighter::QSyntaxHighlighter;
    qreal pointSize{0.};


protected:
    void highlightBlock(const QString &text) override
    {
        QTextCharFormat format;
        format.setFontPointSize(pointSize);
        format.setFontWeight(QFont::Normal);
        format.setFontItalic(text.simplified() == i18n("No speech"));
        format.setForeground(qApp->palette().text());
        format.setFontUnderline(false);
        const QTextBlock block = currentBlock();
        for (auto it = block.begin(); !it.atEnd(); ++it) {
            const auto fragment = it.fragment();
            setFormat(fragment.position() - block.position(), fragment.length(), format);
        }
    }
};

void loadMonitorZone(const Timing &timing, bool play)
{
    auto *monitor = pCore->getMonitor(Wunjo::ClipMonitor);
    const QPoint zone = timing.frames();
    monitor->requestSeek(zone.x());
    monitor->slotLoadClipZone(zone);
    if (play) {
        monitor->slotPlayZone();
    }
}

bool openTemporaryAudio(QTemporaryFile &file)
{
    file.remove();
    file.setFileTemplate(QDir::temp().absoluteFilePath(QStringLiteral("wunjo-XXXXXX.wav")));
    if (!file.open()) {
        return false;
    }
    file.close();
    return true;
}
} // namespace

class SpeechTranscript
{
public:
    struct Paragraph {
        int start;
        int end;
        Timing timing;
    };

    explicit SpeechTranscript(QTextDocument *document)
        : document(document)
        , formatting(document)
    {
        document->setUndoRedoEnabled(false);
    }

    std::optional<Timing> timingIn(int start, int end) const
    {
        std::optional<Timing> result;
        for (auto block = document->findBlock(start); block.isValid() && block.position() < end; block = block.next()) {
            for (auto it = block.begin(); !it.atEnd(); ++it) {
                const auto fragment = it.fragment();
                if (fragment.position() >= end) {
                    break;
                }
                if (fragment.position() + fragment.length() > start) {
                    if (const auto timing = parseTiming(fragment.charFormat().anchorHref())) {
                        result = Timing{result ? result->start : timing->start, timing->end};
                    }
                }
            }
        }
        return result;
    }

    void rebuild()
    {
        paragraphs.clear();
        selected.clear();
        anchorRow = -1;
        for (auto block = document->begin(); block.isValid(); block = block.next()) {
            const int start = block.position();
            const int end = start + block.length() - 1;
            if (const auto timing = timingIn(start, end)) {
                paragraphs.push_back({start, end, *timing});
            }
        }
    }

    // Applying saved playlist ranges removes the words which were cut from the original transcript.
    void retain(const QVector<QPoint> &zones)
    {
        QVector<QPair<int, int>> removals;
        for (auto block = document->begin(); block.isValid(); block = block.next()) {
            for (auto it = block.begin(); !it.atEnd(); ++it) {
                const auto fragment = it.fragment();
                const auto timing = parseTiming(fragment.charFormat().anchorHref());
                if (!timing) {
                    continue;
                }
                const QPoint frames = timing->frames();
                if (std::none_of(zones.cbegin(), zones.cend(), [&](const QPoint &zone) { return frames.x() < zone.y() && frames.y() > zone.x(); })) {
                    int end = fragment.position() + fragment.length();
                    while (end < block.position() + block.length() - 1 && document->characterAt(end).isSpace()) {
                        ++end;
                    }
                    removals.push_back({fragment.position(), end});
                }
            }
        }
        QTextCursor cursor(document);
        cursor.beginEditBlock();
        for (auto it = removals.crbegin(); it != removals.crend(); ++it) {
            cursor.setPosition(it->first);
            cursor.setPosition(it->second, QTextCursor::KeepAnchor);
            cursor.removeSelectedText();
        }
        for (auto block = document->lastBlock(); block.isValid(); block = block.previous()) {
            if (block.text().trimmed().isEmpty()) {
                cursor.setPosition(block.position());
                cursor.movePosition(QTextCursor::EndOfBlock, QTextCursor::KeepAnchor);
                cursor.removeSelectedText();
                cursor.deleteChar();
            }
        }
        cursor.endEditBlock();
    }

    QVector<QPoint> remainingZones(QVector<QPoint> zones) const
    {
        for (const QPoint &cut : cuts) {
            QVector<QPoint> remaining;
            for (const QPoint &zone : zones) {
                if (cut.x() >= zone.y() || cut.y() <= zone.x()) {
                    remaining.append(zone);
                    continue;
                }
                if (zone.x() < cut.x()) {
                    remaining.append(QPoint(zone.x(), cut.x()));
                }
                if (cut.y() < zone.y()) {
                    remaining.append(QPoint(cut.y(), zone.y()));
                }
            }
            zones = std::move(remaining);
        }
        return zones;
    }

    QVector<QPoint> selectedZones(const QTextCursor &selection) const
    {
        if (selected.isEmpty()) {
            const int start = selection.hasSelection() ? selection.selectionStart() : 0;
            const int end = selection.hasSelection() ? selection.selectionEnd() : document->characterCount() - 1;
            const auto timing = timingIn(start, end);
            return timing ? remainingZones({timing->frames()}) : QVector<QPoint>{};
        }
        QVector<QPoint> zones;
        for (int row : selected) {
            const QPoint zone = paragraphs.at(row).timing.frames();
            if (!zones.isEmpty() && zone.x() <= zones.last().y() + 1) {
                zones.last().setY(qMax(zones.last().y(), zone.y()));
            } else {
                zones.append(zone);
            }
        }
        return remainingZones(zones);
    }

    QVector<QPoint> exportZones() const
    {
        QVector<QPoint> zones;
        for (const Paragraph &paragraph : paragraphs) {
            const QPoint zone = paragraph.timing.frames();
            if (zone.y() > zone.x()) {
                zones.append(zone);
            }
        }
        return remainingZones(zones);
    }

    QTextDocument *const document;
    TranscriptFormatting formatting;
    QVector<Paragraph> paragraphs;
    QVector<QPoint> cuts;
    QList<int> selected;
    int anchorRow{-1};
};

TextBasedEdit::TextBasedEdit(QWidget *parent)
    : QQuickWidget(Core::sharedQmlEngine(), parent)
{
    setResizeMode(SizeRootObjectToView);
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Expanding);
    setMinimumWidth(250);
    setFocusPolicy(Qt::StrongFocus);

    const auto defaultSize = QFontInfo(QFontDatabase::systemFont(QFontDatabase::SmallestReadableFont)).pointSizeF();
    m_transcriptFontSize = WunjoSettings::subtitleEditFontSize() > 0 ? WunjoSettings::subtitleEditFontSize() : defaultSize;
    setInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(this)}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("SpeechEditor"));
    auto *textDocument = rootObject() ? rootObject()->property("transcriptDocument").value<QQuickTextDocument *>() : nullptr;
    m_transcript = std::make_unique<SpeechTranscript>(textDocument ? textDocument->textDocument() : new QTextDocument(this));
    m_transcript->formatting.pointSize = m_transcriptFontSize;

    m_hideTimer.setSingleShot(true);
    m_hideTimer.setInterval(5000);
    connect(&m_hideTimer, &QTimer::timeout, this, &TextBasedEdit::clearMessage);
    connect(pCore.get(), &Core::speechEngineChanged, this, &TextBasedEdit::updateEngine);
    connect(pCore.get(), &Core::speechModelUpdate, this, [this](SpeechToTextEngine::EngineType engine, const QStringList &models) {
        if (m_stt && m_stt->engineType() == engine) {
            if (m_busy) {
                m_engineUpdatePending = true;
            } else {
                updateModels(models);
            }
        }
    });

    connect(&m_speechJob, &QProcess::readyReadStandardOutput, this, [this] { readRecognitionOutput(); });
    connect(&m_speechJob, &QProcess::readyReadStandardError, this, &TextBasedEdit::readRecognitionError);
    connect(&m_speechJob, &QProcess::finished, this, &TextBasedEdit::finishRecognition);
    connect(&m_speechJob, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) {
            m_errorString = m_speechJob.errorString();
            finishRecognition(-1, QProcess::NormalExit);
        }
    });
    updateEngine();
}

TextBasedEdit::~TextBasedEdit()
{
    for (auto *job : {&m_audioExtraction, &m_speechJob}) {
        disconnect(job, nullptr, this, nullptr);
        if (job->state() != QProcess::NotRunning) {
            job->kill();
            job->waitForFinished();
        }
    }
}

bool TextBasedEdit::event(QEvent *event)
{
    // Claim the search keys here before the main window handles its Project Bin shortcut.
    if (event->type() == QEvent::ShortcutOverride || event->type() == QEvent::KeyPress) {
        const auto *key = static_cast<QKeyEvent *>(event);
        const char *function = nullptr;
        if (key->matches(QKeySequence::Find)) {
            function = "toggleSearch";
        } else if (key->matches(QKeySequence::FindNext)) {
            function = "findNext";
        } else if (key->matches(QKeySequence::FindPrevious)) {
            function = "findPrevious";
        }
        if (function && rootObject()) {
            if (event->type() == QEvent::KeyPress) {
                QMetaObject::invokeMethod(rootObject(), function);
            }
            event->accept();
            return true;
        }
    }
    return QQuickWidget::event(event);
}

void TextBasedEdit::mousePressEvent(QMouseEvent *event)
{
    setFocus(Qt::MouseFocusReason);
    QQuickWidget::mousePressEvent(event);
}

void TextBasedEdit::changeEvent(QEvent *event)
{
    QQuickWidget::changeEvent(event);
    if (event->type() == QEvent::PaletteChange && m_transcript) {
        m_transcript->formatting.rehighlight();
    }
}

QString TextBasedEdit::clipName() const
{
    return m_clipName;
}

bool TextBasedEdit::canTranscribe() const
{
    return m_clipHasAudio && !m_models.isEmpty() && !m_busy;
}

bool TextBasedEdit::whisper() const
{
    return m_stt && m_stt->engineType() == SpeechToTextEngine::EngineWhisper;
}

QStringList TextBasedEdit::models() const
{
    return m_models;
}

QString TextBasedEdit::selectedModel() const
{
    return m_selectedModel;
}

QVariantList TextBasedEdit::languages() const
{
    return m_languages;
}

int TextBasedEdit::languageIndex() const
{
    return m_languageIndex;
}

bool TextBasedEdit::languageEnabled() const
{
    return whisper() && !m_selectedModel.endsWith(QLatin1String(".en"));
}

bool TextBasedEdit::translationEnabled() const
{
    return whisper() && m_selectedModel != QLatin1String("turbo");
}

bool TextBasedEdit::translate() const
{
    return WunjoSettings::whisperTranslate();
}

bool TextBasedEdit::zoneOnly() const
{
    return WunjoSettings::speech_zone();
}

bool TextBasedEdit::busy() const
{
    return m_busy;
}

int TextBasedEdit::progress() const
{
    return m_progress;
}

QVariantMap TextBasedEdit::message() const
{
    return m_message;
}

QString TextBasedEdit::errorLog() const
{
    return m_errorString;
}

QList<int> TextBasedEdit::selectedParagraphs() const
{
    return m_transcript ? m_transcript->selected : QList<int>{};
}

qreal TextBasedEdit::transcriptFontSize() const
{
    return m_transcriptFontSize;
}


QVariantList TextBasedEdit::paragraphs() const
{
    QVariantList rows;
    if (!m_transcript) {
        return rows;
    }
    rows.reserve(m_transcript->paragraphs.size());
    for (const auto &paragraph : m_transcript->paragraphs) {
        rows.append(QVariantMap{{QStringLiteral("start"), paragraph.start},
                               {QStringLiteral("end"), paragraph.end},
                               {QStringLiteral("timecode"), pCore->timecode().getDisplayTimecode(GenTime(paragraph.timing.start), false)}});
    }
    return rows;
}

void TextBasedEdit::setClipName(const QString &name)
{
    if (m_clipName != name) {
        m_clipName = name;
        Q_EMIT clipNameChanged();
    }
}

void TextBasedEdit::configure()
{
    clearMessage();
    pCore->window()->slotShowPreferencePage(Wunjo::PageSpeech);
}

void TextBasedEdit::clearMessage()
{
    m_hideTimer.stop();
    if (!m_message.isEmpty()) {
        m_message.clear();
        Q_EMIT messageChanged();
    }
}

void TextBasedEdit::showMessage(const QString &text, MessageType type, MessageAction action)
{
    m_hideTimer.stop();
    m_message = {{QStringLiteral("text"), text},
                 {QStringLiteral("warning"), type == MessageType::Warning},
                 {QStringLiteral("positive"), type == MessageType::Positive},
                 {QStringLiteral("configure"), action == MessageAction::Configure},
                 {QStringLiteral("showLog"), action == MessageAction::ShowLog}};
    Q_EMIT messageChanged();
    if (action == MessageAction::None) {
        m_hideTimer.start();
    }
}

void TextBasedEdit::setProgress(bool running, int percent)
{
    percent = qBound(0, percent, 100);
    if (m_busy == running && m_progress == percent) {
        return;
    }
    const bool changedBusy = m_busy != running;
    m_busy = running;
    m_progress = percent;
    Q_EMIT progressChanged();
    if (changedBusy) {
        Q_EMIT recognitionOptionsChanged();
    }
}

void TextBasedEdit::updateEngine()
{
    if (m_busy) {
        m_engineUpdatePending = true;
        return;
    }
    m_engineUpdatePending = false;
    m_stt.reset();
    m_languages.clear();
    m_languageIndex = 0;
    if (WunjoSettings::speechEngine() == QLatin1String("whisper")) {
        m_stt = std::make_unique<SpeechToTextWhisper>(this);
        const auto languages = m_stt->speechLanguages();
        for (auto it = languages.cbegin(); it != languages.cend(); ++it) {
            if (it.value() == WunjoSettings::whisperLanguage()) {
                m_languageIndex = m_languages.size();
            }
            m_languages.append(QVariantMap{{QStringLiteral("name"), it.key()}, {QStringLiteral("code"), it.value()}});
        }
    } else {
        m_stt = std::make_unique<SpeechToTextVosk>(this);
    }
    updateModels(m_stt->getInstalledModels());
}

void TextBasedEdit::updateModels(QStringList models)
{
    models.removeAll(QString());
    models.removeDuplicates();
    m_models = std::move(models);
    const QString preferred = whisper() ? WunjoSettings::whisperModel() : WunjoSettings::vosk_text_model();
    m_selectedModel = m_models.contains(preferred) ? preferred : m_models.value(0);
    if (m_models.isEmpty() && !m_busy) {
        showMessage(i18n("Please install speech recognition models"), MessageType::Information, MessageAction::Configure);
    } else if (m_message.value(QStringLiteral("configure")).toBool()) {
        clearMessage();
    }
    Q_EMIT recognitionOptionsChanged();
}

void TextBasedEdit::selectModel(const QString &model)
{
    if (m_busy || !m_models.contains(model) || m_selectedModel == model) {
        return;
    }
    m_selectedModel = model;
    if (whisper()) {
        WunjoSettings::setWhisperModel(model);
    } else {
        WunjoSettings::setVosk_text_model(model);
    }
    Q_EMIT recognitionOptionsChanged();
}

void TextBasedEdit::selectLanguage(int index)
{
    if (index < 0 || index >= m_languages.size() || m_languageIndex == index) {
        return;
    }
    m_languageIndex = index;
    WunjoSettings::setWhisperLanguage(m_languages.at(index).toMap().value(QStringLiteral("code")).toString());
    Q_EMIT recognitionOptionsChanged();
}

void TextBasedEdit::setTranslate(bool enabled)
{
    WunjoSettings::setWhisperTranslate(enabled);
    Q_EMIT recognitionOptionsChanged();
}

void TextBasedEdit::setZoneOnly(bool enabled)
{
    WunjoSettings::setSpeech_zone(enabled);
    Q_EMIT recognitionOptionsChanged();
}

void TextBasedEdit::startRecognition()
{
    if (!canTranscribe()) {
        return;
    }
    const bool useWhisper = whisper();
    m_stt->checkDependencies(false);
    if (!WunjoSettings::speech_system_python() &&
        (!m_stt->checkSetup() || !m_stt->missingDependencies({useWhisper ? QStringLiteral("openai-whisper") : QStringLiteral("vosk")}).isEmpty())) {
        showMessage(i18n("Please configure speech to text."), MessageType::Warning, MessageAction::Configure);
        return;
    }

    const QString activeId = pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId();
    const auto item = pCore->projectItemModel()->getItemByBinId(activeId);
    if (!item || (item->itemType() != AbstractProjectItem::ClipItem && item->itemType() != AbstractProjectItem::SubClipItem)) {
        showMessage(i18n("Select a clip with audio in Project Bin."));
        return;
    }
    const auto subClip = std::dynamic_pointer_cast<ProjectSubClip>(item);
    const auto clip = subClip ? subClip->getMasterClip() : std::dynamic_pointer_cast<ProjectClip>(item);
    if (!clip || !clip->hasAudio() || clip->url().isEmpty()) {
        showMessage(i18n("Select a clip with audio for speech recognition."));
        return;
    }
    clearMessage();
    ++m_transcriptRevision;
    m_currentClip = clip;
    m_binId = clip->binId();
    m_sourceUrl = clip->url();
    m_playlist.clear();
    m_playlistId.clear();
    setClipName(clip->clipName());
    m_transcript->document->clear();
    m_transcript->cuts.clear();
    refreshTranscript(true);
    m_errorString.clear();
    m_stdout.clear();
    m_inWhisperSegment = false;
    m_segmentHasWords = false;
    m_aborted = false;
    const double fps = pCore->getCurrentFps();
    m_analyzeZone = bool(subClip) || zoneOnly();
    const QPoint zone = subClip ? subClip->zone() : clip->zone();
    m_clipOffset = m_analyzeZone ? GenTime(zone.x(), fps).seconds() : 0.;
    m_clipDuration = m_analyzeZone ? GenTime(zone.y() - zone.x(), fps).seconds() : clip->duration().seconds();
    m_lastSpeechEnd = m_clipOffset;
    setProgress(true);
    if (clip->clipType() == ClipType::Playlist) {
        startAudioExtraction();
    } else {
        launchRecognition(m_sourceUrl);
    }
}

void TextBasedEdit::startAudioExtraction()
{
    if (!openTemporaryAudio(m_playlistWav)) {
        setProgress(false);
        showMessage(i18n("Cannot create temporary file."), MessageType::Warning);
        return;
    }
    showMessage(i18n("Extracting audio for %1.", m_clipName));
    m_extractionProgress.clear();
    connect(&m_audioExtraction, &QProcess::readyReadStandardOutput, this, [this] {
        m_extractionProgress += m_audioExtraction.readAllStandardOutput();
        static const QRegularExpression percentage(QStringLiteral("percentage:\\s*(\\d+)\\b"));
        auto progress = percentage.globalMatch(QString::fromUtf8(m_extractionProgress));
        qsizetype consumed = 0;
        int percent = m_progress;
        while (progress.hasNext()) {
            const auto match = progress.next();
            if (match.capturedEnd() == m_extractionProgress.size()) {
                break;
            }
            consumed = match.capturedEnd();
            percent = match.capturedView(1).toInt();
        }
        m_extractionProgress.remove(0, consumed);
        if (m_extractionProgress.size() > 128) {
            m_extractionProgress = m_extractionProgress.right(128);
        }
        setProgress(true, percent);
    });
    const auto finishExtraction = [this](bool success) {
        disconnect(&m_audioExtraction, nullptr, this, nullptr);
        if (success && !m_aborted) {
            launchRecognition(m_playlistWav.fileName());
            return;
        }
        m_playlistWav.remove();
        showMessage(m_aborted ? i18n("Speech recognition aborted.") : i18n("Audio extract failed."), MessageType::Warning);
        endRecognition();
    };
    connect(&m_audioExtraction, &QProcess::finished, this, [finishExtraction](int code, QProcess::ExitStatus status) {
        finishExtraction(status == QProcess::NormalExit && code == 0);
    });
    connect(&m_audioExtraction, &QProcess::errorOccurred, this, [finishExtraction](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) {
            finishExtraction(false);
        }
    });
    const QString source = m_sourceUrl.endsWith(QLatin1String(".wmproj"), Qt::CaseInsensitive) ? QStringLiteral("xml:%1").arg(m_sourceUrl) : m_sourceUrl;
    m_audioExtraction.setProcessChannelMode(QProcess::MergedChannels);
    m_audioExtraction.start(WunjoSettings::meltpath(),
                            {QStringLiteral("-progress"), source, QStringLiteral("-consumer"), QStringLiteral("avformat:%1").arg(m_playlistWav.fileName()),
                             QStringLiteral("vn=1"), QStringLiteral("ar=16000")});
}

void TextBasedEdit::launchRecognition(const QString &source)
{
    QStringList args{m_stt->speechScript(), QStringLiteral("--src=%1").arg(source), QStringLiteral("--model=%1").arg(m_selectedModel),
                     QStringLiteral("--ffmpeg_path=%1").arg(WunjoSettings::ffmpegpath())};
    if (whisper()) {
        QString language = languageEnabled() ? m_languages.value(m_languageIndex).toMap().value(QStringLiteral("code")).toString().simplified() : QString();
        if (language == QLatin1String("auto")) {
            language.clear();
        }
        if (WunjoSettings::whisperDisableFP16()) {
            language.append(QStringLiteral(" fp16=False"));
        }
        args << QStringLiteral("--language=%1").arg(language)
             << QStringLiteral("--task=%1").arg(translate() && translationEnabled() ? QStringLiteral("translate") : QStringLiteral("transcribe"));
        if (!WunjoSettings::whisperDevice().isEmpty()) {
            args << QStringLiteral("--device=%1").arg(WunjoSettings::whisperDevice());
        }
        if (m_analyzeZone) {
            if (!openTemporaryAudio(m_zoneWav)) {
                m_playlistWav.remove();
                setProgress(false);
                showMessage(i18n("Cannot create temporary file."), MessageType::Warning);
                return;
            }
            args << QStringLiteral("--temporary_file=%1").arg(m_zoneWav.fileName());
        }
    } else {
        args << QStringLiteral("--model_directory=%1").arg(m_stt->modelFolder());
    }
    if (m_analyzeZone) {
        args << QStringLiteral("--in_point=%1").arg(m_clipOffset) << QStringLiteral("--out_point=%1").arg(m_clipDuration);
    }
    showMessage(i18n("Starting speech recognition on %1.", m_clipName));
    setProgress(true);
    m_speechJob.start(m_stt->venvPythonExecs().python, args);
}

void TextBasedEdit::abortRecognition()
{
    if (!m_busy) {
        return;
    }
    m_aborted = true;
    if (m_audioExtraction.state() != QProcess::NotRunning) {
        m_audioExtraction.kill();
    } else if (m_speechJob.state() != QProcess::NotRunning) {
        m_speechJob.kill();
    }
}

void TextBasedEdit::readRecognitionOutput(bool finished)
{
    m_stdout += m_speechJob.readAllStandardOutput();
    if (whisper()) {
        qsizetype start = 0;
        for (qsizetype end = m_stdout.indexOf('\n'); end >= 0; end = m_stdout.indexOf('\n', start)) {
            parseWhisperOutput(m_stdout.mid(start, end - start));
            start = end + 1;
        }
        m_stdout.remove(0, start);
        if (finished && !m_stdout.isEmpty()) {
            parseWhisperOutput(m_stdout);
            m_stdout.clear();
        }
    } else {
        // Vosk emits consecutive, pretty-printed objects without a record separator.
        qsizetype start = m_stdout.indexOf('{');
        while (start >= 0) {
            const qsizetype end = m_stdout.indexOf("\n}", start);
            if (end < 0) {
                break;
            }
            parseVoskOutput(m_stdout.mid(start, end + 2 - start));
            start = m_stdout.indexOf('{', end + 2);
        }
        if (start < 0) {
            m_stdout.clear();
        } else if (finished) {
            parseVoskOutput(m_stdout.mid(start));
            m_stdout.clear();
        } else {
            m_stdout.remove(0, start);
        }
    }
    refreshTranscript();
}

void TextBasedEdit::readRecognitionError()
{
    const QString log = QString::fromUtf8(m_speechJob.readAllStandardError());
    m_errorString.append(log);
    if (whisper()) {
        static const QRegularExpression percentage(QStringLiteral("(\\d+)%\\|"));
        const auto match = percentage.match(m_errorString, qMax<qsizetype>(0, m_errorString.size() - log.size() - 4));
        if (match.hasMatch()) {
            setProgress(true, match.capturedView(1).toInt());
        }
    }
}

void TextBasedEdit::appendWord(QTextCursor &cursor, const QString &word, double start, double end)
{
    QTextCharFormat format;
    format.setAnchor(true);
    format.setAnchorHref(QStringLiteral("%1#%2:%3").arg(m_binId, QString::number(start, 'g', 16), QString::number(end, 'g', 16)));
    cursor.insertText(word, format);
    cursor.setCharFormat(QTextCharFormat());
}

void TextBasedEdit::appendSilence(double nextStart)
{
    const double fps = pCore->getCurrentFps();
    const int end = GenTime(nextStart).frames(fps) - 1;
    if (end <= GenTime(m_lastSpeechEnd).frames(fps)) {
        return;
    }
    QTextCursor cursor(m_transcript->document);
    cursor.movePosition(QTextCursor::End);
    if (!cursor.block().text().isEmpty()) {
        cursor.insertBlock();
    }
    appendWord(cursor, i18n("No speech"), m_lastSpeechEnd, GenTime(end, fps).seconds());
}

void TextBasedEdit::parseWhisperOutput(const QByteArray &line)
{
    static const QRegularExpression timingLine(QStringLiteral(R"(^\[([^>]+)>([^\]]+)\](.*)$)"));
    const QString text = QString::fromUtf8(line).trimmed();
    const auto match = timingLine.match(text);
    if (!match.hasMatch()) {
        if (text.startsWith(QStringLiteral("Detected "))) {
            showMessage(text);
        }
        return;
    }
    const double start = match.capturedView(1).toDouble() + m_clipOffset;
    const double end = match.capturedView(2).toDouble() + m_clipOffset;
    const QString word = match.captured(3).trimmed();
    if (word.isEmpty()) {
        if (m_inWhisperSegment && m_segmentHasWords) {
            m_lastSpeechEnd = m_whisperSegmentEnd;
        }
        m_whisperSegmentEnd = end;
        m_inWhisperSegment = true;
        m_segmentHasWords = false;
        appendSilence(start);
        return;
    }
    if (!m_inWhisperSegment) {
        return;
    }
    QTextCursor cursor(m_transcript->document);
    cursor.movePosition(QTextCursor::End);
    if (!cursor.block().text().isEmpty()) {
        if (m_segmentHasWords) {
            cursor.insertText(QStringLiteral(" "), QTextCharFormat());
        } else {
            cursor.insertBlock();
        }
    }
    appendWord(cursor, word, start, end);
    m_segmentHasWords = true;
}

void TextBasedEdit::parseVoskOutput(const QByteArray &data)
{
    const QJsonArray words = QJsonDocument::fromJson(data).object().value(QLatin1String("result")).toArray();
    if (words.isEmpty()) {
        return;
    }
    const double start = words.first().toObject().value(QLatin1String("start")).toDouble() + m_clipOffset;
    appendSilence(start);
    QTextCursor cursor(m_transcript->document);
    cursor.movePosition(QTextCursor::End);
    if (!cursor.block().text().isEmpty()) {
        cursor.insertBlock();
    }
    for (const auto &value : words) {
        const auto word = value.toObject();
        if (!cursor.atBlockStart()) {
            cursor.insertText(QStringLiteral(" "), QTextCharFormat());
        }
        m_lastSpeechEnd = word.value(QLatin1String("end")).toDouble() + m_clipOffset;
        appendWord(cursor, word.value(QLatin1String("word")).toString(), word.value(QLatin1String("start")).toDouble() + m_clipOffset, m_lastSpeechEnd);
    }
    if (m_clipDuration > 0.) {
        setProgress(true, qRound(100 * (m_lastSpeechEnd - m_clipOffset) / m_clipDuration));
    }
}

void TextBasedEdit::finishRecognition(int exitCode, QProcess::ExitStatus status)
{
    readRecognitionOutput(true);
    readRecognitionError();
    m_zoneWav.remove();
    m_playlistWav.remove();
    const MessageAction logAction = m_errorString.isEmpty() ? MessageAction::None : MessageAction::ShowLog;
    if (m_aborted || status == QProcess::CrashExit) {
        showMessage(i18n("Speech recognition aborted."), MessageType::Warning, logAction);
    } else if (m_errorString.contains(QStringLiteral("ModuleNotFoundError"))) {
        showMessage(i18n("Error, please check the speech to text configuration."), MessageType::Warning, MessageAction::Configure);
    } else if (exitCode != 0) {
        showMessage(i18n("Speech recognition failed."), MessageType::Warning, logAction);
    } else if (m_transcript->paragraphs.isEmpty()) {
        showMessage(i18n("No speech detected."), MessageType::Information, logAction);
    } else {
        if (!whisper()) {
            appendSilence(m_clipOffset + m_clipDuration);
        }
        showMessage(i18n("Speech recognition finished."), MessageType::Positive);
        const auto clip = m_currentClip.lock();
        if (clip && clip == pCore->bin()->getBinClip(m_binId)) {
            const QString key = QStringLiteral("wunjo:speech");
            pCore->bin()->slotEditClipCommand(m_binId, {{key, clip->getProducerProperty(key)}}, {{key, m_transcript->document->toHtml()}});
        }
    }
    refreshTranscript(true);
    endRecognition();
}

void TextBasedEdit::endRecognition()
{
    setProgress(false);
    if (m_engineUpdatePending) {
        updateEngine();
    }
    // The selected bin clip may have changed while the process was running.
    const QString activeId = pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId();
    const auto activeItem = pCore->projectItemModel()->getItemByBinId(activeId);
    const auto subClip = std::dynamic_pointer_cast<ProjectSubClip>(activeItem);
    const auto activeClip = subClip ? subClip->getMasterClip() : std::dynamic_pointer_cast<ProjectClip>(activeItem);
    if (!activeClip || activeClip != m_currentClip.lock()) {
        openClip(activeClip);
    }
}

bool TextBasedEdit::loadReferencePlaylist(const std::shared_ptr<ProjectClip> &clip)
{
    const QString reference = clip->getProducerProperty(QStringLiteral("wunjo:baseid"));
    const auto source = reference.isEmpty() ? nullptr : pCore->bin()->getBinClip(reference);
    if (!source) {
        return false;
    }
    m_playlistId = clip->binId();
    m_playlist = clip->url();
    m_binId = reference;
    m_sourceUrl = source->url();
    m_transcript->document->setHtml(source->getProducerProperty(QStringLiteral("wunjo:speech")));
    QVector<QPoint> zones;
    const auto ranges = clip->getProducerProperty(QStringLiteral("wunjo:cutzones")).split(QLatin1Char(';'), Qt::SkipEmptyParts);
    for (const QString &range : ranges) {
        bool startOk, endOk;
        const int start = range.section(QLatin1Char(':'), 0, 0).toInt(&startOk);
        const int end = range.section(QLatin1Char(':'), 1, 1).toInt(&endOk);
        if (startOk && endOk && start < end) {
            if (!zones.isEmpty() && start > zones.constLast().y()) {
                m_transcript->cuts.append(QPoint(zones.constLast().y(), start));
            }
            zones.append(QPoint(start, end));
        }
    }
    if (!zones.isEmpty()) {
        m_transcript->retain(zones);
    }
    return true;
}

void TextBasedEdit::openClip(const std::shared_ptr<ProjectClip> &clip)
{
    if (m_busy) {
        if (!clip && !pCore->bin()->getBinClip(m_binId)) {
            abortRecognition();
        }
        return;
    }
    if (clip && !m_playlist.isEmpty() && clip->url() == m_playlist && clip->getProducerProperty(QStringLiteral("wunjo:baseid")) == m_binId) {
        m_playlistId = clip->binId();
        return;
    }
    if (clip && clip->isValid() && clip->hasAudio() && clip == m_currentClip.lock() && m_playlistId.isEmpty()) {
        return;
    }
    ++m_transcriptRevision;
    m_currentClip = clip;
    m_binId.clear();
    m_playlistId.clear();
    m_playlist.clear();
    m_sourceUrl.clear();
    m_transcript->document->clear();
    m_transcript->cuts.clear();
    m_clipHasAudio = clip && clip->isValid() && clip->hasAudio();
    setClipName(m_clipHasAudio ? clip->clipName() : QString());
    if (m_clipHasAudio && !loadReferencePlaylist(clip)) {
        m_binId = clip->binId();
        m_sourceUrl = clip->url();
        m_transcript->document->setHtml(clip->getProducerProperty(QStringLiteral("wunjo:speech")));
    }
    Q_EMIT recognitionOptionsChanged();
    refreshTranscript(true);
    if (auto *root = rootObject()) {
        QMetaObject::invokeMethod(root, "clearSearch");
    }
}

QTextCursor TextBasedEdit::textSelection() const
{
    QTextCursor cursor(m_transcript->document);
    if (auto *root = rootObject()) {
        const int last = m_transcript->document->characterCount() - 1;
        cursor.setPosition(qBound(0, root->property("selectionStart").toInt(), last));
        cursor.setPosition(qBound(0, root->property("selectionEnd").toInt(), last), QTextCursor::KeepAnchor);
    }
    return cursor;
}

void TextBasedEdit::setTextSelection(int start, int end, bool reveal)
{
    if (auto *root = rootObject()) {
        QMetaObject::invokeMethod(root, "setEditorSelection", start, end, reveal);
    }
}

void TextBasedEdit::refreshTranscript(bool resetSelection)
{
    m_transcript->rebuild();
    Q_EMIT transcriptChanged();
    Q_EMIT paragraphSelectionChanged();
    if (resetSelection) {
        setTextSelection(0, 0);
    }
}

void TextBasedEdit::zoom(bool increase)
{
    const auto minimum = QFontInfo(QFontDatabase::systemFont(QFontDatabase::SmallestReadableFont)).pointSizeF();
    const qreal size = qBound(minimum, increase ? m_transcriptFontSize * 1.2 : m_transcriptFontSize / 1.2, 96.);
    if (qFuzzyCompare(size, m_transcriptFontSize)) {
        return;
    }
    m_transcriptFontSize = size;
    WunjoSettings::setSubtitleEditFontSize(size);
    m_transcript->formatting.pointSize = size;
    m_transcript->formatting.rehighlight();
    Q_EMIT transcriptFontSizeChanged();
}

bool TextBasedEdit::findText(const QString &text, bool backwards, bool incremental)
{
    if (text.isEmpty()) {
        return true;
    }
    const QStringList terms = text.simplified().split(QLatin1Char(' '), Qt::SkipEmptyParts);
    QStringList escaped;
    std::transform(terms.cbegin(), terms.cend(), std::back_inserter(escaped), [](const QString &term) { return QRegularExpression::escape(term); });
    if (escaped.isEmpty()) {
        return true;
    }
    const QRegularExpression query(escaped.join(QStringLiteral("[\\s\\x{00a0}]+")), QRegularExpression::CaseInsensitiveOption);
    const QTextDocument::FindFlags flags = backwards ? QTextDocument::FindBackward : QTextDocument::FindFlags{};
    const auto selection = textSelection();
    QTextCursor match = m_transcript->document->find(query, backwards || incremental ? selection.selectionStart() : selection.selectionEnd(), flags);
    if (match.isNull()) {
        match = m_transcript->document->find(query, backwards ? m_transcript->document->characterCount() - 1 : 0, flags);
    }
    if (match.isNull()) {
        return false;
    }
    clearParagraphSelection();
    setTextSelection(match.selectionStart(), match.selectionEnd());
    selectWholeWords();
    return true;
}

void TextBasedEdit::seekWord(int position)
{
    if (m_busy || position < 0 || position >= m_transcript->document->characterCount() - 1) {
        return;
    }
    if (const auto timing = m_transcript->timingIn(position, position + 1)) {
        pCore->getMonitor(Wunjo::ClipMonitor)->requestSeek(timing->frames().x());
    }
}

void TextBasedEdit::selectWholeWords()
{
    const QTextCursor selection = textSelection();
    if (!selection.hasSelection()) {
        return;
    }
    int start = selection.selectionStart();
    int end = selection.selectionEnd();
    const auto *document = m_transcript->document;
    while (start < end && document->characterAt(start).isSpace()) {
        ++start;
    }
    while (end > start && document->characterAt(end - 1).isSpace()) {
        --end;
    }
    if (start == end) {
        return;
    }
    // Anchor formats mark the exact speech tokens, including punctuation.
    const auto boundary = [document](int position, bool first) {
        const auto block = document->findBlock(position);
        for (auto it = block.begin(); !it.atEnd(); ++it) {
            const auto fragment = it.fragment();
            if (fragment.contains(position) && fragment.charFormat().isAnchor()) {
                return first ? fragment.position() : fragment.position() + fragment.length();
            }
        }
        return first ? position : position + 1;
    };
    setTextSelection(boundary(start, true), boundary(end - 1, false), false);
}

void TextBasedEdit::clearParagraphSelection()
{
    if (!m_transcript->selected.isEmpty()) {
        m_transcript->selected.clear();
        Q_EMIT paragraphSelectionChanged();
    }
}

void TextBasedEdit::selectParagraph(int row, bool toggle, bool extend, bool play)
{
    auto &transcript = *m_transcript;
    if (m_busy || row < 0 || row >= transcript.paragraphs.size()) {
        return;
    }
    auto &selected = transcript.selected;
    if (toggle && !play) {
        if (!selected.removeOne(row)) {
            selected.append(row);
            std::sort(selected.begin(), selected.end());
        }
    } else if (extend && transcript.anchorRow >= 0) {
        const int firstRow = qMin(row, transcript.anchorRow);
        const int lastRow = qMax(row, transcript.anchorRow);
        selected.clear();
        for (int i = firstRow; i <= lastRow; ++i) {
            selected.append(i);
        }
    } else {
        selected = {row};
    }
    if (!extend) {
        transcript.anchorRow = row;
    }
    Q_EMIT paragraphSelectionChanged();
    if (selected.isEmpty()) {
        setTextSelection(transcript.paragraphs.at(row).start, transcript.paragraphs.at(row).start, false);
        return;
    }
    const int active = selected.contains(row) ? row : selected.constLast();
    const auto activeRow = transcript.paragraphs.at(active);
    int first = active;
    int last = active;
    while (selected.contains(first - 1)) {
        --first;
    }
    while (selected.contains(last + 1)) {
        ++last;
    }
    setTextSelection(activeRow.start, activeRow.end, false);
    loadMonitorZone({transcript.paragraphs.at(first).timing.start, transcript.paragraphs.at(last).timing.end}, play);
}

void TextBasedEdit::deleteItem()
{
    if (m_busy) {
        return;
    }
    QVector<QPair<int, int>> ranges;
    if (m_transcript->selected.isEmpty()) {
        const auto selection = textSelection();
        if (selection.hasSelection()) {
            ranges.append({selection.selectionStart(), selection.selectionEnd()});
        }
    } else {
        for (int row : std::as_const(m_transcript->selected)) {
            const auto &paragraph = m_transcript->paragraphs.at(row);
            ranges.append({paragraph.start, paragraph.end});
        }
    }
    removeRanges(ranges, i18nc("@action", "Edit clip text"));
}

void TextBasedEdit::removeRanges(const QVector<QPair<int, int>> &ranges, const QString &description)
{
    auto &transcript = *m_transcript;
    struct Removal {
        int start;
        int end;
        QTextDocumentFragment fragment;
        QPoint cut;
    };
    QVector<Removal> removals;
    for (const auto &[start, rangeEnd] : ranges) {
        const auto timing = transcript.timingIn(start, rangeEnd);
        if (!timing || timing->start >= timing->end) {
            continue;
        }
        int end = rangeEnd;
        QTextCursor cursor(transcript.document);
        cursor.setPosition(end);
        if (cursor.atBlockEnd() && !cursor.atEnd()) {
            ++end;
        }
        cursor.setPosition(start);
        cursor.setPosition(end, QTextCursor::KeepAnchor);
        removals.append({start, end, cursor.selection(), timing->frames()});
    }
    if (removals.isEmpty()) {
        return;
    }

    const auto apply = [editor = QPointer<TextBasedEdit>(this), revision = m_transcriptRevision, removals](bool undo) {
        if (!editor || editor->m_transcriptRevision != revision) {
            return true;
        }
        auto &transcript = *editor->m_transcript;
        QTextCursor cursor(transcript.document);
        cursor.beginEditBlock();
        if (undo) {
            for (const Removal &removal : removals) {
                cursor.setPosition(removal.start);
                cursor.insertFragment(removal.fragment);
                transcript.cuts.removeOne(removal.cut);
            }
        } else {
            for (auto it = removals.crbegin(); it != removals.crend(); ++it) {
                cursor.setPosition(it->start);
                cursor.setPosition(it->end, QTextCursor::KeepAnchor);
                cursor.removeSelectedText();
                transcript.cuts.append(it->cut);
            }
        }
        cursor.endEditBlock();
        editor->refreshTranscript();
        editor->setTextSelection(removals.first().start, removals.first().start, false);
        if (!editor->m_playlist.isEmpty()) {
            editor->updatePlaylist(editor->m_playlist, false);
        }
        return true;
    };
    apply(false);
    pCore->pushUndo([apply] { return apply(true); }, [apply] { return apply(false); }, description);
}

void TextBasedEdit::removeSilence()
{
    if (m_busy) {
        return;
    }
    QVector<QPair<int, int>> ranges;
    for (const auto &paragraph : std::as_const(m_transcript->paragraphs)) {
        if (m_transcript->document->findBlock(paragraph.start).text().simplified() == i18n("No speech")) {
            ranges.append({paragraph.start, paragraph.end});
        }
    }
    removeRanges(ranges, i18nc("@action", "Remove non speech zones"));
}

void TextBasedEdit::insertToTimeline()
{
    const auto zones = m_transcript->selectedZones(textSelection());
    if (m_busy || zones.isEmpty()) {
        return;
    }
    Fun undo = [] { return true; };
    Fun redo = [] { return true; };
    for (const QPoint &zone : zones) {
        if (zone.y() > zone.x()) {
            pCore->window()->getCurrentTimeline()->controller()->insertZone(m_binId, zone, false, undo, redo);
        }
    }
    pCore->pushUndo(undo, redo, i18nc("@action", "Insert speech selection"));
}

void TextBasedEdit::createSequence()
{
    const auto zones = m_transcript->exportZones();
    if (m_busy || zones.isEmpty()) {
        return;
    }
    const auto clip = pCore->bin()->getBinClip(m_binId);
    if (!clip) {
        return;
    }
    Fun undo = [] { return true; };
    Fun redo = [] { return true; };
    const QString id = pCore->activeBin()->buildSequenceClipWithUndo(undo, redo, -1, -1, clip->clipName());
    if (id.isEmpty() || id == QLatin1String("-1")) {
        return;
    }
    for (const QPoint &zone : zones) {
        if (zone.y() > zone.x()) {
            pCore->window()->getCurrentTimeline()->controller()->insertZone(m_binId, zone, false, undo, redo);
        }
    }
    pCore->pushUndo(undo, redo, i18nc("@action", "Create sequence clip"));
}

QString TextBasedEdit::suggestedPlaylistPath() const
{
    QString path;
    int number = 1;
    do {
        path = QStringLiteral("%1-cut%2.wmproj").arg(m_sourceUrl).arg(number++);
    } while (QFileInfo::exists(path));
    return QDir::toNativeSeparators(path);
}

QUrl TextBasedEdit::playlistFolder() const
{
    return QUrl::fromLocalFile(QFileInfo(m_sourceUrl).absolutePath());
}

QUrl TextBasedEdit::resolvePlaylistPath(const QString &path) const
{
    const QUrl url = QUrl::fromUserInput(path.trimmed(), QFileInfo(m_sourceUrl).absolutePath(), QUrl::AssumeLocalFile);
    if (!url.isLocalFile() || url.toLocalFile().isEmpty() || QFileInfo(url.toLocalFile()).isDir()) {
        return {};
    }
    return QFileInfo(url.toLocalFile()).suffix().isEmpty() ? QUrl::fromLocalFile(url.toLocalFile() + QStringLiteral(".wmproj")) : url;
}

bool TextBasedEdit::playlistExists(const QUrl &url) const
{
    return url.isLocalFile() && QFileInfo::exists(url.toLocalFile());
}

void TextBasedEdit::savePlaylist(const QUrl &url)
{
    if (m_busy || !url.isLocalFile() || url.toLocalFile().isEmpty()) {
        return;
    }
    const QFileInfo target(url.toLocalFile());
    if (target == QFileInfo(m_sourceUrl)) {
        showMessage(i18n("Choose a different path for the edited playlist."), MessageType::Warning);
        return;
    }
    const QFileInfo directory(target.absolutePath());
    if (!directory.isDir() || !directory.isWritable() || (target.exists() && !target.isWritable())) {
        showMessage(i18n("Cannot save playlist to %1.", target.absoluteFilePath()), MessageType::Warning);
        return;
    }
    updatePlaylist(target.absoluteFilePath(), true);
}

void TextBasedEdit::updatePlaylist(const QString &path, bool createNew)
{
    const auto zones = createNew ? m_transcript->selectedZones(textSelection()) : m_transcript->exportZones();
    if (zones.isEmpty()) {
        showMessage(i18n("No text to export"));
        return;
    }
    QStringList ranges;
    for (const QPoint &zone : zones) {
        ranges << QStringLiteral("%1:%2").arg(zone.x()).arg(zone.y());
    }
    const QMap<QString, QString> properties{{QStringLiteral("wunjo:baseid"), m_binId},
                                            {QStringLiteral("wunjo:cutzones"), ranges.join(QLatin1Char(';'))}};
    m_playlist = path;
    pCore->activeBin()->savePlaylist(m_binId, path, zones, properties, createNew);
    setClipName(QFileInfo(path).fileName());
}

void TextBasedEdit::addBookmark()
{
    if (m_busy || !pCore->bin()->getBinClip(m_binId)) {
        return;
    }
    const auto selection = textSelection();
    QMap<int, std::pair<QString, int>> zones;
    if (m_transcript->selected.isEmpty()) {
        const auto timing = m_transcript->timingIn(selection.selectionStart(), selection.selectionEnd());
        if (timing) {
            const QPoint frames = timing->frames();
            zones.insert(frames.x(), {selection.selectedText().simplified(), frames.y()});
        }
    } else {
        for (int row : std::as_const(m_transcript->selected)) {
            const auto &paragraph = m_transcript->paragraphs.at(row);
            const QPoint frames = paragraph.timing.frames();
            zones.insert(frames.x(), {m_transcript->document->findBlock(paragraph.start).text(), frames.y()});
        }
    }
    QMap<int, QString> markers;
    const int position = pCore->getMonitor(Wunjo::ClipMonitor)->position();
    if (zones.size() == 1 && position > zones.firstKey() && position < zones.first().second) {
        markers.insert(position, QString());
    } else {
        for (auto it = zones.cbegin(); it != zones.cend(); ++it) {
            markers.insert(it.key(), it->first);
        }
    }
    if (!markers.isEmpty()) {
        pCore->bin()->addClipMarker(m_binId, markers);
    }
}
