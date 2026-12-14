/*
    SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "speechdialog.h"

#include "bin/model/subtitlemodel.hpp"
#include "core.h"
#include "doc/wunjodoc.h"
#include "mainwindow.h"
#include "pythoninterfaces/speechtotextvosk.h"
#include "pythoninterfaces/speechtotextwhisper.h"
#include "timeline2/model/timelineitemmodel.hpp"
#include "wunjosettings.h"
#include "xml/xml.hpp"

#include "mlt++/MltConsumer.h"
#include "mlt++/MltProfile.h"
#include "mlt++/MltTractor.h"

#include <KLocalizedString>
#include <QDir>
#include <QDomDocument>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QQmlComponent>
#include <QQuickWindow>
#include <QRegularExpression>
#include <QSaveFile>
#include <QTemporaryDir>
#include <QThread>
#include <QTimer>
#include <QtConcurrent/QtConcurrentRun>
#include <algorithm>
#include <limits>
#include <utility>

namespace {
QVariantList languageChoices(const QMap<QString, QString> &languages)
{
    QVariantList choices;
    choices.reserve(languages.size());
    for (auto language = languages.cbegin(); language != languages.cend(); ++language) {
        choices.append(QVariantMap{{QStringLiteral("label"), language.key()}, {QStringLiteral("code"), language.value()}});
    }
    return choices;
}

QString languageCode(const QVariantList &choices, int index)
{
    return choices.value(index).toMap().value(QStringLiteral("code")).toString();
}

int languageIndex(const QVariantList &choices, const QString &code, int fallback = 0)
{
    for (int i = 0; i < choices.size(); ++i) {
        if (languageCode(choices, i) == code) {
            return i;
        }
    }
    return fallback;
}

QVariantList seamlessLanguageChoices();

bool keepAudioTrack(const QString &scene, const QString &sequence, int trackIndex)
{
    QDomDocument document;
    QFile input(scene);
    if (!input.open(QIODevice::ReadOnly) || !document.setContent(&input)) {
        return false;
    }
    input.close();

    // The saved sequence identifies its own tracks, including the black track at index zero.
    auto tractor = document.documentElement().firstChildElement(QStringLiteral("tractor"));
    for (; !tractor.isNull(); tractor = tractor.nextSiblingElement(QStringLiteral("tractor"))) {
        if (Xml::getXmlProperty(tractor, QStringLiteral("wunjo:uuid")) == sequence) {
            break;
        }
    }
    int index = 0;
    bool foundTrack = false;
    for (auto track = tractor.firstChildElement(QStringLiteral("track")); !track.isNull(); track = track.nextSiblingElement(QStringLiteral("track"))) {
        if (index++ == trackIndex) {
            foundTrack = true;
        } else {
            track.setAttribute(QStringLiteral("hide"), QStringLiteral("audio"));
        }
    }
    if (!foundTrack) {
        return false;
    }

    QSaveFile output(scene);
    const QByteArray xml = document.toByteArray(1);
    return output.open(QIODevice::WriteOnly) && output.write(xml) == xml.size() && output.commit();
}

bool exportAudio(const QString &scene, const QString &audio, QPoint frames, const QString &sequence, int audioTrackIndex,
                 const std::shared_ptr<std::atomic_bool> &cancelled)
{
    if (cancelled->load() || (audioTrackIndex >= 0 && !keepAudioTrack(scene, sequence, audioTrackIndex))) {
        return false;
    }
    Mlt::Profile profile;
    const auto producer = [&] {
        QReadLocker lock(&pCore->xmlMutex);
        return std::make_unique<Mlt::Producer>(profile, "xml", scene.toUtf8().constData());
    }();
    if (!producer->is_valid()) {
        return false;
    }
    Mlt::Consumer consumer(profile, "avformat", audio.toUtf8().constData());
    if (!consumer.is_valid()) {
        return false;
    }

    consumer.set("terminate_on_pause", 1);
    consumer.set("properties", "WAV");
    producer->set_in_and_out(frames.x(), frames.y() - 1);
    if (consumer.connect(*producer) != 0 || consumer.start() != 0) {
        return false;
    }
    while (!consumer.is_stopped() && !cancelled->load()) {
        QThread::msleep(25);
    }
    consumer.stop();
    return !cancelled->load() && QFileInfo(audio).size() > 44;
}
} // namespace

SpeechDialog::SpeechDialog(std::shared_ptr<TimelineItemModel> timeline, QPoint zone, int track, QObject *parent)
    : QObject(parent)
    , m_timeline(std::move(timeline))
    , m_sourceZone(zone)
    , m_selectedTrack(track)
    , m_project(pCore->currentDoc())
{
    if (WunjoSettings::speechEngine() == QLatin1String("whisper")) {
        m_stt = std::make_unique<SpeechToTextWhisper>(this);
        m_languages = languageChoices(m_stt->speechLanguages());
        if (WunjoSettings::enableSeamless()) {
            m_seamlessLanguages = seamlessLanguageChoices();
        }
    } else {
        m_stt = std::make_unique<SpeechToTextVosk>(this);
    }
    m_defaults = {{QStringLiteral("language"), languageIndex(m_languages, WunjoSettings::whisperLanguage())},
                  {QStringLiteral("translate"), WunjoSettings::whisperTranslate()},
                  {QStringLiteral("seamless"), WunjoSettings::srtSeamlessTranslate()},
                  {QStringLiteral("seamlessInput"), languageIndex(m_seamlessLanguages, WunjoSettings::seamless_input())},
                  {QStringLiteral("seamlessOutput"), languageIndex(m_seamlessLanguages, WunjoSettings::seamless_output())},
                  {QStringLiteral("limitLineWidth"), WunjoSettings::cutWhisperMaxChars()},
                  {QStringLiteral("maxLineWidth"), WunjoSettings::whisperMaxChars()}};
    m_source = Source(qBound(int(Source::FullProject), WunjoSettings::subtitleMode(), int(Source::SelectedClip)));
    m_range = analysisRange(m_source);
    updateModels(m_stt->getInstalledModels());
    connect(pCore.get(), &Core::speechModelUpdate, this, [this](SpeechToTextEngine::EngineType engine, const QStringList &names) {
        if (m_stt->engineType() == engine) {
            updateModels(names);
        }
    });
    if (m_project) {
        connect(m_project.data(), &QObject::destroyed, this, &SpeechDialog::abort);
    }

    m_speechJob.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_speechJob, &QProcess::readyReadStandardOutput, this, [this] { readOutput(); });
    connect(&m_speechJob, &QProcess::finished, this, &SpeechDialog::finishRecognition);
    connect(&m_speechJob, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) {
            m_log.append(m_speechJob.errorString());
            Q_EMIT logChanged();
            finishRecognition(-1, QProcess::NormalExit);
        }
    });
    connect(&m_audioExport, &QFutureWatcher<bool>::finished, this, [this] { audioExportFinished(m_audioExport.result()); });
    m_dependenciesReady = m_stt->useSystemPython();
    m_lineWidthAvailable = m_dependenciesReady;
    m_checkingDependencies = !m_dependenciesReady;
}

SpeechDialog::~SpeechDialog()
{
    disconnect(&m_speechJob, nullptr, this, nullptr);
    disconnect(&m_audioExport, nullptr, this, nullptr);
    abort();
    if (m_audioExport.isRunning()) {
        m_audioExport.waitForFinished();
    }
    if (m_speechJob.state() != QProcess::NotRunning) {
        m_speechJob.waitForFinished();
    }
}

void SpeechDialog::exec(QWindow *owner)
{
    QQmlComponent component(Core::sharedQmlEngine());
    component.loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("AutomaticSubtitlingDialog"));
    std::unique_ptr<QObject> object(component.createWithInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(this)}}));
    auto *window = qobject_cast<QQuickWindow *>(object.get());
    if (!window) {
        qWarning().noquote() << component.errorString();
        return;
    }

    window->setTransientParent(owner);
    window->setModality(owner ? Qt::WindowModal : Qt::ApplicationModal);
    if (owner) {
        window->setScreen(owner->screen());
        window->setPosition(owner->geometry().center() - QPoint(window->width() / 2, window->height() / 2));
        connect(owner, &QObject::destroyed, window, &QWindow::close);
    }
    if (m_project) {
        connect(m_project.data(), &QObject::destroyed, window, &QWindow::close);
    }
    bool openSettings = false;
    connect(this, &SpeechDialog::configureRequested, window, [&] {
        openSettings = true;
        window->close();
    });

    QEventLoop loop;
    connect(window, &QWindow::visibleChanged, &loop, [&loop](bool visible) {
        if (!visible) {
            loop.quit();
        }
    });
    window->show();
    window->requestActivate();
    if (m_checkingDependencies) {
        QTimer::singleShot(0, this, &SpeechDialog::checkDependencies);
    }
    if (window->isVisible()) {
        loop.exec();
    }
    object.reset();
    if (openSettings) {
        pCore->window()->slotShowPreferencePage(Wunjo::PageSpeech);
    }
}

bool SpeechDialog::whisper() const
{
    return m_stt->engineType() == SpeechToTextEngine::EngineWhisper;
}

QVariantList SpeechDialog::models() const
{
    QVariantList choices;
    choices.reserve(m_models.size());
    for (const QString &name : m_models) {
        QString label = name;
        if (whisper()) {
            label[0] = label.at(0).toUpper();
        }
        choices.append(QVariantMap{{QStringLiteral("label"), label}, {QStringLiteral("code"), name}});
    }
    return choices;
}

int SpeechDialog::modelIndex() const
{
    return m_modelIndex;
}

QVariantList SpeechDialog::languages() const
{
    return m_languages;
}

QVariantList SpeechDialog::seamlessLanguages() const
{
    return m_seamlessLanguages;
}

QVariantMap SpeechDialog::defaults() const
{
    return m_defaults;
}

int SpeechDialog::sourceMode() const
{
    return int(m_source);
}

QString SpeechDialog::sourceError() const
{
    return m_range.error;
}

bool SpeechDialog::checkingDependencies() const
{
    return m_checkingDependencies;
}

bool SpeechDialog::requiresConfiguration() const
{
    return m_models.isEmpty() || (!m_checkingDependencies && !m_dependenciesReady);
}

bool SpeechDialog::canLimitLineWidth() const
{
    return m_lineWidthAvailable;
}

bool SpeechDialog::canProcess() const
{
    return m_dependenciesReady && m_modelIndex >= 0 && m_range.error.isEmpty() && !busy();
}

bool SpeechDialog::busy() const
{
    return bool(m_cancelled);
}

bool SpeechDialog::exporting() const
{
    return m_exporting;
}

int SpeechDialog::progress() const
{
    return m_progress;
}

QString SpeechDialog::message() const
{
    return m_message;
}

bool SpeechDialog::warning() const
{
    return m_messageType == Message::Warning;
}

bool SpeechDialog::succeeded() const
{
    return m_messageType == Message::Success;
}

QString SpeechDialog::log() const
{
    return m_log;
}


void SpeechDialog::updateModels(QStringList names)
{
    names.removeAll(QString());
    names.removeDuplicates();
    m_models = std::move(names);
    const QString preferred = whisper() ? WunjoSettings::whisperModel() : WunjoSettings::vosk_srt_model();
    m_modelIndex = m_models.isEmpty() ? -1 : qMax(0, int(m_models.indexOf(preferred)));
    Q_EMIT modelsChanged();
    Q_EMIT stateChanged();
}

void SpeechDialog::checkDependencies()
{
    m_dependenciesReady = m_stt->checkSetup();
    m_lineWidthAvailable = m_stt->optionalDependencyAvailable(QLatin1String("srt_equalizer"));
    m_checkingDependencies = false;
    Q_EMIT stateChanged();
}

void SpeechDialog::configure()
{
    if (!busy()) {
        Q_EMIT configureRequested();
    }
}

void SpeechDialog::selectModel(int index)
{
    if (busy() || index < 0 || index >= m_models.size() || index == m_modelIndex) {
        return;
    }
    m_modelIndex = index;
    if (whisper()) {
        WunjoSettings::setWhisperModel(m_models.at(index));
    } else {
        WunjoSettings::setVosk_srt_model(m_models.at(index));
    }
    Q_EMIT modelsChanged();
}

void SpeechDialog::selectSource(int mode)
{
    if (busy() || mode < int(Source::FullProject) || mode > int(Source::SelectedClip)) {
        return;
    }
    m_source = Source(mode);
    m_range = analysisRange(m_source);
    WunjoSettings::setSubtitleMode(mode);
    setMessage({}, Message::None);
    Q_EMIT sourceChanged();
    Q_EMIT stateChanged();
}

int SpeechDialog::audioTrack(int track) const
{
    if (!m_timeline->isTrack(track)) {
        return -1;
    }
    return m_timeline->isAudioTrack(track) ? track : m_timeline->getMirrorAudioTrackId(track);
}

SpeechDialog::Range SpeechDialog::analysisRange(Source mode) const
{
    const int duration = m_timeline->duration();
    Range range{m_sourceZone, -1, {}};
    switch (mode) {
    case Source::FullProject:
        range.frames = QPoint(0, duration);
        break;
    case Source::TimelineZone:
        break;
    case Source::TrackZone:
        range.track = audioTrack(m_selectedTrack);
        if (range.track < 0) {
            range.error = i18n("No audio track found");
        }
        break;
    case Source::SelectedClip: {
        int firstPosition = std::numeric_limits<int>::max();
        int clipId = -1;
        for (const int id : m_timeline->getCurrentSelection()) {
            if (m_timeline->isClip(id)) {
                const int position = m_timeline->getClipPosition(id);
                if (position < firstPosition || (position == firstPosition && id < clipId)) {
                    firstPosition = position;
                    clipId = id;
                }
            }
        }
        if (clipId < 0) {
            range.error = i18n("Select a clip in timeline to perform analysis");
            break;
        }
        range.track = audioTrack(m_timeline->getClipTrackId(clipId));
        if (range.track < 0) {
            range.error = i18n("No audio track available for selected clip");
        }
        range.frames = QPoint(firstPosition, firstPosition + m_timeline->getClipPlaytime(clipId));
        break;
    }
    }
    range.frames.setX(qMax(0, range.frames.x()));
    range.frames.setY(qMin(duration, range.frames.y()));
    if (range.error.isEmpty() && range.frames.y() <= range.frames.x()) {
        range.error = i18n("Select a timeline range with audio.");
    }
    return range;
}

bool SpeechDialog::startHeadless(const QString &modelName, const QString &language, int maxLineWidth)
{
    const auto model = std::find_if(m_models.cbegin(), m_models.cend(), [&modelName](const QString &name) {
        return name.compare(modelName, Qt::CaseInsensitive) == 0;
    });
    Options options;
    options.model = model == m_models.cend() ? m_models.value(m_modelIndex) : *model;
    if (whisper() && !options.model.endsWith(QLatin1String(".en"))) {
        const int defaultLanguage = m_defaults.value(QStringLiteral("language")).toInt();
        options.language = languageCode(m_languages, language.isEmpty() ? defaultLanguage : languageIndex(m_languages, language, defaultLanguage));
    }
    options.maxLineWidth = qBound(0, maxLineWidth, 99);
    m_headless = true;
    return prepareJob(analysisRange(Source::FullProject), options);
}

void SpeechDialog::process(int language, bool translate, bool seamless, int seamlessInput, int seamlessOutput, int maxLineWidth)
{
    if (!canProcess()) {
        return;
    }

    Options options;
    options.model = m_models.value(m_modelIndex);
    if (whisper()) {
        if (!options.model.endsWith(QLatin1String(".en"))) {
            options.language = languageCode(m_languages, language);
        }
        options.translate = translate && options.model != QLatin1String("turbo");
        if (seamless && !m_seamlessLanguages.isEmpty()) {
            options.seamlessInput = languageCode(m_seamlessLanguages, seamlessInput);
            options.seamlessOutput = languageCode(m_seamlessLanguages, seamlessOutput);
            options.seamlessOutputLabel = m_seamlessLanguages.value(seamlessOutput).toMap().value(QStringLiteral("label")).toString();
            if (options.seamlessInput.isEmpty() || options.seamlessOutput.isEmpty()) {
                setMessage(i18n("Select the input and output languages for translation."), Message::Warning);
                return;
            }
        }
        options.maxLineWidth = m_lineWidthAvailable ? qBound(0, maxLineWidth, 99) : 0;
        WunjoSettings::setWhisperLanguage(options.language);
        if (options.seamlessOutput.isEmpty() && options.model != QLatin1String("turbo")) {
            WunjoSettings::setWhisperTranslate(translate);
        }
        WunjoSettings::setSrtSeamlessTranslate(!options.seamlessOutput.isEmpty());
        if (!options.seamlessOutput.isEmpty()) {
            WunjoSettings::setSeamless_input(options.seamlessInput);
            WunjoSettings::setSeamless_output(options.seamlessOutput);
        }
        if (m_lineWidthAvailable) {
            WunjoSettings::setCutWhisperMaxChars(options.maxLineWidth > 0);
            if (options.maxLineWidth > 0) {
                WunjoSettings::setWhisperMaxChars(options.maxLineWidth);
            }
        }
    }
    prepareJob(m_range, options);
}

bool SpeechDialog::prepareJob(const Range &range, const Options &options)
{
    if (busy() || !m_project || !m_timeline->hasSubtitleModel() || !range.error.isEmpty() || options.model.isEmpty()) {
        return false;
    }
    if (m_timeline->getSubtitleModel()->isLocked()) {
        setMessage(i18n("Unlock the subtitle track before importing subtitles."), Message::Warning);
        return false;
    }
    m_python = m_stt->venvPythonExecs().python;
    if (m_python.isEmpty() || m_stt->subtitleScript().isEmpty()) {
        m_dependenciesReady = false;
        Q_EMIT stateChanged();
        setMessage(i18n("Please configure speech to text."), Message::Warning);
        return false;
    }
    auto directory = std::make_unique<QTemporaryDir>(QDir::temp().absoluteFilePath(QStringLiteral("wunjo-speech-XXXXXX")));
    if (!directory->isValid()) {
        setMessage(i18n("Cannot create temporary files for speech recognition."), Message::Warning);
        return false;
    }
    const QString scene = directory->filePath(QStringLiteral("timeline.mlt"));
    if (m_timeline->sceneList(directory->path(), scene).isEmpty() || QFileInfo(scene).size() == 0) {
        setMessage(i18n("Audio export failed"), Message::Warning);
        return false;
    }

    const QString sequence = m_timeline->uuid().toString();
    const int trackIndex = range.track < 0 ? -1 : m_timeline->getTrackMltIndex(range.track);
    const QString audio = directory->filePath(QStringLiteral("speech.wav"));
    m_jobFiles = std::move(directory);
    m_cancelled = std::make_shared<std::atomic_bool>(false);
    m_jobRange = range;
    m_options = options;
    m_log.clear();
    m_outputBuffer.clear();
    Q_EMIT logChanged();
    setProgress(0);
    setMessage(i18n("Starting audio export"), Message::Information);
    m_exporting = true;
    Q_EMIT stateChanged();
    if (m_headless) {
        if (!exportAudio(scene, audio, range.frames, sequence, trackIndex, m_cancelled)) {
            setMessage(i18n("Audio export failed"), Message::Warning);
            resetJob();
            return false;
        }
        m_exporting = false;
        return launchRecognition();
    }
    m_audioExport.setFuture(QtConcurrent::run(exportAudio, scene, audio, range.frames, sequence, trackIndex, m_cancelled));
    return true;
}

void SpeechDialog::audioExportFinished(bool exported)
{
    m_exporting = false;
    if (!exported || m_cancelled->load()) {
        setMessage(m_cancelled->load() ? i18n("Speech recognition aborted.") : i18n("Audio export failed"), Message::Warning);
        resetJob();
        return;
    }
    launchRecognition();
}

bool SpeechDialog::launchRecognition()
{
    setMessage(i18n("Starting speech recognition"), Message::Information);
    Q_EMIT stateChanged();
    m_speechJob.start(m_python, recognitionArguments());
    return m_speechJob.state() != QProcess::NotRunning;
}

QStringList SpeechDialog::recognitionArguments() const
{
    const QString audio = m_jobFiles->filePath(QStringLiteral("speech.wav"));
    const QString ffmpeg = WunjoSettings::ffmpegpath();
    if (!whisper()) {
        return {m_stt->subtitleScript(),
                QStringLiteral("--model_directory=%1").arg(m_stt->modelFolder()),
                QStringLiteral("--model=%1").arg(m_options.model),
                QStringLiteral("--src=%1").arg(audio),
                QStringLiteral("--output=%1").arg(m_jobFiles->filePath(QStringLiteral("speech.srt"))),
                QStringLiteral("--ffmpeg_path=%1").arg(ffmpeg)};
    }

    QStringList args{m_stt->subtitleScript(), audio, m_options.model, QStringLiteral("ffmpeg_path=%1").arg(ffmpeg)};
    if (!WunjoSettings::whisperDevice().isEmpty()) {
        args << QStringLiteral("device=%1").arg(WunjoSettings::whisperDevice());
    }
    if (!m_options.seamlessOutput.isEmpty()) {
        args << QStringLiteral("seamless_source=%1").arg(m_options.seamlessInput) << QStringLiteral("seamless_target=%1").arg(m_options.seamlessOutput);
    } else if (m_options.translate) {
        args << QStringLiteral("task=translate");
    }
    if (!m_options.language.isEmpty()) {
        args << QStringLiteral("language=%1").arg(m_options.language);
    }
    if (WunjoSettings::whisperDisableFP16()) {
        args << QStringLiteral("fp16=False");
    }
    if (m_options.maxLineWidth > 0) {
        args << QStringLiteral("max_line_width=%1").arg(m_options.maxLineWidth) << QStringLiteral("max_line_count=1");
    }
    return args;
}

void SpeechDialog::abort()
{
    if (!m_cancelled) {
        return;
    }
    m_cancelled->store(true);
    if (m_speechJob.state() != QProcess::NotRunning) {
        m_speechJob.kill();
    }
}

void SpeechDialog::readOutput(bool flush)
{
    m_outputBuffer += m_speechJob.readAllStandardOutput();
    const qsizetype logLength = m_log.size();
    qsizetype begin = 0;
    for (qsizetype i = 0; i < m_outputBuffer.size(); ++i) {
        if (m_outputBuffer[i] == '\n' || m_outputBuffer[i] == '\r') {
            if (i > begin) {
                processOutputLine(m_outputBuffer.mid(begin, i - begin));
            }
            begin = i + 1;
        }
    }
    m_outputBuffer.remove(0, begin);
    if (flush && !m_outputBuffer.isEmpty()) {
        processOutputLine(m_outputBuffer);
        m_outputBuffer.clear();
    }
    if (m_log.size() != logLength) {
        Q_EMIT logChanged();
    }
}

void SpeechDialog::processOutputLine(const QByteArray &line)
{
    const QString output = QString::fromUtf8(line).trimmed();
    if (output.isEmpty()) {
        return;
    }
    if (whisper()) {
        static const QRegularExpression percentage(QStringLiteral("(\\d+)%\\|"));
        const auto match = percentage.match(output);
        if (match.hasMatch()) {
            setProgress(match.capturedView(1).toInt());
            if (!m_options.seamlessOutput.isEmpty() && m_progress == 0) {
                if (output.contains(QLatin1String("translating"))) {
                    setMessage(i18n("Translating text to %1", m_options.seamlessOutputLabel), Message::Information);
                } else if (output.contains(QLatin1String("initialize"))) {
                    setMessage(i18n("Initializing translation model"), Message::Information);
                }
            }
            return;
        }
    } else if (output.startsWith(QLatin1String("progress:"))) {
        bool ok;
        const int chunks = QStringView(output).mid(9).toInt(&ok);
        if (ok) {
            // Vosk reports each 4,000-byte chunk of 16 kHz, 16-bit mono PCM.
            const double seconds = chunks / 8.;
            const double duration = (m_jobRange.frames.y() - m_jobRange.frames.x()) / pCore->getCurrentFps();
            setProgress(qRound(100 * seconds / duration));
            return;
        }
    }
    m_log.append(output + QLatin1Char('\n'));
}

void SpeechDialog::finishRecognition(int exitCode, QProcess::ExitStatus status)
{
    if (!busy()) {
        return;
    }
    readOutput(true);
    const auto subtitles = m_project && m_project == pCore->currentDoc() ? m_timeline->getSubtitleModel() : nullptr;
    const QString path = m_jobFiles->filePath(QStringLiteral("speech.srt"));
    if (m_cancelled->load()) {
        setMessage(i18n("Speech recognition aborted."), Message::Warning);
    } else if (!subtitles || status != QProcess::NormalExit || exitCode != 0 || !QFileInfo::exists(path)) {
        setMessage(i18n("Speech recognition failed."), Message::Warning);
    } else if (subtitles->isLocked()) {
        setMessage(i18n("Unlock the subtitle track before importing subtitles."), Message::Warning);
    } else {
        const int previousCount = subtitles->rowCount();
        subtitles->importSubtitle(path, m_jobRange.frames.x(), true);
        setProgress(100);
        if (subtitles->rowCount() > previousCount) {
            setMessage(i18n("Subtitles imported"), Message::Success);
        } else {
            setMessage(i18n("No subtitles were imported."), Message::Warning);
        }
    }
    resetJob();
    if (m_headless) {
        deleteLater();
    }
}

void SpeechDialog::resetJob()
{
    m_exporting = false;
    m_jobFiles.reset();
    m_cancelled.reset();
    Q_EMIT stateChanged();
}

void SpeechDialog::setProgress(int percent)
{
    percent = qBound(0, percent, 100);
    if (percent != m_progress) {
        m_progress = percent;
        Q_EMIT progressChanged();
    }
}

void SpeechDialog::setMessage(const QString &message, Message type)
{
    if (m_message != message || m_messageType != type) {
        m_message = message;
        m_messageType = type;
        Q_EMIT messageChanged();
    }
}

namespace {
QVariantList seamlessLanguageChoices()
{
    QMap<QString, QString> langs;
    langs.insert(i18n("Afrikaans"), QStringLiteral("afr"));
    langs.insert(i18n("Amharic"), QStringLiteral("amh"));
    langs.insert(i18n("Armenian"), QStringLiteral("hye"));
    langs.insert(i18n("Assamese"), QStringLiteral("asm"));
    langs.insert(i18n("Basque"), QStringLiteral("eus"));
    langs.insert(i18n("Belarusian"), QStringLiteral("bel"));
    langs.insert(i18n("Bengali"), QStringLiteral("ben"));
    langs.insert(i18n("Bosnian"), QStringLiteral("bos"));
    langs.insert(i18n("Bulgarian"), QStringLiteral("bul"));
    langs.insert(i18n("Burmese"), QStringLiteral("mya"));
    langs.insert(i18n("Cantonese"), QStringLiteral("yue"));
    langs.insert(i18n("Catalan"), QStringLiteral("cat"));
    langs.insert(i18n("Cebuano"), QStringLiteral("ceb"));
    langs.insert(i18n("Central Kurdish"), QStringLiteral("ckb"));
    langs.insert(i18n("Croatian"), QStringLiteral("hrv"));
    langs.insert(i18n("Czech"), QStringLiteral("ces"));
    langs.insert(i18n("Danish"), QStringLiteral("dan"));
    langs.insert(i18n("Dutch"), QStringLiteral("nld"));
    langs.insert(i18n("Egyptian Arabic"), QStringLiteral("arz"));
    langs.insert(i18n("English"), QStringLiteral("eng"));
    langs.insert(i18n("Estonian"), QStringLiteral("est"));
    langs.insert(i18n("Finnish"), QStringLiteral("fin"));
    langs.insert(i18n("French"), QStringLiteral("fra"));
    langs.insert(i18n("Galician"), QStringLiteral("glg"));
    langs.insert(i18n("Ganda"), QStringLiteral("lug"));
    langs.insert(i18n("Georgian"), QStringLiteral("kat"));
    langs.insert(i18n("German"), QStringLiteral("deu"));
    langs.insert(i18n("Greek"), QStringLiteral("ell"));
    langs.insert(i18n("Gujarati"), QStringLiteral("guj"));
    langs.insert(i18n("Halh Mongolian"), QStringLiteral("khk"));
    langs.insert(i18n("Hebrew"), QStringLiteral("heb"));
    langs.insert(i18n("Hindi"), QStringLiteral("hin"));
    langs.insert(i18n("Hungarian"), QStringLiteral("hun"));
    langs.insert(i18n("Icelandic"), QStringLiteral("isl"));
    langs.insert(i18n("Igbo"), QStringLiteral("ibo"));
    langs.insert(i18n("Indonesian"), QStringLiteral("ind"));
    langs.insert(i18n("Irish"), QStringLiteral("gle"));
    langs.insert(i18n("Italian"), QStringLiteral("ita"));
    langs.insert(i18n("Japanese"), QStringLiteral("jpn"));
    langs.insert(i18n("Javanese"), QStringLiteral("jav"));
    langs.insert(i18n("Kannada"), QStringLiteral("kan"));
    langs.insert(i18n("Kazakh"), QStringLiteral("kaz"));
    langs.insert(i18n("Khmer"), QStringLiteral("khm"));
    langs.insert(i18n("Korean"), QStringLiteral("kor"));
    langs.insert(i18n("Kyrgyz"), QStringLiteral("kir"));
    langs.insert(i18n("Lao"), QStringLiteral("lao"));
    langs.insert(i18n("Lithuanian"), QStringLiteral("lit"));
    langs.insert(i18n("Luo"), QStringLiteral("luo"));
    langs.insert(i18n("Macedonian"), QStringLiteral("mkd"));
    langs.insert(i18n("Maithili"), QStringLiteral("mai"));
    langs.insert(i18n("Malayalam"), QStringLiteral("mal"));
    langs.insert(i18n("Maltese"), QStringLiteral("mlt"));
    langs.insert(i18n("Mandarin Chinese"), QStringLiteral("cmn"));
    langs.insert(i18n("Mandarin Chinese (Traditional)"), QStringLiteral("cmn_Hant"));
    langs.insert(i18n("Marathi"), QStringLiteral("mar"));
    langs.insert(i18n("Meitei"), QStringLiteral("mni"));
    langs.insert(i18n("Modern Standard Arabic"), QStringLiteral("arb"));
    langs.insert(i18n("Moroccan Arabic"), QStringLiteral("ary"));
    langs.insert(i18n("Nepali"), QStringLiteral("npi"));
    langs.insert(i18n("Nigerian Fulfulde"), QStringLiteral("fuv"));
    langs.insert(i18n("North Azerbaijani"), QStringLiteral("azj"));
    langs.insert(i18n("Northern Uzbek"), QStringLiteral("uzn"));
    langs.insert(i18n("Norwegian Bokmål"), QStringLiteral("nob"));
    langs.insert(i18n("Norwegian Nynorsk"), QStringLiteral("nno"));
    langs.insert(i18n("Nyanja"), QStringLiteral("nya"));
    langs.insert(i18n("Odia"), QStringLiteral("ory"));
    langs.insert(i18n("Polish"), QStringLiteral("pol"));
    langs.insert(i18n("Portuguese"), QStringLiteral("por"));
    langs.insert(i18n("Punjabi"), QStringLiteral("pan"));
    langs.insert(i18n("Romanian"), QStringLiteral("ron"));
    langs.insert(i18n("Russian"), QStringLiteral("rus"));
    langs.insert(i18n("Serbian"), QStringLiteral("srp"));
    langs.insert(i18n("Shona"), QStringLiteral("sna"));
    langs.insert(i18n("Sindhi"), QStringLiteral("snd"));
    langs.insert(i18n("Slovak"), QStringLiteral("slk"));
    langs.insert(i18n("Slovenian"), QStringLiteral("slv"));
    langs.insert(i18n("Somali"), QStringLiteral("som")); // codespell:ignore som
    langs.insert(i18n("Southern Pashto"), QStringLiteral("pbt"));
    langs.insert(i18n("Spanish"), QStringLiteral("spa"));
    langs.insert(i18n("Standard Latvian"), QStringLiteral("lvs"));
    langs.insert(i18n("Standard Malay"), QStringLiteral("zsm"));
    langs.insert(i18n("Swahili"), QStringLiteral("swh"));
    langs.insert(i18n("Swedish"), QStringLiteral("swe"));
    langs.insert(i18n("Tagalog"), QStringLiteral("tgl"));
    langs.insert(i18n("Tajik"), QStringLiteral("tgk"));
    langs.insert(i18n("Tamil"), QStringLiteral("tam"));
    langs.insert(i18n("Telugu"), QStringLiteral("tel"));
    langs.insert(i18n("Thai"), QStringLiteral("tha")); // codespell:ignore tha
    langs.insert(i18n("Turkish"), QStringLiteral("tur"));
    langs.insert(i18n("Ukrainian"), QStringLiteral("ukr"));
    langs.insert(i18n("Urdu"), QStringLiteral("urd"));
    langs.insert(i18n("Vietnamese"), QStringLiteral("vie")); // codespell:ignore vie
    langs.insert(i18n("Welsh"), QStringLiteral("cym"));
    langs.insert(i18n("West Central Oromo"), QStringLiteral("gaz"));
    langs.insert(i18n("Western Persian"), QStringLiteral("pes"));
    langs.insert(i18n("Yoruba"), QStringLiteral("yor"));
    langs.insert(i18n("Zulu"), QStringLiteral("zul"));
    return languageChoices(langs);
}
} // namespace
