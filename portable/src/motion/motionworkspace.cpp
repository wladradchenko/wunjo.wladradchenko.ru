// SPDX-License-Identifier: GPL-3.0-only
#include "motionworkspace.h"
#include "motionfiles.h"
#include "motionassets.h"
#include "bin/bin.h"
#include "bin/clipcreator.hpp"
#include "bin/projectfolder.h"
#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "layouts/editorcommands.h"
#include "pythoninterfaces/abstractpythoninterface.h"
#include "wunjosettings.h"
#include "theme.h"
#include "timeline2/model/timelinefunctions.hpp"
#include "timeline2/model/timelineitemmodel.hpp"
#include <limits>
#include <algorithm>
#include <KMessageWidget>

#include <KLocalizedString>
#include <QAction>
#include <QDir>
#include <QQmlComponent>
#include <QQuickItem>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QElapsedTimer>
#include <QTimer>
#include <QQmlEngine>
#include <QQuickImageProvider>
#include <QtEndian>
#include <QStandardPaths>
#include <QQuickTextDocument>
#include <QSyntaxHighlighter>
#include <QRegularExpression>
#include <QGuiApplication>
#include <QPalette>

using namespace Qt::StringLiterals;

namespace {
class SourceColors final : public QSyntaxHighlighter
{
public:
    using QSyntaxHighlighter::QSyntaxHighlighter;

    void highlightBlock(const QString &line) override
    {
        if (line.size() > 8192) {
            return;
        }
        static const QRegularExpression tokens(QStringLiteral(
            R"regex((//.*)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(\b(?:import|from|export|default|function|return|const|let|var|if|else|true|false|null)\b)|(\b\d+(?:\.\d+)?\b)|(</?[A-Za-z][\w.]*))regex"));
        const bool dark = QGuiApplication::palette().base().color().lightness() < 128;
        static const QColor lightColors[] = {QColor("#637381"), QColor("#087556"), QColor("#8241ad"), QColor("#a84f08"), QColor("#185dac")};
        static const QColor darkColors[] = {QColor("#93a6b5"), QColor("#8cdeab"), QColor("#ceabff"), QColor("#f4b37e"), QColor("#83c4ff")};
        const QColor *colors = dark ? darkColors : lightColors;
        auto matches = tokens.globalMatch(line);
        while (matches.hasNext()) {
            const auto token = matches.next();
            setFormat(token.capturedStart(), token.capturedLength(), colors[token.lastCapturedIndex() - 1]);
        }
    }
};

QString previewTemplate()
{
    // Flatpak's private /tmp is invisible to an agent running on the host.
    const auto cache = QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
    QDir().mkpath(cache);
    return cache + u"/motion-XXXXXX"_s;
}

QVariantMap failure(const QString &message)
{
    return {{u"error"_s, message}};
}

// Changing inputs, project profile or source invalidates a previous render.
// The output directory also identifies the exact version restored by Undo.
QString renderRevision(const QJsonObject &scene, QJsonObject inputs)
{
    for (auto it = inputs.begin(); it != inputs.end(); ++it) {
        auto input = it.value().toObject();
        const QFileInfo file(input.value(u"path"_s).toString());
        input.insert(u"mtime"_s, file.lastModified().toMSecsSinceEpoch());
        input.insert(u"bytes"_s, file.size());
        it.value() = input;
    }
    const auto size = pCore->getCurrentFrameSize();
    const QJsonArray data{scene, inputs, size.width(), size.height(), pCore->getCurrentFps()};
    return MotionFiles::revision(QString::fromUtf8(QJsonDocument(data).toJson(QJsonDocument::Compact)));
}

void addTiming(QVariantMap &info, const QJsonObject &scene, double fps)
{
    const auto source = scene.value(u"files"_s).toObject().value(u"motion.json"_s).toString(u"{}"_s);
    const auto config = QJsonDocument::fromJson(source.toUtf8());
    const auto settings = config.object();
    const double seconds = settings.contains(u"seconds"_s) ? settings.value(u"seconds"_s).toDouble() : 4;
    if (config.isObject() && seconds > 0 && seconds <= 3600) {
        const int frames = qMax(1, qRound(seconds * fps));
        info.insert(u"seconds"_s, seconds);
        info.insert(u"frame_count"_s, frames);
        info.insert(u"preview_frame"_s, qMin(frames - 1, qRound(qBound(0., settings.value(u"preview"_s).toDouble(), seconds) * fps)));
    }
}

void startRenderer(QProcess *worker, const QString &runtime, const QJsonObject &files, const QJsonObject &inputs, const QStringList &options)
{
    QStringList args;
    const auto uv = AbstractPythonInterface::uvExec();

    if (!uv.isEmpty()) {
        args << u"run"_s << u"--no-config"_s << u"--no-project"_s << u"--no-env-file"_s << u"--script"_s;
        auto env = QProcessEnvironment::systemEnvironment();
        env.insert(u"UV_CACHE_DIR"_s, AbstractPythonInterface::uvCacheDir());
        env.insert(u"UV_PYTHON_INSTALL_DIR"_s, AbstractPythonInterface::uvPythonDir());
        worker->setProcessEnvironment(env);
    }
    const auto size = pCore->getCurrentFrameSize();
    args << runtime + u"/render.py"_s << u"-"_s << u"--width"_s << QString::number(size.width())
         << u"--height"_s << QString::number(size.height()) << u"--fps"_s << QString::number(pCore->getCurrentFps(), 'g', 15);
    if (!WunjoSettings::ffmpegpath().isEmpty()) {
        args << u"--ffmpeg"_s << WunjoSettings::ffmpegpath();
    }
    if (!inputs.isEmpty()) {
        args << u"--bin-assets"_s;
    }
    worker->setWorkingDirectory(runtime);
    worker->start(uv.isEmpty() ? u"python3"_s : uv, args + options);
    if (!inputs.isEmpty()) {
        worker->write(QJsonDocument(inputs).toJson(QJsonDocument::Compact) + '\n');
    }
    worker->write(QJsonDocument(files).toJson(QJsonDocument::Compact) + '\n');
}

// Image loads synchronously with cache disabled. Only the displayed frame is retained.
class PlaybackImage final : public QQuickImageProvider
{
public:
    PlaybackImage()
        : QQuickImageProvider(Image)
    {
    }
    QImage requestImage(const QString &, QSize *size, const QSize &) override
    {
        if (size) {
            *size = frame.size();
        }
        return frame;
    }
    QImage frame;
};

}

using namespace MotionFiles;

// A separate, demand-driven stream keeps preview work out of the render/MCP job slot.
class MotionPlayback final : public QProcess
{
public:
    MotionPlayback(MotionWorkspace *owner, int start, double fps, bool singleFrame)
        : QProcess(owner)
        , m_owner(owner)
        , m_frame(start)
        , m_interval(1000.0 / fps)
        , m_chunk(singleFrame ? 0 : qBound(1, qRound(fps * 0.4), 16))
    {
        auto *engine = Core::sharedQmlEngine();
        engine->addImageProvider(m_provider, m_image);
        connect(this, &QObject::destroyed, engine, [engine, name = m_provider] { engine->removeImageProvider(name); });
        m_tick.setSingleShot(true);
        m_tick.setTimerType(Qt::PreciseTimer);
        connect(&m_tick, &QTimer::timeout, this, &MotionPlayback::present);
        connect(this, &QProcess::readyReadStandardOutput, this, &MotionPlayback::present);
        connect(this, &QProcess::errorOccurred, this, [this](ProcessError error) {
            if (error == FailedToStart) {
                finish(errorString());
            }
        });
        connect(this, &QProcess::finished, this, [this](int code, ExitStatus status) {
            if (code || status != NormalExit) {
                const auto error = QString::fromUtf8(readAllStandardError()).trimmed();
                finish(error.isEmpty() ? i18n("Motion render failed.") : error.right(900));
            } else {
                present();
            }
        });
    }

    void prime()
    {
        if (!m_chunk) {
            // A step or timecode edit needs only one frame, without prefetch.
            write(QByteArray(1, char(1)));
            closeWriteChannel();
            return;
        }
        // One request byte per fragment. Only the current and next fragments can be in flight.
        write(QByteArray(2, char(m_chunk)));
    }

    void cancel()
    {
        m_tick.stop();
        disconnect(this, nullptr, this, nullptr);
        if (state() == NotRunning) {
            deleteLater();
        } else {
            connect(this, &QProcess::finished, this, &QObject::deleteLater);
            closeWriteChannel();
            closeReadChannel(StandardOutput);
        }
    }

private:
    void finish(const QString &error)
    {
        m_owner->stopPlayback();
        Q_EMIT m_owner->playbackEnded(error);
    }

    void present()
    {
        if (m_tick.isActive()) {
            return;
        }
        // Packets carry the absolute frame number and PNG byte length in network order.
        const auto header = peek(8);
        if (header.size() < 8) {
            if (state() == NotRunning) {
                finish(header.isEmpty() && m_displayed ? QString() : i18n("Motion render failed."));
            }
            return;
        }
        const auto size = qFromBigEndian<quint32>(header.constData() + 4);
        if (qFromBigEndian<quint32>(header.constData()) != quint32(m_frame) || !size || size > 4 * 1024 * 1024) {
            finish(i18n("Motion render failed."));
            return;
        }
        if (bytesAvailable() < size + 8) {
            if (state() == NotRunning) {
                finish(i18n("Motion render failed."));
            }
            return;
        }
        skip(8);
        const auto image = QImage::fromData(read(size), "PNG");
        if (image.isNull()) {
            finish(i18n("Motion render failed."));
            return;
        }
        if (!m_clock.isValid()) {
            m_clock.start();
        }
        // Compensate for timer jitter without racing to catch up after a slow render.
        const auto now = m_clock.elapsed();
        if (now - m_deadline > m_interval) {
            m_deadline = now;
        }
        m_deadline += m_interval;
        m_tick.start(qMax(1, qRound(m_deadline - now)));
        ++m_displayed;
        if (m_chunk && m_displayed % m_chunk == 0 && state() == Running) {
            write(QByteArray(1, char(m_chunk)));
        }
        m_image->frame = image;
        const auto url = QUrl(u"image://"_s + m_provider + u'/' + QString::number(m_frame));
        Q_EMIT m_owner->playbackFrame(m_frame++, url);
    }

    MotionWorkspace *const m_owner;
    const QString m_provider = u"motion-"_s + QUuid::createUuid().toString(QUuid::Id128);
    PlaybackImage *const m_image = new PlaybackImage;
    int m_frame;
    const double m_interval;
    const int m_chunk;
    int m_displayed{0};
    QTimer m_tick;
    QElapsedTimer m_clock;
    double m_deadline{0};
};

QString MotionWorkspace::startPlayback(const QString &sceneId, int frame, bool singleFrame)
{
    const auto files = m_scenes.value(sceneId).toObject().value(u"files"_s).toObject();
    if (frame < 0 || !validScene(files) || m_runtime.isEmpty() || pCore->getCurrentFps() <= 0) {
        return i18n("Motion renderer is unavailable.");
    }
    if (m_playback) {
        stopPlayback();
        Q_EMIT playbackInterrupted();
    }
    m_playback = new MotionPlayback(this, frame, pCore->getCurrentFps(), singleFrame);
    startRenderer(m_playback, m_runtime, files, MotionAssets::resolve(m_scenes.value(sceneId).toObject()), {u"--playback-from"_s, QString::number(frame)});
    m_playback->prime();
    return {};
}

void MotionWorkspace::stopPlayback()
{
    if (m_playback) {
        m_playback->cancel();
        m_playback = nullptr;
    }
}

MotionWorkspace *MotionWorkspace::current()
{
    auto *doc = pCore->currentDoc();
    if (!doc) {
        return nullptr;
    }
    auto *workspace = doc->findChild<MotionWorkspace *>(Qt::FindDirectChildrenOnly);
    return workspace ? workspace : new MotionWorkspace(doc);
}

MotionWorkspace::MotionWorkspace(WunjoDoc *doc)
    : QObject(doc)
    , m_runtime(QStandardPaths::locate(QStandardPaths::AppDataLocation, u"motion"_s, QStandardPaths::LocateDirectory))
    , m_preview(previewTemplate())
{
    m_base = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation) + u"/motion-workspaces/"_s + doc->uuid().toString(QUuid::WithoutBraces);
    m_updateTimer.setSingleShot(true);
    connect(&m_updateTimer, &QTimer::timeout, this, &MotionWorkspace::updateTimelineClips);
    m_scenes = decodeScenes(doc->getDocumentProperty(u"motionSources"_s));
    m_renders = QJsonDocument::fromJson(doc->getDocumentProperty(u"motionRenders"_s).toUtf8()).object();
    connect(this, &MotionWorkspace::sourceModified, doc, [doc](const QString &, bool modified) {
        if (modified) {
            doc->setModified();
        }
    });
    const auto model = pCore->projectItemModel();
    // Coalesce bulk imports and only read the bin after its model lock is released.
    auto *refresh = new QTimer(this);
    refresh->setSingleShot(true);
    connect(refresh, &QTimer::timeout, this, &MotionWorkspace::pendingScenesChanged);
    const auto schedule = [refresh] { refresh->start(0); };
    connect(model.get(), &QAbstractItemModel::rowsInserted, this, schedule);
    connect(model.get(), &QAbstractItemModel::rowsRemoved, this, schedule);
    connect(model.get(), &QAbstractItemModel::modelReset, this, schedule);
}

QString MotionWorkspace::pickElement(const QString &jobId, double x, double y) const
{
    return !jobId.isEmpty() && jobId == m_previewId ? m_selection.pick(x, y) : QString();
}

bool MotionWorkspace::exportScene(const QString &sceneId, const QUrl &directory) const
{
    const auto scene = m_scenes.value(sceneId).toObject();
    return directory.isLocalFile() && MotionFiles::exportScene(directory.toLocalFile(), sceneId, scene.value(u"files"_s).toObject(), scene.value(u"assets"_s).toObject());
}

QString MotionWorkspace::sceneIdFromMedia(const QString &path)
{
    auto *workspace = path.endsWith(u".motion.mov") ? current() : nullptr;
    return workspace ? idFromMedia(path, workspace->m_scenes) : QString();
}

void MotionWorkspace::mount(QQuickItem *host, const QVariantMap &surfaces, QQuickItem *chat)
{
    m_host = host;
    m_chat = chat;
    m_surfaces = surfaces;
    const auto mountVisible = [this] {
        if (!m_editor) {
            ensureEditor();
            if (m_editor) {
                Q_EMIT openScene({});
            }
        }
    };
    for (const auto &surface : surfaces) {
        auto *item = surface.value<QQuickItem *>();
        connect(item, &QQuickItem::visibleChanged, this, mountVisible, Qt::QueuedConnection);
        connect(item, &QQuickItem::windowChanged, this, mountVisible, Qt::QueuedConnection);
    }
    QTimer::singleShot(0, this, mountVisible);
    // Give an interactive preview priority over missing bin thumbnails.
    m_thumbnailTimer = new QTimer(this);
    m_thumbnailTimer->setSingleShot(true);
    connect(this, &MotionWorkspace::pendingScenesChanged, this, [this] { m_thumbnailTimer->start(400); });
    connect(m_thumbnailTimer, &QTimer::timeout, this, &MotionWorkspace::prepareThumbnail);
    m_thumbnailTimer->start(400);
}

void MotionWorkspace::ensureEditor()
{
    if (m_editor || !m_host || parent() != pCore->currentDoc()) {
        return;
    }
    for (const auto &surface : std::as_const(m_surfaces)) {
        auto *item = surface.value<QQuickItem *>();
        if (!item->isVisible() || !item->window()) {
            continue;
        }
        QQmlComponent component(Core::sharedQmlEngine());
        component.loadFromModule(u"online.wunjo.make"_s, u"MotionEditor"_s);
        auto *object = component.createWithInitialProperties({{u"backend"_s, QVariant::fromValue(this)}, {u"surfaces"_s, m_surfaces}, {u"chat"_s, QVariant::fromValue(m_chat.data())}});
        m_editor = qobject_cast<QQuickItem *>(object);
        if (!m_editor) {
            delete object;
            qWarning().noquote() << component.errorString();
            return;
        }
        m_editor->setParent(this);
        m_editor->setParentItem(m_host);
        return;
    }
}

bool MotionWorkspace::previewFromBin(const QString &sceneId)
{
    auto *preview = m_surfaces.value(u"motion_preview"_s).value<QQuickItem *>();
    if (!preview || !preview->window() || !preview->isVisible() || !m_scenes.contains(sceneId)) {
        return false;
    }
    ensureEditor();
    Q_EMIT openScene(sceneId);
    return true;
}

void MotionWorkspace::show(const QString &sceneId)
{
    auto *preview = m_surfaces.value(u"motion_preview"_s).value<QQuickItem *>();
    if (!preview) {
        return;
    }
    if (!preview->isVisible() || !preview->window()) {
        Q_EMIT pCore->loadLayoutById(u"motion"_s);
        if (!preview->isVisible() || !preview->window()) {
            if (auto *raise = pCore->commands().action(u"raise_motion_preview"_s)) {
                raise->trigger();
            }
        }
    }
    ensureEditor();
    preview->forceActiveFocus();
    Q_EMIT openScene(sceneId);
}

bool MotionWorkspace::hasDraft() const
{
    return m_editor && m_editor->property("dirty").toBool();
}

bool MotionWorkspace::saveDraft()
{
    if (!hasDraft()) {
        return true;
    }
    QVariant saved;
    QMetaObject::invokeMethod(m_editor, "saveAll", Q_RETURN_ARG(QVariant, saved));
    if (!saved.toBool()) {
        show(m_editingScene);
        return false;
    }
    return true;
}

// One visible TextArea shares the view across documents. Each open file keeps
// its native undo stack, including the point at which it was last saved.
bool MotionWorkspace::editSource(const QString &sceneId, const QString &path, bool discard)
{
    auto *view = m_editor ? m_editor->property("codeDocument").value<QQuickTextDocument *>() : nullptr;
    if (!view) {
        return false;
    }
    const auto files = m_scenes.value(sceneId).toObject().value(u"files"_s).toObject();
    if (!path.isEmpty() && (!files.contains(path) || sceneId != m_editingScene)) {
        return false;
    }
    if (path.isEmpty() && sceneId != m_editingScene) {
        for (const auto &tab : std::as_const(m_tabs)) {
            tab.document->deleteLater();
        }
        m_tabs.clear();
        m_editingScene = sceneId;
    }
    const auto content = files.value(path).toString();
    const auto version = revision(content);
    auto &tab = m_tabs[path];
    if (!tab.document) {
        auto *document = new QTextDocument(m_editor);
        document->setDefaultFont(view->textDocument()->defaultFont());
        document->setDefaultTextOption(view->textDocument()->defaultTextOption());
        document->setDocumentMargin(0);
        document->setPlainText(content);
        document->setModified(false);
        tab = {document, version};
        if (!path.isEmpty()) {
            auto *colors = new SourceColors(document);
            connect(WunjoTheme::instance(), &WunjoTheme::themeChanged, colors, &QSyntaxHighlighter::rehighlight);
            connect(document, &QTextDocument::modificationChanged, this, [this, path](bool modified) { Q_EMIT sourceModified(path, modified); });
            // TextEdit does not reliably notify canUndo/canRedo bindings after a document swap.
            const auto updateHistory = [this, view = QPointer<QQuickTextDocument>(view), document] {
                if (view && view->textDocument() == document) {
                    Q_EMIT sourceHistoryChanged(document->isUndoAvailable(), document->isRedoAvailable());
                }
            };
            connect(document, &QTextDocument::undoAvailable, this, updateHistory);
            connect(document, &QTextDocument::redoAvailable, this, updateHistory);
        }
    } else if (discard || (!tab.document->isModified() && tab.revision != version)) {
        tab.document->setPlainText(content);
        tab.document->setModified(false);
        tab.revision = version;
    }
    if (view->textDocument() != tab.document) {
        view->setTextDocument(tab.document);
    }
    Q_EMIT sourceHistoryChanged(tab.document->isUndoAvailable(), tab.document->isRedoAvailable());
    return true;
}

void MotionWorkspace::closeSource(const QString &path)
{
    if (path.isEmpty() || !m_editor) {
        return;
    }
    auto *view = m_editor->property("codeDocument").value<QQuickTextDocument *>();
    if (view && view->textDocument() != m_tabs.value(path).document) {
        if (auto *document = m_tabs.take(path).document) {
            document->deleteLater();
        }
    }
}

QString MotionWorkspace::saveSources(const QString &sceneId, const QStringList &paths)
{
    auto scene = m_scenes.value(sceneId).toObject();
    auto files = scene.value(u"files"_s).toObject();
    // Validate the whole set first. A concurrent MCP write must not leave half
    // of a multi-file edit in the project.
    for (const auto &path : paths) {
        const auto tab = m_tabs.value(path);
        if (sceneId != m_editingScene || !tab.document || !files.contains(path) || revision(files.value(path).toString()) != tab.revision) {
            return i18n("Another editor changed %1. Your draft is still open.", path);
        }
        files.insert(path, tab.document->toPlainText());
    }
    if (!validScene(files)) {
        return i18n("Check Scene.jsx and file names. Use up to 100 files, 128 KiB per code file, 4 MiB per JSON file and 6 MiB total.");
    }
    scene.insert(u"files"_s, files);
    m_scenes.insert(sceneId, scene);
    for (const auto &path : paths) {
        auto &tab = m_tabs[path];
        tab.revision = revision(files.value(path).toString());
        tab.document->setModified(false);
    }
    saveScenes(sceneId);
    return {};
}

QHash<QString, QStringList> MotionWorkspace::binClips() const
{
    QHash<QString, QStringList> clips;
    const auto model = pCore->projectItemModel();
    for (const auto &binId : model->getAllClipIds()) {
        const auto clip = model->getClipByBinID(binId);
        const auto id = clip ? idFromMedia(clip->url(), m_scenes) : QString();
        if (!id.isEmpty()) {
            clips[id].append(binId);
        }
    }
    return clips;
}

QVariantList MotionWorkspace::pendingScenes() const
{
    QVariantList rows;
    if (m_scenes.isEmpty() || parent() != pCore->currentDoc()) {
        return rows;
    }
    // Until import there is no MLT producer, so expose the project source
    // directly. Removing the rendered clip makes the source available again.
    const auto clips = binClips();
    for (auto it = m_scenes.constBegin(); it != m_scenes.constEnd(); ++it) {
        if (validId(it.key()) && !clips.contains(it.key())) {
            const auto scene = it.value().toObject();
            QVariantMap info{{u"scene_id"_s, it.key()}, {u"name"_s, scene.value(u"name"_s).toString()},
                             {u"thumbnail"_s, m_thumbnails.value(it.key()).url}};
            info.insert(u"fps"_s, pCore->getCurrentFps());
            addTiming(info, scene, pCore->getCurrentFps());
            if (info.contains(u"frame_count"_s)) {
                info.insert(u"duration"_s, pCore->timecode().getDisplayTimecodeFromFrames(info.value(u"frame_count"_s).toInt(), WunjoSettings::frametimecode()));
            }
            rows.append(info);
        }
    }
    return rows;
}

void MotionWorkspace::setThumbnail(const QString &sceneId, const QString &path, int frame)
{
    auto url = QUrl::fromLocalFile(path);
    url.setQuery(QUuid::createUuid().toString(QUuid::WithoutBraces));
    m_thumbnails.insert(sceneId, Thumbnail{url, frame});
    Q_EMIT pendingScenesChanged();
}

void MotionWorkspace::prepareThumbnail()
{
    if (m_thumbnailWorker || !m_host || m_runtime.isEmpty() || !m_preview.isValid() || parent() != pCore->currentDoc()) {
        return;
    }
    if (m_job.value(u"state"_s).toString() == u"running") {
        m_thumbnailTimer->start(500);
        return;
    }
    // Older projects and scenes created outside Motion may have no preview yet.
    // Process one proxy frame at a time, independently of playback and import jobs.
    bool loaded = false;
    for (const auto &source : pendingScenes()) {
        const auto info = source.toMap();
        const auto id = info.value(u"scene_id"_s).toString();
        if (m_thumbnails.contains(id)) {
            continue;
        }
        const auto scene = m_scenes.value(id).toObject();
        const auto files = scene.value(u"files"_s).toObject();
        if (!validScene(files)) {
            continue;
        }
        const auto inputs = MotionAssets::resolve(scene);
        const auto version = renderRevision(scene, inputs);
        const QString directory = QStandardPaths::writableLocation(QStandardPaths::CacheLocation) + u"/motion-thumbnails"_s;
        if (!QDir().mkpath(directory)) {
            return;
        }
        const QString path = directory + u'/' + version + u".png"_s;
        const int frame = info.value(u"preview_frame"_s).toInt();
        if (QFileInfo::exists(path)) {
            m_thumbnails.insert(id, Thumbnail{QUrl::fromLocalFile(path), frame});
            loaded = true;
            continue;
        }
        auto *worker = new QProcess(this);
        m_thumbnailWorker = worker;
        m_thumbnails.insert(id, Thumbnail{{}, frame}); // Retry a failed frame only after the source changes.
        connect(worker, &QProcess::errorOccurred, this, [this, worker](QProcess::ProcessError error) {
            if (error == QProcess::FailedToStart) {
                worker->deleteLater();
                m_thumbnailTimer->start(400);
            }
        });
        connect(worker, &QProcess::finished, this, [this, worker, id, scene, path, frame](int code, QProcess::ExitStatus status) {
            worker->deleteLater();
            if (!code && status == QProcess::NormalExit && m_scenes.value(id).toObject() == scene && m_thumbnails.value(id).url.isEmpty()) {
                setThumbnail(id, path, frame);
            }
            m_thumbnailTimer->start(50);
        });
        startRenderer(worker, m_runtime, files, inputs, {u"--output"_s, path, u"--frame"_s, QString::number(frame), u"--proxy"_s});
        worker->closeWriteChannel();
        break;
    }
    if (loaded) {
        Q_EMIT pendingScenesChanged();
    }
}

QString MotionWorkspace::staleScene(const QString &binId) const
{
    const auto clip = pCore->projectItemModel()->getClipByBinID(binId);
    const auto path = clip ? clip->url() : QString();
    const auto id = idFromMedia(path, m_scenes);
    if (id.isEmpty() || (id == m_editingScene && hasDraft())) {
        return id;
    }
    const auto scene = m_scenes.value(id).toObject();
    const auto stored = m_renders.value(id).toObject();
    const QFileInfo output(path);
    if (!output.isFile() || stored.value(u"output"_s).toString() != output.dir().dirName()
        || stored.value(u"revision"_s).toString() != renderRevision(scene, MotionAssets::resolve(scene))) {
        return id;
    }
    return {};
}

QVariantMap MotionWorkspace::dropScene(const QString &sceneId, int track, int position)
{
    if (parent() != pCore->currentDoc() || !validId(sceneId) || !m_scenes.contains(sceneId) || position < 0 || track < 0) {
        return failure(i18n("Scene not found."));
    }
    const auto timeline = pCore->currentDoc()->getTimeline(pCore->currentTimelineId(), true);
    if (!timeline || !timeline->isTrack(track) || timeline->isAudioTrack(track) || timeline->trackIsLocked(track)) {
        return failure(i18n("Drop the composition on an unlocked video track."));
    }
    if (m_job.value(u"state"_s).toString() == u"running") {
        return failure(i18n("Wait for the current render to finish."));
    }
    if (sceneId == m_editingScene && !saveDraft()) {
        return failure(i18n("Resolve the unsaved changes in Motion before rendering."));
    }
    const auto scene = m_scenes.value(sceneId).toObject();
    if (!validScene(scene.value(u"files"_s).toObject()) || !validName(scene.value(u"name"_s).toString())) {
        return failure(i18n("Invalid composition."));
    }
    return render(sceneId, {{u"action"_s, u"render"_s}, {u"add_to_timeline"_s, true}, {u"position"_s, position}}, track);
}

void MotionWorkspace::saveScenes(const QString &sceneId)
{
    auto *doc = static_cast<WunjoDoc *>(parent());
    doc->setDocumentProperty(u"motionSources"_s, QString::fromUtf8(QJsonDocument(m_scenes).toJson(QJsonDocument::Compact)));
    doc->setModified();
    m_thumbnails.remove(sceneId);
    if (m_scenes.contains(sceneId)) {
        m_changed.insert(sceneId);
    } else {
        m_changed.remove(sceneId);
        m_updates.remove(sceneId);
    }
    Q_EMIT filesChanged(sceneId);
    Q_EMIT pendingScenesChanged();
}

void MotionWorkspace::setEditing(bool editing)
{
    m_editing = editing;
    if (!editing) {
        m_updates.clear();
        if (m_timelineUpdate.value(u"phase"_s) == u"waiting"_s) {
            setTimelineUpdate({});
        }
        return;
    }
    // Only edits made in this session can trigger a render. Opening a project
    // or undoing a clip replacement must not silently start another job.
    m_updates = m_changed;
    if (hasDraft()) {
        m_updates.insert(m_editingScene);
    }
    if (!m_updates.isEmpty()) {
        m_updateTimer.start(250);
    }
}

void MotionWorkspace::setTimelineUpdate(const QString &phase, const QString &name, int progress, const QString &error)
{
    QVariantMap update;
    if (!phase.isEmpty()) {
        update = {{u"phase"_s, phase}, {u"name"_s, name}, {u"progress"_s, progress}, {u"error"_s, error}};
    }
    if (m_timelineUpdate != update) {
        m_timelineUpdate = update;
        Q_EMIT timelineUpdateChanged();
        if (!error.isEmpty()) {
            Q_EMIT pCore->displayBinMessage(i18n("Could not update %1 on the timeline. %2", name, error), KMessageWidget::Warning);
        }
    }
}

void MotionWorkspace::updateTimelineClips()
{
    if (parent() != pCore->currentDoc()) {
        return;
    }
    const bool running = m_job.value(u"state"_s) == u"running"_s;
    if (!m_updating.isEmpty()) {
        const bool sameJob = m_updating == m_job.value(u"id"_s).toString();
        const auto name = m_job.value(u"name"_s).toString();
        if (sameJob && running) {
            setTimelineUpdate(m_job.contains(u"binIds"_s) ? u"applying"_s : u"rendering"_s, name, m_job.value(u"progress"_s).toInt());
            m_updateTimer.start(250);
            return;
        }
        m_updating.clear();
        if (sameJob && m_job.contains(u"error"_s)) {
            setTimelineUpdate(u"failed"_s, name, 0, m_job.value(u"error"_s).toString());
        } else {
            setTimelineUpdate({});
        }
    }
    if (!m_editing) {
        return;
    }
    if (!m_updates.isEmpty() && pCore->currentDoc()->isBusy()) {
        m_updateTimer.start(400);
        return;
    }
    if (m_updates.isEmpty()) {
        if (m_timelineUpdate.value(u"phase"_s) == u"waiting"_s) {
            setTimelineUpdate({});
        }
        return;
    }
    const auto clips = binClips();
    while (!m_updates.isEmpty()) {
        const auto id = *m_updates.cbegin();
        const auto ids = clips.value(id);
        const bool used = std::any_of(ids.cbegin(), ids.cend(), [](const QString &binId) {
            const auto clip = pCore->projectItemModel()->getClipByBinID(binId);
            return clip && clip->isIncludedInTimeline();
        });
        if (!used) {
            m_updates.remove(id);
            m_changed.remove(id);
            continue;
        }
        const auto name = m_scenes.value(id).toObject().value(u"name"_s).toString();
        if (running || (m_editor && m_editor->property("busy").toBool()) || (m_chat && m_chat->property("busy").toBool())) {
            setTimelineUpdate(u"waiting"_s, name);
            m_updateTimer.start(400);
            return;
        }
        m_updates.remove(id);
        if (id == m_editingScene && !saveDraft()) {
            setTimelineUpdate({});
            return;
        }
        if (staleScene(ids.first()).isEmpty()) {
            m_changed.remove(id);
            continue;
        }
        const auto job = render(id, {{u"action"_s, u"render"_s}}, -1, true);
        if (job.contains(u"error"_s)) {
            setTimelineUpdate(u"failed"_s, name, 0, job.value(u"error"_s).toString());
            continue;
        }
        m_updating = job.value(u"id"_s).toString();
        setTimelineUpdate(u"rendering"_s, name);
        m_updateTimer.start(250);
        return;
    }
    if (m_timelineUpdate.value(u"phase"_s) == u"waiting"_s) {
        setTimelineUpdate({});
    }
}

QVariantMap MotionWorkspace::request(const QVariantMap &args)
{
    const auto action = args.value(u"action"_s).toString();
    auto sceneId = args.value(u"scene_id"_s).toString();
    if (action == u"status") {
        return m_job;
    }
    if (action == u"skills") {
        return guidance(m_runtime, args.value(u"name"_s).toString());
    }
    if (action == u"list") {
        QVariantList items;
        const auto clips = binClips();
        const auto fps = pCore->getCurrentFps();
        for (auto it = m_scenes.constBegin(); it != m_scenes.constEnd(); ++it) {
            if (!validId(it.key())) {
                continue;
            }
            const auto scene = it.value().toObject();
            QVariantMap info{{u"scene_id"_s, it.key()}, {u"name"_s, scene.value(u"name"_s).toString()}, {u"bin_ids"_s, clips.value(it.key())}};
            addTiming(info, scene, fps);
            items.append(info);
        }
        const auto size = pCore->getCurrentFrameSize();
        return {{u"scenes"_s, items}, {u"fps"_s, pCore->getCurrentFps()}, {u"width"_s, size.width()}, {u"height"_s, size.height()}};
    }
    auto scene = m_scenes.value(sceneId).toObject();
    auto files = scene.value(u"files"_s).toObject();
    auto name = scene.value(u"name"_s).toString();
    if (action == u"create") {
        name = args.value(u"name"_s).toString();
        if (!validName(name)) {
            return failure(i18n("Use a scene name with letters, digits, spaces, underscores or dashes."));
        }
        if (m_runtime.isEmpty()) {
            return failure(i18n("Cannot create this scene. Check the installation."));
        }
        files = example(m_runtime);
    } else if (!validId(sceneId) || !validName(name)) {
        return failure(i18n("Scene not found."));
    }
    if (action == u"assets") {
        QVariantMap result{{u"assets"_s, MotionAssets::list(scene)}};
        if (args.value(u"include_bin"_s).toBool()) {
            result.insert(u"candidates"_s, MotionAssets::candidates());
        }
        return result;
    }
    if (action == u"attach_asset" || action == u"replace_asset" || action == u"detach_asset") {
        auto result = MotionAssets::change(scene, args);
        if (!result.contains(u"error"_s)) {
            if (action == u"attach_asset" && files.value(u"Scene.jsx"_s) == example(m_runtime).value(u"Scene.jsx"_s)) {
                result.insert(u"blank"_s, true);
            }
            m_scenes.insert(sceneId, scene);
            saveScenes(sceneId);
        }
        return result;
    }
    if (action == u"remove") {
        if (m_editor && m_editor->property("sceneId").toString() == sceneId && m_editor->property("dirty").toBool()) {
            return failure(i18n("Save or discard the open draft before deleting this composition."));
        }
        if (m_job.value(u"state"_s).toString() == u"running" || binClips().contains(sceneId)) {
            return failure(i18n("Wait for rendering and remove the linked clip from the project bin first."));
        }
        m_scenes.remove(sceneId);
        m_renders.remove(sceneId);
        static_cast<WunjoDoc *>(parent())->setDocumentProperty(u"motionRenders"_s, QString::fromUtf8(QJsonDocument(m_renders).toJson(QJsonDocument::Compact)));
        saveScenes(sceneId);
        return {{u"removed"_s, sceneId}};
    }
    if (action == u"duplicate" && !args.value(u"name"_s).toString().isEmpty()) {
        name = args.value(u"name"_s).toString();
        if (!validName(name)) {
            return failure(i18n("Use a scene name with letters, digits, spaces, underscores or dashes."));
        }
    }
    const auto file = args.value(u"file"_s).toString();
    if (action == u"read" || action == u"write") {
        if (!validPath(file)) {
            return failure(i18n("Choose a local .jsx, .js or .json file."));
        }
        const auto content = files.value(file).toString();
        const auto version = files.contains(file) ? revision(content) : QString();
        if (action == u"read") {
            if (!files.contains(file)) {
                return failure(i18n("File not found."));
            }
            return {{u"source"_s, content}, {u"revision"_s, version}};
        }
        if (args.value(u"revision"_s).toString() != version) {
            return failure(i18n("Another editor changed the file. Reload it or save a copy."));
        }
        files.insert(file, args.value(u"source"_s).toString());
    }
    if (!validScene(files)) {
        return failure(i18n("Check Scene.jsx and file names. Use up to 100 files, 128 KiB per code file, 4 MiB per JSON file and 6 MiB total."));
    }
    if (action == u"create" || action == u"write" || action == u"duplicate") {
        if (action != u"write") {
            sceneId = addScene(m_scenes, name, files);
            if (action == u"duplicate" && scene.contains(u"assets"_s)) {
                auto copy = m_scenes.value(sceneId).toObject();
                copy.insert(u"assets"_s, scene.value(u"assets"_s));
                m_scenes.insert(sceneId, copy);
            }
        } else {
            scene.insert(u"files"_s, files);
            m_scenes.insert(sceneId, scene);
        }
        saveScenes(sceneId);
        if (action == u"write") {
            return {{u"revision"_s, revision(files.value(file).toString())}};
        }
    }
    if (action == u"create" || action == u"files" || action == u"duplicate") {
        return {{u"scene_id"_s, sceneId}, {u"name"_s, name}, {u"files"_s, files.keys()}};
    }
    if (action == u"preview" || action == u"frames" || action == u"render") {
        const int frame = args.value(u"frame"_s).toInt();
        if (frame < 0 || m_job.value(u"state"_s).toString() == u"running") {
            return failure(i18n("Check the frame number and wait for any active render."));
        }
        return render(sceneId, args);
    }
    return failure(i18n("Unknown motion command."));
}

QVariantMap MotionWorkspace::render(const QString &sceneId, const QVariantMap &options, int dropTrack, bool updateOnly)
{
    const QString script = m_runtime + u"/render.py"_s;
    if (m_runtime.isEmpty() || !QFile::exists(script) || !m_preview.isValid()) {
        return failure(i18n("Motion renderer is unavailable."));
    }
    const auto id = QUuid::createUuid().toString(QUuid::WithoutBraces);
    const auto scene = m_scenes.value(sceneId).toObject();
    const auto name = scene.value(u"name"_s).toString();
    const auto action = options.value(u"action"_s).toString();
    const bool place = action == u"render" && options.value(u"add_to_timeline"_s).toBool();
    const auto sequence = place ? pCore->currentTimelineId() : QUuid();
    const int playhead = place ? qMax(0, pCore->getMonitorPosition()) : 0;
    const int position = QJsonValue::fromVariant(options.value(u"position"_s, -1)).toInt(-2);
    if (place && (sequence.isNull() || position < -1 || position > std::numeric_limits<int>::max() - qCeil(3600 * pCore->getCurrentFps()))) {
        return failure(i18n("Check the active timeline and insertion frame."));
    }
    const bool sheet = action == u"frames";
    const bool inspect = options.value(u"inspect"_s).toBool();
    const int frame = action == u"preview" ? options.value(u"frame"_s).toInt() : -1;
    const auto stem = sheet ? sceneId + u"-frames"_s : inspect ? sceneId + u"-inspect"_s : sceneId;
    const auto output = action == u"render" ? m_base + u"/renders/"_s + id + u'/' + name + u"--"_s + sceneId + u".motion.mov"_s
                                            : m_preview.filePath(stem + u".png"_s);
    if (!QDir().mkpath(QFileInfo(output).absolutePath())) {
        return failure(i18n("Cannot create the render folder."));
    }
    QStringList args{u"--output"_s, output};
    if (sheet) {
        const auto frames = options.value(u"frames"_s).toList();
        if (frames.size() > 9) {
            return failure(i18n("Choose up to nine frames."));
        }
        args << u"--frames"_s;
        for (const auto &index : frames) {
            bool ok = false;
            const int n = index.toString().toInt(&ok);
            if (!ok || n < 0) {
                return failure(i18n("Check the frame number and wait for any active render."));
            }
            args << QString::number(n);
        }
    } else if (frame >= 0) {
        args << u"--frame"_s << QString::number(frame) << u"--pick"_s;
    }
    auto *worker = new QProcess(this);
    m_job = {{u"id"_s, id}, {u"scene_id"_s, sceneId}, {u"state"_s, u"running"_s}, {u"name"_s, name}};
    if (frame >= 0) {
        m_job.insert(u"preview"_s, true);
    }
    if (dropTrack >= 0) {
        m_job.insert(u"dropTrack"_s, dropTrack);
    }
    connect(worker, &QProcess::errorOccurred, this, [this, worker](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) {
            m_job[u"state"_s] = u"failed"_s;
            m_job[u"error"_s] = worker->errorString();
            worker->deleteLater();
        }
    });
    connect(worker, &QProcess::readyReadStandardOutput, this, [this, worker]() {
        while (worker->canReadLine()) {
            const auto line = worker->readLine().trimmed();
            if (line.startsWith("elements:")) {
                worker->setProperty("elements", QJsonDocument::fromJson(line.mid(9)).object());
            } else if (line.startsWith("frames:")) {
                m_job[u"frames"_s] = QJsonDocument::fromJson(line.mid(7)).array().toVariantList();
            } else if (line.startsWith("progress:")) {
                m_job[u"progress"_s] = line.mid(9).toInt();
            }
        }
    });
    const auto files = scene.value(u"files"_s).toObject();
    const auto inputs = MotionAssets::resolve(scene);
    const auto version = renderRevision(scene, inputs);
    QMap<QString, QString> targets;
    if (updateOnly) {
        for (const auto &binId : binClips().value(sceneId)) {
            if (const auto clip = pCore->projectItemModel()->getClipByBinID(binId)) {
                targets.insert(binId, clip->url());
            }
        }
    }
    connect(worker, &QProcess::finished, this, [this, worker, version, output, frame, sceneId, scene, targets, updateOnly, sheet, inspect, stem, sequence, position, playhead](int code, QProcess::ExitStatus status) {
        worker->deleteLater();
        m_job[u"state"_s] = u"failed"_s;
        if (code || status != QProcess::NormalExit || !QFile::exists(output)) {
            const auto error = QString::fromUtf8(worker->readAllStandardError()).trimmed();
            m_job[u"error"_s] = error.isEmpty() ? i18n("Motion render failed.") : error.right(900);
            return;
        }
        if (m_scenes.value(sceneId).toObject() != scene || renderRevision(scene, MotionAssets::resolve(scene)) != version) {
            m_job[u"error"_s] = i18n("Scene changed during rendering. Render the new version.");
            return;
        }
        m_job[u"path"_s] = output;
        m_job[u"url"_s] = QUrl::fromLocalFile(output);
        if (frame >= 0) {
            const auto colors = worker->property("elements").toJsonObject();
            const auto map = colors.isEmpty() ? QImage() : QImage(m_preview.filePath(stem + u".pick.png"_s));
            MotionSelection selection;
            m_job[u"elements"_s] = selection.load(map, colors);
            m_job[u"frame"_s] = frame;
            if (!inspect) {
                setThumbnail(sceneId, output, frame);
                m_selection = std::move(selection);
                m_previewId = m_job.value(u"id"_s).toString();
            }
        } else if (!sheet) {
            if (parent() != pCore->currentDoc() || pCore->currentDoc()->isBusy()) {
                m_job[u"error"_s] = i18n("The project changed during rendering.");
                return;
            }
            const auto model = pCore->projectItemModel();
            auto ids = binClips().value(sceneId);
            if (updateOnly) {
                // A user may have removed or replaced a clip during the background render.
                ids.removeIf([&](const QString &binId) {
                    const auto clip = model->getClipByBinID(binId);
                    return !clip || targets.value(binId) != clip->url();
                });
                if (ids.isEmpty()) {
                    m_job[u"state"_s] = u"done"_s;
                    return;
                }
            }
            if (ids.isEmpty()) {
                Fun undo = []() { return true; };
                Fun redo = []() { return true; };
                const auto binId = ClipCreator::createClipFromFile(output, model->getRootFolder()->clipId(), model, undo, redo);
                if (binId == u"-1" || binId.isEmpty()) {
                    m_job[u"error"_s] = i18n("Cannot import the motion clip.");
                    return;
                }
                pCore->pushUndo(undo, redo, i18n("Add motion clip"));
                ids << binId;
                m_job[u"newClip"_s] = true;
            } else {
                for (const auto &binId : std::as_const(ids)) {
                    if (!pCore->bin()->replaceSingleClip(binId, output)) {
                        m_job[u"error"_s] = i18n("The clip was not replaced.");
                        return;
                    }
                }
            }
            m_job[u"revision"_s] = version;
            m_job[u"binIds"_s] = ids;
            // Import and replacement load the producer asynchronously.
            m_job[u"state"_s] = u"running"_s;
            finishImport(sequence, position == -1 ? playhead : position, playhead);
            return;
        }
        m_job[u"state"_s] = u"done"_s;
    });
    startRenderer(worker, m_runtime, files, inputs, args);
    worker->closeWriteChannel();
    return m_job;
}

void MotionWorkspace::finishImport(const QUuid &sequence, int position, int playhead, int attempts)
{
    auto *doc = pCore->currentDoc();
    if (!doc || doc != parent() || doc->isBusy()) {
        m_job[u"state"_s] = u"failed"_s;
        m_job[u"error"_s] = i18n("The project changed during rendering.");
        return;
    }
    const auto ids = m_job.value(u"binIds"_s).toStringList();
    const QFileInfo output(m_job.value(u"path"_s).toString());
    for (const auto &id : ids) {
        const auto clip = pCore->projectItemModel()->getClipByBinID(id);
        if (clip && clip->statusReady() && QFileInfo(clip->url()) == output) {
            continue;
        }
        if (!clip || attempts >= 300) {
            m_job[u"state"_s] = u"failed"_s;
            m_job[u"error"_s] = i18n("Cannot import the motion clip.");
            return;
        }
        QTimer::singleShot(100, this, [this, sequence, position, playhead, attempts] {
            finishImport(sequence, position, playhead, attempts + 1);
        });
        return;
    }
    const auto sceneId = m_job.value(u"scene_id"_s).toString();
    const auto scene = m_scenes.value(sceneId).toObject();
    const auto version = m_job.value(u"revision"_s).toString();
    if (version != renderRevision(scene, MotionAssets::resolve(scene))) {
        m_job[u"state"_s] = u"failed"_s;
        m_job[u"error"_s] = i18n("Scene changed during rendering. Render the new version.");
        return;
    }
    // Persist the name and poster on the new producer after asynchronous replacement.
    QVariantMap timing;
    addTiming(timing, scene, pCore->getCurrentFps());
    const int poster = m_thumbnails.contains(sceneId) ? m_thumbnails.value(sceneId).frame : timing.value(u"preview_frame"_s).toInt();
    for (const auto &id : ids) {
        const auto clip = pCore->projectItemModel()->getClipByBinID(id);
        if (!clip) {
            continue;
        }
        QString label = clip->clipName();
        if (m_job.value(u"newClip"_s).toBool() || label.isEmpty() || label.endsWith(u"--"_s + sceneId + u".motion.mov"_s)) {
            label = scene.value(u"name"_s).toString();
        }
        clip->setProperties({{u"wunjo:clipname"_s, label}});
        if (poster > 0 && clip->getThumbFrame() == 0) {
            clip->setThumbFrame(poster);
        }
    }
    m_changed.remove(sceneId);
    m_updates.remove(sceneId);
    m_renders.insert(sceneId, QJsonObject{{u"revision"_s, version}, {u"output"_s, output.dir().dirName()}});
    doc->setDocumentProperty(u"motionRenders"_s, QString::fromUtf8(QJsonDocument(m_renders).toJson(QJsonDocument::Compact)));
    doc->setModified();
    Q_EMIT pendingScenesChanged();
    m_job[u"progress"_s] = 100;
    if (sequence.isNull()) {
        // Reveal the result even when the user requested a bin-only render.
        if (m_updating != m_job.value(u"id"_s).toString()) {
            pCore->selectBinClip(ids.first());
        }
    } else {
        placeOnTimeline(sequence, position, playhead, ids);
    }
    m_job[u"state"_s] = u"done"_s;
}

void MotionWorkspace::placeOnTimeline(const QUuid &sequence, int position, int playhead, const QStringList &ids)
{
    const auto timeline = pCore->currentDoc()->getTimeline(sequence, true);
    const auto fail = [this, &ids](const QString &reason) {
        m_job[u"timeline_reason"_s] = reason;
        pCore->selectBinClip(ids.first());
        const auto message = i18n("Motion clip rendered to the Project Bin. It could not be placed on the timeline.");
        m_job[u"timeline_error"_s] = message;
        pCore->displayMessage(message, ErrorMessage);
    };
    if (!timeline || sequence != pCore->currentTimelineId()) {
        fail(u"sequence_unavailable"_s);
        return;
    }
    int clipId = -1;
    // Explicit drops always create a new instance at the requested location.
    // MCP renders retain their existing "update or place" semantics.
    if (m_job.contains(u"dropTrack"_s)) {
        const int track = m_job.value(u"dropTrack"_s).toInt();
        if (!timeline->isTrack(track) || timeline->trackIsLocked(track) || timeline->isAudioTrack(track)
            || !timeline->requestClipInsertion(ids.first(), track, position, clipId, true, true, false)) {
            fail(u"insertion_failed"_s);
        } else {
            pCore->selectTimelineItem(clipId);
            m_job[u"timeline"_s] = QVariantMap{{u"inserted"_s, true}, {u"clip_id"_s, clipId}, {u"position"_s, position}, {u"track_id"_s, track}};
        }
        return;
    }
    const auto model = pCore->projectItemModel();
    for (const auto &id : ids) {
        const auto clip = model->getClipByBinID(id);
        for (const int instance : clip->timelineInstances(sequence)) {
            if (timeline->isClip(instance) && timeline->getClipTrackId(instance) >= 0) {
                clipId = instance;
                break;
            }
        }
    }
    const bool inserted = clipId < 0;
    if (inserted) {
        if (!TimelineFunctions::placeGeneratedClip(sequence, position, ids.first(), true)) {
            fail(u"insertion_failed"_s);
            return;
        }
        clipId = model->getClipByBinID(ids.first())->timelineInstances(sequence).value(0, -1);
    }
    if (!timeline->isClip(clipId) || !timeline->isTrack(timeline->getClipTrackId(clipId))) {
        fail(u"instance_unavailable"_s);
        return;
    }
    const int start = timeline->getClipPosition(clipId);
    const int track = timeline->getClipTrackId(clipId);
    const auto scene = m_scenes.value(m_job.value(u"scene_id"_s).toString()).toObject();
    const auto config = QJsonDocument::fromJson(scene.value(u"files"_s).toObject().value(u"motion.json"_s).toString().toUtf8()).object();
    const int length = qMax(1, timeline->getClipPlaytime(clipId));
    const double preview = qBound(0., config.value(u"preview"_s).toDouble(), 3600.);
    const int offset = qRound(preview * pCore->getCurrentFps()) - timeline->getClipIn(clipId);
    const int sample = start + (offset > 0 && offset < length ? offset : length / 2);
    m_job[u"timeline"_s] = QVariantMap{{u"inserted"_s, inserted}, {u"clip_id"_s, clipId}, {u"position"_s, start}, {u"track_id"_s, track},
                                      {u"track"_s, timeline->getTrackTagById(track)}, {u"preview_frame"_s, sample}};
    if (playhead == qMax(0, pCore->getMonitorPosition())) {
        pCore->selectTimelineItem(clipId);
        pCore->seekMonitor(Wunjo::ProjectMonitor, sample);
    }
}
