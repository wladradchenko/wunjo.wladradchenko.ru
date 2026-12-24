// SPDX-License-Identifier: GPL-3.0-only
#include "sceneworkspace.h"
#include <KLocalizedString>
#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QSaveFile>
#include <QTimer>
#include <QUuid>

using namespace Qt::StringLiterals;

namespace {
QString uniqueId()
{
    return QUuid::createUuid().toString(QUuid::Id128);
}

QString textFile(const QString &path)
{
    QFile file(path);
    return file.open(QIODevice::ReadOnly) ? QString::fromUtf8(file.readAll()) : QString();
}

QJsonObject failure(const QString &text)
{
    return {{u"error"_s, text}};
}

QJsonObject sceneGuide(const QString &runtime, const QJsonValue &topics)
{
    // Keep the original guide + example response for clients predating topic selection.
    static const QStringList sections{u"core"_s, u"geometry"_s, u"motion"_s, u"math"_s, u"fcurve"_s, u"constraints"_s, u"surfaces"_s,
                                      u"actors"_s, u"interaction"_s, u"camera"_s, u"examples"_s};
    bool all = topics.isUndefined();
    QStringList selected;
    if (!all) {
        if (!topics.isArray()) {
            return failure(i18n("Expected a list of 3D guide topics."));
        }
        for (const auto &value : topics.toArray()) {
            const QString name = value.toString().trimmed().toLower();
            if (name == u"all") {
                all = true;
            } else if (sections.contains(name)) {
                selected.append(name);
            } else {
                return failure(i18n("Unknown 3D guide topic. Choose from %1.", sections.join(u", "_s)));
            }
        }
        if (selected.isEmpty()) {
            selected.append(u"core"_s);
        }
    }
    QStringList guide;
    QJsonObject result;
    // Read each requested file once, in dependency order, using only known names.
    for (const auto &name : sections) {
        if (!all && !selected.contains(name)) {
            continue;
        }
        const auto file = name == u"core" ? u"/guide.md"_s : name == u"examples" ? u"/example.js"_s : u"/guides/"_s + name + u".md"_s;
        const auto text = textFile(runtime + file);
        if (text.isEmpty()) {
            return failure(i18n("Could not read the 3D guide section %1.", name));
        }
        if (name == u"examples") {
            result.insert(u"example"_s, text);
        } else {
            guide.append(text);
        }
    }
    result.insert(u"guide"_s, guide.join(u'\n'));
    return result;
}

bool save(const QString &path, const QByteArray &bytes)
{
    QSaveFile file(path);
    return file.open(QIODevice::WriteOnly) && file.write(bytes) == bytes.size() && file.commit();
}
}

void SceneWorkspace::configure(const QString &cache, const QString &runtime, const QSize &size, const QString &python,
                               const QStringList &args, const QProcessEnvironment &env, const QString &ffmpeg)
{
    m_cache = cache;
    m_runtime = runtime;
    m_size = size;
    m_python = python;
    m_args = args;
    m_env = env;
    m_ffmpeg = ffmpeg.isEmpty() ? u"ffmpeg"_s : ffmpeg;
    for (auto &src : m_sources) {
        if (src.builtin()) {
            src.preview = cacheFile(src);
        }
    }
}

void SceneWorkspace::setProjectFormat(const QSize &size, double fps)
{
    m_size = size;
    m_fps = fps;
}

QString SceneWorkspace::cacheFile(const Source &source) const
{
    // Never trust a cache path from an opened project. Save As and copies of a
    // document may share the project UUID while differing in scene content.
    const QJsonArray spec{source.id, source.embedded.value(u"source"_s), source.embedded.value(u"params"_s),
                          source.frames, source.fps, source.aspect};
    const auto bytes = QJsonDocument(spec).toJson(QJsonDocument::Compact);
    const auto digest = QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex();
    return m_cache + u"/v1-"_s + QString::fromLatin1(digest) + u".glb"_s;
}

QJsonObject SceneWorkspace::describe(const Source &source) const
{
    return {{u"scene_id"_s,source.id},{u"name"_s,source.name},{u"builtin"_s,source.builtin()},
            {u"provider"_s,source.builtin() ? u"Wunjo 3D"_s : source.plugin},{u"revision"_s,source.revision()},
            {u"frames"_s,source.frames},{u"fps"_s,source.fps},{u"aspect"_s,source.aspect}};
}

QJsonObject SceneWorkspace::request(const QJsonObject &input)
{
    const auto action = input.value(u"action"_s).toString();
    if (action == u"guide") {
        return sceneGuide(m_runtime, input.value(u"topics"_s));
    }
    if (action == u"list") {
        QJsonArray rows;
        for (const auto &src : m_sources) {
            rows.append(describe(src));
        }
        return {{u"scenes"_s,rows},{u"active"_s,m_selected},{u"fps"_s,m_fps},{u"width"_s,m_size.width()},{u"height"_s,m_size.height()}};
    }
    if (action == u"status") {
        return m_job;
    }
    const auto *src = find(input.value(u"scene_id"_s).toString());
    if (action != u"create" && !src) {
        return failure(i18n("3D scene not found."));
    }
    if (action == u"read") {
        auto info = describe(*src);
        if (src->builtin()) {
            for (auto key : {u"source"_s, u"params"_s, u"objects"_s}) {
                info.insert(key, src->embedded.value(key));
            }
        } else {
            info.insert(u"path"_s,src->path);
        }
        return info;
    }
    if (busy()) {
        return failure(i18n("Wait for the current 3D job to finish."));
    }
    if (action == u"show") {
        show(src->id);
        return describe(*src);
    }
    if (action != u"create" && !src->builtin()) {
        return failure(i18n("Use the source plugin to edit this scene."));
    }
    if (action == u"render" || action == u"board") {
        if (!QFileInfo(src->preview).isFile()) {
            return failure(i18n("Open the scene first to rebuild the preview."));
        }
        m_selected = src->id;
        Q_EMIT sceneChanged();
        process(*src,action);
        return m_job;
    }
    if (action != u"create" && action != u"write" && action != u"duplicate") {
        return failure(i18n("Unknown 3D action."));
    }
    if (action == u"write" && input.value(u"revision"_s).toString() != src->revision()) {
        return failure(i18n("The scene has changed. Read the latest version before editing."));
    }
    Source next;
    if (action != u"create") {
        next = *src;
    } else {
        next.aspect = double(m_size.width()) / qMax(1,m_size.height());
        next.fps = m_fps;
        next.frames = qMax(1,qRound(3*m_fps));
        next.name = i18n("3D Scene");
        next.embedded.insert(u"source"_s,textFile(m_runtime + u"/example.js"_s));
        next.embedded.insert(u"params"_s,QJsonObject());
    }
    if (action != u"write") {
        next.id = uniqueId();
    }
    if (input.contains(u"name"_s)) {
        next.name = input.value(u"name"_s).toString().trimmed();
    }
    if (input.contains(u"seconds"_s)) {
        const double seconds = input.value(u"seconds"_s).toDouble();
        if (!(seconds>0 && seconds<=600 && next.fps*seconds<=14400)) {
            return failure(i18n("Invalid 3D scene duration."));
        }
        next.frames = qMax(1,qRound(seconds*next.fps));
    }
    for (auto key : {u"source"_s,u"params"_s}) {
        if (input.contains(key)) {
            next.embedded.insert(key,input.value(key));
        }
    }
    if (next.name.isEmpty() || next.name.size()>128 || next.embedded.value(u"source"_s).toString().trimmed().isEmpty()
        || !next.embedded.value(u"params"_s).isObject() || QJsonDocument(next.embedded).toJson(QJsonDocument::Compact).size()>1024*1024) {
        return failure(i18n("Check the scene name, JavaScript and parameters."));
    }
    next.embedded.insert(u"revision"_s,uniqueId());
    process(next,action);
    return m_job;
}

void SceneWorkspace::publish(Source next, const QString &action)
{
    const auto *old = find(next.id);
    if (old && action != u"refresh") {
        const bool undo = action == u"undo";
        auto &stack = (undo ? m_redo : m_undo)[next.id];
        stack.append(*old);
        if (stack.size()>30) {
            stack.removeFirst();
        }
        if (undo || action == u"redo") {
            (undo ? m_undo : m_redo)[next.id].removeLast();
        } else {
            m_redo.remove(next.id);
        }
    }
    m_selected = next.id;
    if (old) {
        m_sources[old-m_sources.constData()] = next;
    } else {
        m_sources.append(next);
    }
    ++m_revision;
    if (action != u"refresh") {
        Q_EMIT sourcesChanged();
    }
    Q_EMIT sceneChanged();
    Q_EMIT showRequested();
}

void SceneWorkspace::process(Source next, const QString &action)
{
    const bool board = action == u"board";
    const bool movie = action == u"render";
    const bool draw = board || movie;
    m_action = action;
    m_job = {{u"id"_s,uniqueId()},{u"scene_id"_s,next.id},{u"state"_s,u"running"_s}};
    m_message = movie ? i18n("Rendering video…") : i18n("Preparing 3D preview…");
    m_progress = -1;
    Q_EMIT jobChanged();
    auto fail = [this](const QString &message) {
        m_job.insert(u"error"_s,message);
        m_job.insert(u"state"_s,u"failed"_s);
        complete(message);
    };
    if (m_cache.isEmpty() || !QDir().mkpath(m_cache) || (!draw && !QFileInfo(m_runtime + u"/build.py"_s).isFile())) {
        return fail(i18n("The 3D runtime or its cache is unavailable."));
    }
    const auto path = movie ? newMediaPath(u"mp4"_s) : m_cache + u'/' + uniqueId() + (board ? u".png"_s : u".glb"_s);
    if (path.isEmpty()) {
        return fail(i18n("Could not save the rendered video."));
    }
    QJsonObject spec = describe(next);
    spec.insert(u"id"_s,next.id);
    auto *worker = new QProcess(this);
    m_worker = worker;
    connect(worker, &QProcess::readyReadStandardOutput, this, [this,worker] {
        while (worker->canReadLine()) {
            const QByteArray line = worker->readLine().trimmed();
            if (line.startsWith('{')) {
                worker->setProperty("metadata",line);
            } else {
                bool ok;
                const int percent = line.toInt(&ok);
                if (ok) {
                    m_job.insert(u"progress"_s,percent);
                    updateProgress(percent);
                }
            }
        }
    });
    connect(worker, &QProcess::errorOccurred, this, [this,worker,fail](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) {
            m_worker.clear();
            fail(worker->errorString());
            worker->deleteLater();
        }
    });
    connect(worker,&QProcess::finished,this,[this,worker,path,next,action,fail,draw,movie](int code,QProcess::ExitStatus status) mutable {
        worker->deleteLater();
        m_worker.clear();
        if (m_cancelling || code || status != QProcess::NormalExit || QFileInfo(path).size()<=0) {
            QFile::remove(path);
            const QString reason = QString::fromUtf8(worker->readAllStandardError()).trimmed().right(1200);
            return fail(m_cancelling ? i18n("Cancelled.") : reason.isEmpty() ? i18n("3D processing failed.") : reason);
        }
        if (draw) {
            m_job.insert(u"path"_s,path);
        } else {
            const auto meta = QJsonDocument::fromJson(worker->property("metadata").toByteArray()).object();
            next.preview = cacheFile(next);
            // A refresh may replace a damaged GLB. Never pair a stale file with new pick data.
            QFile generated(path);
            if (!meta.value(u"objects"_s).isObject() || !meta.value(u"owners"_s).isArray()
                || (!generated.rename(next.preview) && (!generated.open(QIODevice::ReadOnly) || !save(next.preview, generated.readAll())))) {
                QFile::remove(path);
                return fail(i18n("Could not save the 3D preview."));
            }
            generated.close();
            QFile::remove(path);
            next.embedded.insert(u"objects"_s,meta.value(u"objects"_s));
            next.embedded.insert(u"owners"_s,meta.value(u"owners"_s));
            next.verticalFov = meta.value(u"verticalFov"_s).toArray();
            m_job.insert(u"revision"_s,next.revision());
            m_job.insert(u"reach_warnings"_s, meta.value(u"reach_warnings"_s).toArray());
            m_job.insert(u"camera_warnings"_s, meta.value(u"camera_warnings"_s).toArray());
        }
        m_job.insert(u"state"_s,u"done"_s);
        complete(movie ? i18n("Video added to the Project Bin.") : QString());
        if (!draw) {
            publish(next,action);
        } else if (movie) {
            Q_EMIT fileReady(path);
        }
    });
    if (draw) {
        spec.insert(u"width"_s,m_size.width());
        spec.insert(u"height"_s,m_size.height());
        spec.insert(u"ffmpeg"_s,m_ffmpeg);
        spec.insert(u"preview"_s,QUrl::fromLocalFile(next.preview).toString());
        spec.insert(u"verticalFov"_s,next.verticalFov);
        spec.insert(u"output"_s,path);
        spec.insert(u"board"_s,board);
        worker->start(QCoreApplication::applicationFilePath(),{u"--wunjo-scene-frames"_s});
    } else {
        spec.insert(u"source"_s,next.embedded.value(u"source"_s));
        spec.insert(u"params"_s,next.embedded.value(u"params"_s));
        worker->setProcessEnvironment(m_env);
        worker->setWorkingDirectory(m_runtime);
        worker->start(m_python,m_args + QStringList{m_runtime + u"/build.py"_s,path});
        QTimer::singleShot(180000,worker,[worker] { if (worker->state()!=QProcess::NotRunning) worker->kill(); });
    }
    worker->write(QJsonDocument(spec).toJson(QJsonDocument::Compact));
    worker->closeWriteChannel();
}

void SceneWorkspace::duplicate(const QString &id)
{
    request({{u"action"_s,u"duplicate"_s},{u"scene_id"_s,id}});
}

void SceneWorkspace::history(bool redo)
{
    const auto stack = (redo ? m_redo : m_undo).value(m_selected);
    if (!busy() && !stack.isEmpty()) {
        process(stack.last(),redo ? u"redo"_s : u"undo"_s);
    }
}

void SceneWorkspace::exportScene(const QString &id, const QUrl &url, bool source)
{
    const auto *src = find(id);
    if (!src || busy() || !src->builtin() || !url.isLocalFile()) {
        return;
    }
    auto path = url.toLocalFile();
    bool ok = false;
    if (source) {
        path = QDir(path).filePath(src->id);
        auto spec = describe(*src);
        spec.insert(u"params"_s,src->embedded.value(u"params"_s));
        if (QDir().mkdir(path)) {
            ok = save(path + u"/Scene.js"_s,src->embedded.value(u"source"_s).toString().toUtf8())
                 && save(path + u"/scene.json"_s,QJsonDocument(spec).toJson());
        }
    } else {
        QFile file(src->preview);
        if (file.open(QIODevice::ReadOnly)) {
            ok = save(path,file.readAll());
        }
    }
    complete(ok ? i18n("Exported to %1",path) : i18n("Could not export to %1.",path));
}

void SceneWorkspace::openWith(const QString &plugin)
{
    const auto *src = selected();
    if (!busy() && src && src->builtin() && QFileInfo(src->preview).isFile() && m_providers.value(plugin).value(u"receive_glb"_s).toBool()) {
        m_handleProvider = plugin;
        m_action = u"scene_receive"_s;
        m_message = i18n("Opening scene…");
        Q_EMIT jobChanged();
        Q_EMIT jobRequested(plugin, QJsonObject{{u"action"_s,m_action},{u"source"_s,src->preview},{u"name"_s,src->name},
                                               {u"fps"_s,src->fps},{u"frames"_s,src->frames},{u"verticalFov"_s,src->verticalFov}});
    }
}

void SceneWorkspace::mention(const QString &objectId)
{
    const auto *src = selected();
    if (!src || !src->builtin()) return;
    auto object = src->embedded.value(u"objects"_s).toObject().value(objectId).toObject();
    if (object.isEmpty()) return;
    object.insert(u"scene_id"_s,src->id);
    object.insert(u"object_id"_s,objectId);
    Q_EMIT objectMentioned(object.toVariantMap());
}
