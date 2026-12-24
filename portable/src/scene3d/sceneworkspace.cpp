// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "sceneworkspace.h"
#include <KLocalizedString>
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QQuickItemGrabResult>
#include <QUuid>
#include <QRegularExpression>
#include <algorithm>

using namespace Qt::StringLiterals;

namespace {
QString absolutePath(const QString &folder, const QString &path)
{
    if (path.isEmpty()) {
        return {};
    }
    return QDir::cleanPath(QDir(folder).absoluteFilePath(path));
}

QString fileKey()
{
    return QUuid::createUuid().toString(QUuid::Id128);
}

bool localGlb(const QString &path)
{
    return QFileInfo(path).suffix().compare(u"glb"_s, Qt::CaseInsensitive) == 0 && QFileInfo(path).isFile();
}
}

SceneWorkspace::SceneWorkspace(const QString &folder, const QString &state, double fps, QObject *parent)
    : QObject(parent)
    , m_folder(folder)
    , m_fps(fps)
{
    const auto doc = QJsonDocument::fromJson(state.toUtf8()).object();
    const auto entries = doc.value(u"sources"_s).toArray();
    const QString original = doc.value(u"folder"_s).toString();
    // A first save or Save As can change the project data directory. Prefer a
    // moved project with its files, then fall back to the original location.
    const auto restore = [&](const QString &name) {
        const QString path = absolutePath(folder, name);
        if (name.isEmpty() || QDir::isAbsolutePath(name) || original.isEmpty() || QFileInfo::exists(path)) {
            return path;
        }
        return absolutePath(original, name);
    };
    for (const auto &entry : entries) {
        const auto data = entry.toObject();
        static const QRegularExpression validId(u"^[a-f0-9]{32}$"_s);
        auto id = data.value(u"id"_s).toString();
        if (!validId.match(id).hasMatch() || find(id)) {
            id = fileKey();
        }
        const auto embedded = data.value(u"wunjo"_s).toObject();
        if (!embedded.isEmpty()) {
            Source src{id, {}, {}, {}, data.value(u"name"_s).toString(), data.value(u"frames"_s).toInt(),
                       data.value(u"fps"_s).toDouble(), data.value(u"aspect"_s).toDouble(), data.value(u"verticalFov"_s).toArray(), embedded};
            if (src.frames > 0 && src.fps >= 1 && src.aspect > 0 && validId.match(src.revision()).hasMatch() && !embedded.value(u"source"_s).toString().isEmpty()) {
                m_sources.append(src);
            }
            continue;
        }
        const auto path = restore(data.value(u"source"_s).toString());
        if (path.isEmpty()) {
            continue;
        }
        m_sources.append(Source{id, data.value(u"plugin"_s).toString(), path,
                                restore(data.value(u"preview"_s).toString()),
                                data.value(u"name"_s).toString(QFileInfo(path).fileName()), data.value(u"frames"_s).toInt(),
                                data.value(u"fps"_s).toDouble(), data.value(u"aspect"_s).toDouble(), data.value(u"verticalFov"_s).toArray()});
    }
    if (!m_sources.isEmpty()) {
        m_selected = m_sources.first().id;
    }
}

QString SceneWorkspace::serialize() const
{
    const auto stored = [this](const QString &path) {
        if (path.isEmpty() || m_folder.isEmpty()) {
            return path;
        }
        const QString relative = QDir(m_folder).relativeFilePath(path);
        return relative.startsWith(u"../") ? path : relative;
    };
    QJsonArray data;
    for (const auto &source : m_sources) {
        data.append(QJsonObject{{u"id"_s, source.id}, {u"source"_s, stored(source.path)}, {u"plugin"_s, source.plugin},
                                {u"wunjo"_s, source.embedded}, {u"preview"_s, source.builtin() ? QString() : stored(source.preview)},
                                {u"name"_s, source.name}, {u"fps"_s, source.fps}, {u"frames"_s, source.frames}, {u"aspect"_s, source.aspect},
                                {u"verticalFov"_s, source.verticalFov}});
    }
    const QJsonObject doc{{u"folder"_s, m_folder}, {u"sources"_s, data}};
    return QString::fromUtf8(QJsonDocument(doc).toJson(QJsonDocument::Compact));
}

void SceneWorkspace::setProviders(const QMap<QString, QJsonObject> &providers)
{
    m_providers = providers;
    Q_EMIT providersChanged();
    Q_EMIT sceneChanged();
}

QString SceneWorkspace::providerFor(const QString &extension) const
{
    for (auto it = m_providers.cbegin(); it != m_providers.cend(); ++it) {
        if (it->value(u"import"_s).toBool(true) && it->value(u"extensions"_s).toArray().contains(extension)) {
            return it.key();
        }
    }
    return {};
}

bool SceneWorkspace::supports(const QString &plugin, const QString &path) const
{
    return m_providers.value(plugin).value(u"extensions"_s).toArray().contains(QFileInfo(path).suffix().toLower());
}

bool SceneWorkspace::accepts(const QUrl &url) const
{
    const auto ext = QFileInfo(url.toLocalFile()).suffix().toLower();
    return url.isLocalFile() && (ext == u"glb" || !providerFor(ext).isEmpty());
}

QStringList SceneWorkspace::filters() const
{
    QStringList patterns{u"*.glb"_s};
    for (const auto &provider : m_providers) {
        if (provider.value(u"import"_s).toBool(true)) {
            const auto formats = provider.value(u"extensions"_s).toArray();
            for (const auto &ext : formats) {
                patterns << u"*."_s + ext.toString();
            }
        }
    }
    patterns.removeDuplicates();
    return {i18n("3D scenes (%1)", patterns.join(u' '))};
}

QVariantList SceneWorkspace::sources() const
{
    QVariantList rows;
    for (const auto &src : m_sources) {
        rows.append(QVariantMap{{u"id"_s, src.id}, {u"name"_s, src.name}, {u"path"_s, src.path},
                                {u"builtin"_s, src.builtin()}, {u"format"_s, src.builtin() ? u"Wunjo 3D"_s : QFileInfo(src.path).suffix().toUpper()}, {u"frames"_s, src.frames}});
    }
    return rows;
}

const SceneWorkspace::Source *SceneWorkspace::selected() const
{
    return find(m_selected);
}

const SceneWorkspace::Source *SceneWorkspace::find(const QString &id) const
{
    for (const auto &src : m_sources) {
        if (src.id == id) {
            return &src;
        }
    }
    return nullptr;
}

QVariantMap SceneWorkspace::scene() const
{
    const auto *src = selected();
    if (!src) {
        return {};
    }
    if (src->builtin()) {
        const bool available = localGlb(src->preview);
        QVariantList receivers;
        for (auto it = m_providers.cbegin(); it != m_providers.cend(); ++it) {
            if (it->value(u"receive_glb"_s).toBool()) {
                receivers << QVariantMap{{u"id"_s, it.key()}, {u"name"_s, it->value(u"name"_s).toString()}};
            }
        }
        auto value = describe(*src).toVariantMap();
        value.insert(u"id"_s, src->id);
        value.insert(u"available"_s, true);
        value.insert(u"installed"_s, true);
        value.insert(u"receivers"_s, receivers);
        value.insert(u"provider"_s, u"Wunjo 3D"_s);
        value.insert(u"canRender"_s, available);
        value.insert(u"canUndo"_s, !m_undo.value(src->id).isEmpty());
        value.insert(u"canRedo"_s, !m_redo.value(src->id).isEmpty());
        value.insert(u"preview"_s, available ? QUrl::fromLocalFile(src->preview) : QUrl());
        value.insert(u"verticalFov"_s, src->verticalFov.toVariantList());
        value.insert(u"owners"_s,src->embedded.value(u"owners"_s).toArray().toVariantList());
        value.insert(u"objects"_s, src->embedded.value(u"objects"_s).toObject().toVariantMap());
        return value;
    }
    const bool installed = supports(src->plugin, src->path);
    const bool available = QFileInfo(src->path).isFile();
    const bool preview = localGlb(src->preview);
    const auto provider = m_providers.value(src->plugin);
    return {{u"id"_s, src->id}, {u"name"_s, src->name}, {u"path"_s, src->path}, {u"plugin"_s, src->plugin},
            {u"provider"_s, provider.value(u"name"_s).toString(src->plugin)}, {u"installed"_s, installed}, {u"available"_s, available},
            {u"canRender"_s, available && installed}, {u"canOpen"_s, available && installed && provider.value(u"open"_s).toBool()},
            {u"preview"_s, preview ? QUrl::fromLocalFile(src->preview) : QUrl()}, {u"revision"_s, m_revision},
            {u"stale"_s, preview && installed && QFileInfo(src->path).lastModified() > QFileInfo(src->preview).lastModified()},
            {u"fps"_s, src->fps > 0 ? src->fps : m_fps}, {u"frames"_s, src->frames}, {u"aspect"_s, src->aspect},
            {u"verticalFov"_s, src->verticalFov.toVariantList()}};
}

bool SceneWorkspace::registerSource(const QString &plugin, const QJsonObject &data, bool activate)
{
    const auto path = QFileInfo(data.value(u"source"_s).toString()).canonicalFilePath();
    if (path.isEmpty() || !QFileInfo(path).isFile() || (plugin.isEmpty() ? !localGlb(path) : !supports(plugin, path))) {
        return false;
    }
    const auto preview = plugin.isEmpty() ? path : data.value(u"preview"_s).toString();
    const auto name = data.value(u"name"_s).toString().trimmed();
    Source src{fileKey(), plugin, path, localGlb(preview) ? preview : QString(), name.isEmpty() ? QFileInfo(path).fileName() : name,
               data.value(u"frames"_s).toInt(), data.value(u"fps"_s).toDouble(), data.value(u"aspect"_s).toDouble(), data.value(u"verticalFov"_s).toArray()};
    auto found = std::find_if(m_sources.begin(), m_sources.end(), [&](const Source &row) { return row.path == path; });
    if (found != m_sources.end()) {
        // Chat can refer to the same source in many jobs without exporting a
        // new preview. Keep its owner, camera metadata and cached animation.
        if (plugin != found->plugin || (!data.contains(u"preview"_s) && !found->preview.isEmpty())) {
            if (activate && !busy()) {
                show(found->id);
            }
            return true;
        }
        src.id = found->id;
        if (name.isEmpty()) {
            src.name = found->name;
        }
        *found = src;
    } else {
        m_sources.append(src);
    }
    // An agent can finish another job while the user renders the active scene.
    if (!busy()) {
        m_selected = src.id;
        ++m_revision;
        complete(data.value(u"preview_error"_s).toString());
        Q_EMIT sceneChanged();
    }
    Q_EMIT sourcesChanged();
    // Publishing a scene may request a preview, never a video. A failed
    // export leaves the source visible with a manual retry.
    if (activate && !busy()) {
        Q_EMIT showRequested();
        if (src.preview.isEmpty() && m_message.isEmpty()) {
            refresh();
        }
    }
    return true;
}

void SceneWorkspace::importFiles(const QList<QUrl> &urls)
{
    if (busy()) {
        return;
    }
    QString last;
    for (const auto &url : urls) {
        const QFileInfo info(url.toLocalFile());
        if (!accepts(url) || !info.isFile()) {
            continue;
        }
        const auto path = info.canonicalFilePath();
        const auto found = std::find_if(m_sources.cbegin(), m_sources.cend(), [&](const Source &row) { return row.path == path; });
        if (found != m_sources.cend()) {
            last = found->id;
        } else if (registerSource(providerFor(info.suffix().toLower()), {{u"source"_s, path}})) {
            last = m_selected;
        }
    }
    if (!last.isEmpty()) {
        show(last);
    } else {
        complete(i18n("Choose a GLB file or install a plugin for this scene format."));
    }
}

void SceneWorkspace::show(const QString &id)
{
    if (busy() && id != m_selected) {
        return;
    }
    if (!busy()) {
        m_selected = id;
        complete({});
        Q_EMIT sceneChanged();
    }
    Q_EMIT showRequested();
    const auto *src = selected();
    if (src && !busy() && !localGlb(src->preview) && (src->builtin() || supports(src->plugin, src->path))) {
        refresh();
    }
}

void SceneWorkspace::remove(const QString &id)
{
    if (busy()) {
        return;
    }
    if (m_sources.removeIf([&](const Source &src) { return src.id == id; })) {
        m_undo.remove(id);
        m_redo.remove(id);
        if (id == m_selected) {
            m_selected = m_sources.isEmpty() ? QString() : m_sources.first().id;
            complete({});
            Q_EMIT sceneChanged();
        }
        Q_EMIT sourcesChanged();
    }
}

void SceneWorkspace::refresh()
{
    if (busy() || !selected()) {
        return;
    }
    if (selected()->builtin()) {
        process(*selected(), u"refresh"_s);
        return;
    }
    if (selected()->plugin.isEmpty()) {
        ++m_revision;
        Q_EMIT sceneChanged();
        return;
    }
    run(u"scene_preview"_s);
}

void SceneWorkspace::render()
{
    if (selected() && selected()->builtin()) {
        if (!busy() && localGlb(selected()->preview)) {
            process(*selected(), u"render"_s);
        }
        return;
    }
    run(u"scene_render"_s);
}

void SceneWorkspace::openExternal()
{
    run(u"scene_open"_s);
}

void SceneWorkspace::run(const QString &action)
{
    const auto *src = selected();
    if (!src || busy() || !supports(src->plugin, src->path) || !QFileInfo(src->path).isFile()
        || (action == u"scene_open" && !m_providers.value(src->plugin).value(u"open"_s).toBool())) {
        return;
    }
    m_action = action;
    m_message = action == u"scene_preview" ? i18n("Preparing 3D preview…")
        : action == u"scene_render" ? i18n("Rendering video…") : i18n("Opening scene…");
    Q_EMIT jobChanged();
    Q_EMIT jobRequested(src->plugin, QJsonObject{{u"action"_s, action}, {u"source"_s, src->path}});
}

void SceneWorkspace::cancel()
{
    if (busy() && !m_snapshot && !m_cancelling) {
        m_cancelling = true;
        if (m_worker) {
            m_worker->kill();
        } else {
            Q_EMIT cancelRequested();
        }
    }
}

void SceneWorkspace::updateProgress(int percent)
{
    m_progress = qBound(0, percent, 100);
    Q_EMIT jobChanged();
}

void SceneWorkspace::complete(const QString &message)
{
    m_message = message;
    m_progress = -1;
    m_cancelling = false;
    m_action.clear();
    m_handle.clear();
    Q_EMIT jobChanged();
}

QString SceneWorkspace::newMediaPath(const QString &suffix) const
{
    const auto dir = QDir(m_folder).filePath(u"3d/exports"_s);
    if (!QDir().mkpath(dir)) {
        return {};
    }
    return dir + u'/' + (selected()->builtin() ? u"scene-"_s + selected()->id : QFileInfo(selected()->path).completeBaseName().left(64)) + u'-' + fileKey() + u'.' + suffix;
}

void SceneWorkspace::finishJob(const QJsonObject &result, const QString &error)
{
    if (!busy() || !selected()) {
        return;
    }
    if (m_cancelling) {
        complete(i18n("Cancelled."));
        return;
    }
    if (!error.isEmpty()) {
        complete(error);
        return;
    }
    if (m_action == u"scene_receive") {
        const auto data = result.value(u"scene3d"_s).toObject();
        const QString provider = m_handleProvider;
        complete({});
        if (!registerSource(provider, data, true)) {
            complete(i18n("The plugin did not return a 3D scene."));
        }
    } else if (m_action == u"scene_preview") {
        const auto data = result.value(u"scene3d"_s).toObject();
        const QString plugin = selected()->plugin;
        if (QFileInfo(data.value(u"source"_s).toString()).canonicalFilePath() != selected()->path
            || !localGlb(data.value(u"preview"_s).toString())) {
            complete(i18n("The plugin did not return a GLB preview for this scene."));
            return;
        }
        complete({});
        registerSource(plugin, data);
    } else if (m_action == u"scene_render") {
        const auto output = result.value(u"outputs"_s).toArray().at(0).toObject();
        const QString file = output.value(u"path"_s).toString();
        const QFileInfo info(file);
        if (output.value(u"type"_s) != u"video"_s || !info.isFile() || info.size() == 0 || info.suffix().isEmpty()
            || info.canonicalFilePath() == selected()->path || info.canonicalFilePath() == selected()->preview) {
            complete(i18n("The plugin did not return a video."));
            return;
        }
        // Never reuse an earlier bin URL, even if a provider reuses its output name.
        const QString path = newMediaPath(info.suffix());
        if (path.isEmpty() || !QFile::copy(file, path)) {
            complete(i18n("Could not save the rendered video."));
            return;
        }
        complete(i18n("Video added to the Project Bin."));
        Q_EMIT fileReady(path);
    } else {
        complete({});
    }
}

void SceneWorkspace::snapshot(QQuickItem *viewport)
{
    if (!viewport || busy() || !selected()) {
        return;
    }
    m_snapshot = viewport->grabToImage();
    if (!m_snapshot) {
        complete(i18n("Could not capture the current frame."));
        return;
    }
    m_action = u"snapshot"_s;
    m_message = i18n("Saving snapshot…");
    Q_EMIT jobChanged();
    connect(m_snapshot.data(), &QQuickItemGrabResult::ready, this, [this] {
        const QString path = newMediaPath(u"png"_s);
        const auto grab = std::move(m_snapshot);
        const auto image = grab->image();
        if (!path.isEmpty() && image.save(path)) {
            complete(i18n("Snapshot added to the Project Bin."));
            Q_EMIT fileReady(path);
        } else {
            complete(i18n("Could not save the snapshot."));
        }
    });
}

// RuntimeLoader in Qt 6.10 creates standard Timeline and Camera children,
// but has no query API. Keep the version-specific discovery in one place.
// Do not retain any pointer across a reload of the GLB.
QVariantMap SceneWorkspace::playbackObjects(QObject *loader) const
{
    QVariantList timelines;
    QVariantList cameras;
    QVariantList models;
    if (loader) {
        const auto nodes = loader->findChildren<QObject *>();
        for (auto *child : nodes) {
            if (child->inherits("QQuickTimelineAnimation")) {
                child->setProperty("running", false);
            } else if (child->inherits("QQuickTimeline")) {
                timelines.append(QVariant::fromValue(child));
            } else if (child->inherits("QQuick3DModel") && selected() && selected()->builtin()) {
                models.append(QVariant::fromValue(child));
            } else if (child->inherits("QQuick3DCamera")) {
                cameras.append(QVariant::fromValue(child));
            }
        }
    }
    return {{u"timelines"_s, timelines}, {u"cameras"_s, cameras}, {u"models"_s,models}};
}
