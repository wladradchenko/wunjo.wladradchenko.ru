// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "scene3d/sceneworkspace.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QTemporaryDir>

using namespace Qt::StringLiterals;

TEST_CASE("3D guide returns only requested sections and keeps the original full response", "[scene3d]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    SceneWorkspace workspace(folder.path(), {}, 25);
    const auto root = QFileInfo(QString::fromUtf8(__FILE__)).absoluteDir().absoluteFilePath(u"../data/scene3d"_s);
    workspace.configure(folder.path(), root, QSize(1280, 720), {}, {}, {}, {});
    const auto query = [&](QJsonArray topics) {
        return workspace.request({{u"action"_s, u"guide"_s}, {u"topics"_s, topics}});
    };
    const auto core = query({u"core"_s});
    REQUIRE(core.value(u"guide"_s).toString().contains(u"scene3d_write"));
    CHECK(core.value(u"guide"_s).toString().contains(u"inline_image=true"));
    CHECK_FALSE(core.contains(u"example"_s));
    CHECK(query({}) == core);
    const auto camera = query({u"camera"_s});
    CHECK(camera.value(u"guide"_s).toString().contains(u"cameraPath("));
    CHECK_FALSE(camera.value(u"guide"_s).toString().contains(u"actor("));
    CHECK_FALSE(camera.contains(u"example"_s));
    const auto combined = query({u"camera"_s, u" Core "_s, u"camera"_s});
    CHECK(combined.value(u"guide"_s).toString() == core.value(u"guide"_s).toString() + u'\n' + camera.value(u"guide"_s).toString());
    const auto example = query({u"examples"_s});
    CHECK(example.value(u"guide"_s).toString().isEmpty());
    CHECK(example.value(u"example"_s).toString().contains(u"Red boxer"));
    const auto legacy = workspace.request({{u"action"_s, u"guide"_s}});
    CHECK(legacy == query({u"all"_s}));
    CHECK(legacy.value(u"example"_s) == example.value(u"example"_s));
    for (const auto &topic : {u"motion"_s, u"math"_s, u"fcurve"_s, u"constraints"_s, u"surfaces"_s, u"actors"_s, u"geometry"_s, u"interaction"_s}) {
        const auto part = query({topic});
        const auto body = part.value(u"guide"_s).toString();
        REQUIRE_FALSE(body.isEmpty());
        CHECK(legacy.value(u"guide"_s).toString().contains(body));
        CHECK_FALSE(part.contains(u"example"_s));
    }
    CHECK(query({u"core"_s, u"../example"_s}).contains(u"error"_s));
    CHECK(query({u"all"_s, u"typo"_s}).contains(u"error"_s));
    CHECK(workspace.request({{u"action"_s, u"guide"_s}, {u"topics"_s, u"camera"_s}}).contains(u"error"_s));
    CHECK(workspace.sources().isEmpty());
}

TEST_CASE("3D sources persist independently of rendered media and plugins", "[scene3d]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    const auto write = [&](const QString &name, const QByteArray &contents) {
        QFile file(folder.filePath(name));
        REQUIRE(file.open(QIODevice::WriteOnly));
        REQUIRE(file.write(contents) == contents.size());
        return file.fileName();
    };
    const auto source = write(u"Example.scene"_s, "original");
    const auto preview = write(u"preview.glb"_s, "glTF");
    const QMap<QString, QJsonObject> plugins{{u"provider"_s, {{u"extensions"_s, QJsonArray{u"scene"_s}}}}};
    SceneWorkspace workspace(folder.path(), {}, 25);
    CHECK(workspace.sources().isEmpty());
    REQUIRE_FALSE(workspace.accepts(QUrl::fromLocalFile(source)));
    workspace.setProviders(plugins);
    REQUIRE(workspace.accepts(QUrl::fromLocalFile(source)));
    CHECK_FALSE(workspace.accepts(QUrl(u"https://example.org/file.glb"_s)));
    QStringList actions;
    QStringList media;
    QObject::connect(&workspace, &SceneWorkspace::jobRequested, [&](const QString &id, const QJsonObject &input) {
        CHECK(id == u"provider");
        CHECK(input.value(u"source"_s).toString() == source);
        actions.append(input.value(u"action"_s).toString());
    });
    QObject::connect(&workspace, &SceneWorkspace::fileReady, [&](const QString &path) { media << path; });
    workspace.importFiles({QUrl::fromLocalFile(source)});
    REQUIRE(actions == QStringList{u"scene_preview"_s});
    CHECK(workspace.busy());
    workspace.render();
    CHECK(actions.size() == 1);
    const QJsonObject descriptor{{u"source"_s, source}, {u"preview"_s, preview}, {u"frames"_s, 32}, {u"verticalFov"_s, QJsonArray{54, 42}}};
    workspace.finishJob({{u"scene3d"_s, descriptor}}, {});
    REQUIRE_FALSE(workspace.busy());
    CHECK(media.isEmpty());
    workspace.importFiles({QUrl::fromLocalFile(source)});
    CHECK(actions.size() == 1);
    CHECK(workspace.sources().size() == 1);
    const QString state = workspace.serialize();
    CHECK_FALSE(state.contains(source));
    SceneWorkspace relocated(folder.filePath(u"other"_s), state, 25);
    CHECK(relocated.scene().value(u"path"_s).toString() == source);
    SceneWorkspace restored(folder.path(), state, 25);
    CHECK(restored.scene().value(u"preview"_s).toUrl().toLocalFile() == preview);
    const auto external = restored.request({{u"action"_s, u"read"_s}, {u"scene_id"_s, restored.scene().value(u"id"_s).toString()}});
    CHECK(external.value(u"builtin"_s) == false);
    CHECK(external.value(u"provider"_s).toString() == u"provider");
    CHECK(external.value(u"path"_s).toString() == source);
    CHECK_FALSE(external.contains(u"source"_s));
    CHECK_FALSE(restored.scene().value(u"canRender"_s).toBool());
    restored.setProviders(plugins);
    CHECK(restored.scene().value(u"canRender"_s).toBool());
    CHECK(restored.scene().value(u"frames"_s).toInt() == 32);
    CHECK(restored.scene().value(u"verticalFov"_s).toList().size() == 2);
    REQUIRE(workspace.registerSource(u"provider"_s, {{u"source"_s, source}}));
    CHECK(workspace.serialize() == state);

    for (const auto &content : {QByteArray("first"), QByteArray("second")}) {
        workspace.render();
        REQUIRE(actions.last() == u"scene_render");
        const auto path = write(u"output.mp4"_s, content);
        const QJsonObject output{{u"type"_s, u"video"_s}, {u"path"_s, path}};
        workspace.finishJob({{u"outputs"_s, QJsonArray{output}}}, {});
        REQUIRE_FALSE(workspace.busy());
    }
    REQUIRE(media.size() == 2);
    CHECK(media.first() != media.last());
    QFile first(media.first());
    REQUIRE(first.open(QIODevice::ReadOnly));
    CHECK(first.readAll() == "first");
    CHECK(workspace.serialize() == state);
    workspace.render();
    workspace.finishJob({}, u"Failed"_s);
    CHECK(workspace.message() == u"Failed");
    CHECK(media.size() == 2);
    workspace.remove(workspace.scene().value(u"id"_s).toString());
    CHECK(workspace.sources().isEmpty());
    CHECK(QFile::exists(source));
    CHECK(QFile::exists(preview));
    CHECK(QFile::exists(media.last()));
    workspace.importFiles({QUrl::fromLocalFile(preview)});
    CHECK_FALSE(workspace.scene().value(u"canRender"_s).toBool());
    workspace.render();
    CHECK_FALSE(workspace.busy());
    CHECK(actions.size() == 4);
}

TEST_CASE("3D preview failures, cancellation and project reload never import media", "[scene3d]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    QFile source(folder.filePath(u"Missing preview.scene"_s));
    REQUIRE(source.open(QIODevice::WriteOnly));
    source.close();
    const QMap<QString, QJsonObject> providers{{u"provider"_s, {{u"extensions"_s, QJsonArray{u"scene"_s}}}}};
    SceneWorkspace original(folder.path(), {}, 25);
    original.setProviders(providers);
    REQUIRE(original.registerSource(u"provider"_s, {{u"source"_s, source.fileName()}}));
    SceneWorkspace workspace(folder.path(), original.serialize(), 25);
    int jobs = 0;
    int cancellations = 0;
    int imported = 0;
    QObject::connect(&workspace, &SceneWorkspace::jobRequested, [&] { ++jobs; });
    QObject::connect(&workspace, &SceneWorkspace::cancelRequested, [&] { ++cancellations; });
    QObject::connect(&workspace, &SceneWorkspace::fileReady, [&] { ++imported; });
    workspace.setProviders(providers);
    workspace.openExternal();
    CHECK(jobs == 0);
    const auto id = workspace.scene().value(u"id"_s).toString();
    workspace.show(id);
    CHECK(jobs == 1);
    workspace.remove(id);
    workspace.updateProgress(130);
    CHECK(workspace.progress() == 100);
    workspace.cancel();
    workspace.cancel();
    CHECK(cancellations == 1);
    workspace.finishJob({}, u"Interrupted"_s);
    CHECK_FALSE(workspace.busy());
    CHECK(workspace.sources().size() == 1);
    workspace.refresh();
    workspace.finishJob({}, {});
    CHECK_FALSE(workspace.message().isEmpty());
    workspace.render();
    workspace.finishJob({}, {});
    CHECK_FALSE(workspace.message().isEmpty());
    CHECK(imported == 0);
    REQUIRE(source.remove());
    workspace.render();
    CHECK_FALSE(workspace.busy());
    CHECK(jobs == 3);
}

TEST_CASE("Chat publishes a scene before video rendering, even without media outputs", "[scene3d]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    QFile source(folder.filePath(u"Lunar.scene"_s));
    REQUIRE(source.open(QIODevice::WriteOnly));
    source.close();
    QFile preview(folder.filePath(u"preview.glb"_s));
    REQUIRE(preview.open(QIODevice::WriteOnly));
    preview.close();
    SceneWorkspace workspace(folder.path(), {}, 25);
    workspace.setProviders({{u"provider"_s, {{u"extensions"_s, QJsonArray{u"scene"_s}}}}});
    int opened = 0;
    QStringList jobs;
    QObject::connect(&workspace, &SceneWorkspace::showRequested, [&] { ++opened; });
    QObject::connect(&workspace, &SceneWorkspace::jobRequested, [&](const QString &, const QJsonObject &input) {
        jobs.append(input.value(u"action"_s).toString());
    });
    QJsonObject scene{{u"source"_s, source.fileName()}, {u"name"_s, u"Lunar launch"_s}};
    CHECK_FALSE(workspace.registerSource(u"missing"_s, scene, true));
    CHECK(opened == 0);
    REQUIRE(workspace.registerSource(u"provider"_s, scene, true));
    CHECK(opened == 1);
    REQUIRE(jobs == QStringList{u"scene_preview"_s});
    workspace.finishJob({}, u"Export unavailable"_s);
    CHECK(workspace.sources().size() == 1);
    scene.insert(u"preview_error"_s, u"Cannot export"_s);
    REQUIRE(workspace.registerSource(u"provider"_s, scene, true));
    CHECK(workspace.message() == u"Cannot export"_s);
    CHECK_FALSE(workspace.busy());
    scene.remove(u"preview_error"_s);
    scene.insert(u"preview"_s, preview.fileName());
    REQUIRE(workspace.registerSource(u"provider"_s, scene, true));
    CHECK(opened == 3);
    CHECK(workspace.scene().value(u"preview"_s).toUrl().toLocalFile() == preview.fileName());
    REQUIRE(workspace.registerSource(u"provider"_s, {{u"source"_s, source.fileName()}}));
    CHECK(opened == 3);
    CHECK(workspace.sources().size() == 1);
    CHECK(jobs.size() == 1);
}

TEST_CASE("Embedded 3D sources retain named object references when a project moves", "[scene3d]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    const auto sceneId = QString(32, u'a');
    const auto objectId = QString(32, u'b');
    const auto revision = QString(32, u'c');
    const QJsonObject boxer{{u"name"_s, u"Красный боксёр"_s}, {u"key"_s, u"red"_s}};
    const QJsonObject embedded{{u"revision"_s, revision}, {u"source"_s, u"function scene() {}"_s},
                               {u"objects"_s, QJsonObject{{objectId, boxer}}}, {u"owners"_s, QJsonArray{objectId}}};
    const QJsonObject row{{u"id"_s, sceneId}, {u"name"_s, u"Ring"_s}, {u"wunjo"_s, embedded},
                          {u"frames"_s, 75}, {u"fps"_s, 25}, {u"aspect"_s, 16.0 / 9}};
    const auto project = QJsonDocument(QJsonObject{{u"sources"_s, QJsonArray{row}}});
    SceneWorkspace first(folder.path(), QString::fromUtf8(project.toJson()), 25);
    SceneWorkspace restored(folder.filePath(u"moved"_s), first.serialize(), 25);
    const QJsonObject read{{u"action"_s, u"read"_s}, {u"scene_id"_s, sceneId}};
    const auto scene = restored.request(read);
    CHECK(scene.value(u"builtin"_s) == true);
    CHECK_FALSE(scene.contains(u"path"_s));
    CHECK(scene.value(u"source"_s) == embedded.value(u"source"_s));
    CHECK(scene.value(u"revision"_s).toString() == revision);
    CHECK(scene.value(u"objects"_s).toObject().value(objectId).toObject() == boxer);
    QVariantList refs;
    QObject::connect(&restored, &SceneWorkspace::objectMentioned, [&](const QVariantMap &ref) { refs << ref; });
    restored.mention(u"unknown"_s);
    restored.mention(objectId);
    restored.mention(objectId);
    REQUIRE(refs.size() == 2);
    CHECK(refs[0] == refs[1]);
    CHECK(refs[0].toMap().value(u"object_id"_s).toString() == objectId);
    CHECK(refs[0].toMap().value(u"scene_id"_s).toString() == sceneId);
    CHECK(refs[0].toMap().value(u"name"_s).toString() == u"Красный боксёр");
    CHECK(restored.request({{u"action"_s, u"write"_s}, {u"scene_id"_s, sceneId}}).contains(u"error"_s));
    CHECK(restored.request(read) == scene);
}
