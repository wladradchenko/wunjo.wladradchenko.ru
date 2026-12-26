// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "test_utils.hpp"
#include "bin/clipcreator.hpp"
#include "audiomixer/mixermanager.hpp"
#include "bin/mediabrowser.h"
#include "bin/model/markerlistmodel.hpp"
#include "bin/model/markersortmodel.h"
#include "bin/projectbincontrols.h"
#include "bin/projectbinpanel.h"
#include "bin/projectbinview.h"
#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "bin/projectsortproxymodel.h"
#include "chat/chatwidget.h"
#include "core.h"
#include "dialogs/subtitleedit.h"
#include "dialogs/textbasededit.h"
#include "dialogs/timeremap.h"
#include "doc/wunjodoc.h"
#include "layouts/workspacepanels.h"
#include "library/librarywidget.h"
#include "monitor/scopes/audiographspectrum.h"
#include "motion/motionfiles.h"
#include "motion/motionworkspace.h"
#include "scene3d/sceneworkspace.h"
#include "project/dialogs/clipduration.h"
#include "onlineresources/resourceservice.hpp"
#include "onlineresources/resourcewidget.hpp"
#include "project/dialogs/guideslist.h"
#include "project/dialogs/noteswidget.h"
#include "project/projectmanager.h"
#include "theme.h"
#include "timeline2/model/timelineitemmodel.hpp"
#include "timeline2/model/trackmodel.hpp"
#include "undohistorymodel.h"
#include "widgets/quickmenu.h"
#include "wunjosettings.h"

#include <kddockwidgets/Config.h>
#include <kddockwidgets/LayoutSaver.h>
#include <kddockwidgets/core/DockRegistry.h>
#include <kddockwidgets/core/DockWidget.h>
#include <kddockwidgets/core/MainWindow.h>
#include <kddockwidgets/qtquick/Platform.h>

#include <mlt++/MltFilter.h>
#include <mlt++/MltTractor.h>

#include <KConfigGroup>
#include <KSharedConfig>
#include <QClipboard>
#include <QDir>
#include <QDragEnterEvent>
#include <QItemSelectionModel>
#include <QJsonDocument>
#include <QKeyEvent>
#include <QQmlExpression>
#include <QSignalBlocker>
#include "widgets/menumodel.h"
#include <QMimeData>
#include <QQmlComponent>
#include <QQmlEngine>
#include <QQuickTextDocument>
#include <QQuickWindow>
#include <QTextBlock>
#include <QTextCursor>
#include <QQmlContext>
#include <QScopeGuard>
#include <QSignalSpy>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QTemporaryFile>
#include <QTest>
#include <QTimer>
#include <QUndoStack>

using namespace Qt::StringLiterals;

namespace {
QImage testFrame()
{
    QImage frame(640, 360, QImage::Format_RGB32);
    for (int y = 0; y < frame.height(); ++y) {
        auto *line = reinterpret_cast<QRgb *>(frame.scanLine(y));
        for (int x = 0; x < frame.width(); ++x) {
            line[x] = QColor::fromHsv(x * 360 / frame.width(), 210, 80 + y * 175 / frame.height()).rgb();
        }
    }
    return frame;
}

void checkPanel(QuickPanel *panel, QQuickWindow *window)
{
    REQUIRE(qobject_cast<QQuickItem *>(panel->parent()));
    REQUIRE(panel->rootObject());
    REQUIRE(panel->ownerWindow() == window);
    REQUIRE(panel->rootObject()->size() == panel->rootObject()->parentItem()->size());
}

void checkMotionTabs(WunjoDoc &document, QQuickWindow *owner)
{
    QJsonObject files{{u"Scene.jsx"_s, u"export default () => <g/>"_s}};
    for (int i = 1; i < 100; ++i) {
        files.insert(u"layer%1/Caption.jsx"_s.arg(i), u"// caption"_s);
    }
    QJsonObject scenes;
    const auto id = MotionFiles::addScene(scenes, u"Titles"_s, files);
    auto scene = scenes.value(id).toObject();
    const auto missing = QUuid::createUuid().toString();
    const QJsonObject links{{u"poster"_s, QJsonObject{{u"uuid"_s, missing}, {u"kind"_s, u"image"_s}, {u"name"_s, u"Old.png"_s}}}};
    scene.insert(u"assets"_s, links);
    scenes.insert(id, scene);
    document.setDocumentProperty(u"motionSources"_s, QString::fromUtf8(QJsonDocument(scenes).toJson(QJsonDocument::Compact)));
    auto *workspace = MotionWorkspace::current();
    REQUIRE(workspace);
    QQuickItem host(owner->contentItem());
    host.setSize(owner->size());
    QVariantMap surfaces;
    for (const auto &name : {u"motion_scenes"_s, u"motion_files"_s, u"motion_preview"_s, u"motion_code"_s, u"motion_parameters"_s}) {
        auto *surface = new QQuickItem(&host);
        surface->setSize(QSizeF(340, 420));
        surfaces.insert(name, QVariant::fromValue(surface));
    }
    workspace->mount(&host, surfaces);
    const auto pending = workspace->pendingScenes();
    REQUIRE(pending.size() == 1);
    CHECK(pending.first().toMap().value(u"scene_id"_s).toString() == id);
    CHECK_FALSE(pending.first().toMap().value(u"duration"_s).toString().isEmpty());
    CHECK(workspace->dropScene(id, -1, 0).contains(u"error"_s));
    CHECK(workspace->request({{u"action"_s, u"status"_s}}).isEmpty());
    {
        // Select the scene below without starting the external preview renderer.
        const QSignalBlocker block(workspace);
        workspace->show();
    }
    REQUIRE_FALSE(workspace->findChild<QQuickWindow *>());
    auto *view = workspace->findChild<QQuickItem *>(Qt::FindDirectChildrenOnly);
    REQUIRE(view);
    REQUIRE(view->window() == owner);
    for (const auto &name : surfaces.keys()) {
        auto *surface = surfaces.value(name).value<QQuickItem *>();
        CHECK_FALSE(surface->childItems().isEmpty());
    }
    const auto run = [view](const QString &script) {
        QQmlExpression expression(qmlContext(view), view, script);
        const auto result = expression.evaluate();
        INFO(expression.error().toString().toStdString());
        REQUIRE_FALSE(expression.hasError());
        return result.toBool();
    };
    QSignalSpy sceneSelected(workspace, &MotionWorkspace::sceneSelected);
    REQUIRE(run(u"refresh(); selectScene(scenes[0].scene_id); !dirty && editor.text.startsWith('export')"_s));
    REQUIRE(sceneSelected.size() == 1);
    CHECK(sceneSelected.first().first().toString() == id);
    auto *transport = view->findChild<QQuickItem *>(u"motionTransport"_s);
    auto *ruler = view->findChild<QQuickItem *>(u"motionRuler"_s);
    REQUIRE(transport);
    REQUIRE(ruler);
    REQUIRE(transport->findChild<QQuickItem *>(u"motionPlay"_s));
    REQUIRE(QTest::qWaitFor([&] { return transport->isVisible() && transport->width() > 0; }));
    CHECK(transport->parentItem() != ruler->parentItem());
    CHECK(transport->y() + transport->height() <= transport->parentItem()->height());
    CHECK(transport->mapToItem(ruler, QPointF(0, transport->height())).y() <= 0);
    REQUIRE(run(u"assets.length === 1 && assets[0].missing && assets[0].src === 'asset://poster'"_s));
    // The default 800x520 workspace leaves about 130 pixels below the Parameters title.
    auto *parameters = surfaces.value(u"motion_parameters"_s).value<QQuickItem *>();
    parameters->setSize(QSizeF(174, 130));
    for (const auto &name : {u"motionElement"_s, u"motionRender"_s, u"motionMenuButton"_s}) {
        auto *control = view->findChild<QQuickItem *>(name);
        REQUIRE(control);
        CHECK(QTest::qWaitFor([&] {
            const QRectF rect = control->mapRectToItem(parameters, control->boundingRect());
            return control->isVisible() && !rect.isEmpty() && parameters->boundingRect().contains(rect);
        }));
    }
    parameters->setSize(QSizeF(340, 420));
    REQUIRE(run(u"for (const path of files) load(path); tabs.length === 100"_s));
    auto *bar = view->findChild<QQuickItem *>(u"motionTabs"_s);
    REQUIRE(bar);
    REQUIRE(QTest::qWaitFor([&] { return bar->property("overflow").toBool(); }));
    REQUIRE(run(u"load('Scene.jsx'); editor.insert(0, '// main\\n'); load('layer1/Caption.jsx'); "
                u"editor.insert(0, '// layer\\n'); load('Scene.jsx'); modified.length === 2"_s));
    const auto click = [view](const QString &name) {
        auto *button = view->findChild<QQuickItem *>(name);
        REQUIRE(button);
        REQUIRE(button->isEnabled());
        REQUIRE(QMetaObject::invokeMethod(button, "click"));
    };
    REQUIRE(workspace->hasDraft());
    QQuickWindow detachedWindow;
    auto *code = surfaces.value(u"motion_code"_s).value<QQuickItem *>();
    code->setParentItem(detachedWindow.contentItem());
    QCoreApplication::processEvents();
    CHECK(bar->window() == &detachedWindow);
    CHECK(run(u"modified.length === 2 && editor.text.startsWith('// main')"_s));
    code->setParentItem(&host);
    CHECK(bar->window() == owner);
    host.setVisible(false);
    QCoreApplication::processEvents();
    host.setVisible(true);
    REQUIRE(run(u"modified.length === 2 && tabs.length === 100"_s));
    click(u"motionUndo"_s);
    REQUIRE(run(u"modified.length === 1 && editor.text.startsWith('export')"_s));
    click(u"motionRedo"_s);
    REQUIRE(run(u"modified.length === 2 && save() && !dirty"_s));
    REQUIRE(run(u"closeTab('Scene.jsx'); load('Scene.jsx'); !editor.canUndo && editor.text.startsWith('// main')"_s));
    const auto saved = MotionFiles::decodeScenes(document.getDocumentProperty(u"motionSources"_s));
    const auto sources = saved.value(id).toObject().value(u"files"_s).toObject();
    CHECK(sources.value(u"layer1/Caption.jsx"_s).toString().startsWith(u"// layer"));
    CHECK(saved.value(id).toObject().value(u"assets"_s).toObject() == links);
    const auto copy = workspace->request({{u"action"_s, u"duplicate"_s}, {u"scene_id"_s, id}}).value(u"scene_id"_s).toString();
    REQUIRE(MotionFiles::validId(copy));
    // An external scene creation schedules a preview after the turn finishes.
    CHECK(view->property("requestedScene").toString() == copy);
    const auto detached = workspace->request({{u"action"_s, u"detach_asset"_s}, {u"scene_id"_s, copy},
                                              {u"alias"_s, u"poster"_s}, {u"expected_uuid"_s, missing}});
    CHECK(detached.value(u"removed"_s).toString() == u"poster"_s);
    CHECK(run(u"refreshAssets(); assets.length === 1"_s));
    REQUIRE(workspace->pendingScenes().size() == 2);
    REQUIRE(run(u"load('Scene.jsx'); editor.insert(0, '// project save\\n'); dirty"_s));
    REQUIRE(workspace->previewFromBin(copy));
    CHECK(view->property("sceneId").toString() == id);
    CHECK(workspace->hasDraft());
    host.setVisible(false);
    CHECK_FALSE(workspace->previewFromBin(copy));
    // No timeline instance exists. Switching layouts should leave a draft alone.
    QSignalSpy updates(workspace, &MotionWorkspace::timelineUpdateChanged);
    workspace->setEditing(true);
    QTest::qWait(300);
    CHECK(updates.isEmpty());
    CHECK(workspace->hasDraft());
    REQUIRE(workspace->saveDraft());
    CHECK_FALSE(workspace->hasDraft());
    delete workspace;
}

void checkMotionUpdateDialog(QQuickWindow *window)
{
    auto *dialog = window->findChild<QObject *>(u"motionUpdate"_s);
    REQUIRE(dialog);
    REQUIRE_FALSE(dialog->property("visible").toBool());
    CHECK_FALSE(dialog->property("modal").toBool());
    auto *percent = dialog->findChild<QQuickItem *>(u"motionRenderPercent"_s);
    auto *progress = dialog->findChild<QQuickItem *>(u"motionRenderProgress"_s);
    auto *hide = dialog->findChild<QQuickItem *>(u"hideMotionProgress"_s);
    REQUIRE(percent);
    REQUIRE(progress);
    REQUIRE(hide);
    const auto show = [&](const QString &phase, int value = 0) {
        const QVariantMap job{{u"phase"_s, phase}, {u"name"_s, u"Caption"_s}, {u"progress"_s, value},
                              {u"error"_s, phase == u"failed" ? u"Invalid JSX"_s : QString()}};
        window->setProperty("motion", QVariantMap{{u"timelineUpdate"_s, job}});
    };
    const auto visible = [&] { return dialog->property("visible").toBool(); };
    show(u"waiting"_s);
    REQUIRE(QTest::qWaitFor(visible));
    CHECK(progress->property("indeterminate").toBool());
    CHECK_FALSE(percent->isVisible());
    show(u"rendering"_s, 42);
    REQUIRE(QTest::qWaitFor([&] { return percent->isVisible(); }));
    CHECK(percent->property("text").toString() == u"42%"_s);
    CHECK_FALSE(progress->property("indeterminate").toBool());
    CHECK(progress->property("value").toInt() == 42);
    REQUIRE(QMetaObject::invokeMethod(hide, "click"));
    REQUIRE(QTest::qWaitFor([&] { return !visible(); }));
    show(u"rendering"_s, 78);
    show(u"applying"_s, 99);
    CHECK_FALSE(visible());
    show(u"failed"_s);
    REQUIRE(QTest::qWaitFor(visible));
    CHECK(dialog->property("error").toString() == u"Invalid JSX"_s);
    CHECK_FALSE(progress->isVisible());
    window->setProperty("motion", QVariant());
    REQUIRE(QTest::qWaitFor([&] { return !visible(); }));
    show(u"rendering"_s);
    REQUIRE(QTest::qWaitFor(visible));
    show(u"applying"_s, 99);
    CHECK(progress->property("indeterminate").toBool());
    CHECK_FALSE(percent->isVisible());
    show({});
    REQUIRE(QTest::qWaitFor([&] { return !visible(); }));
    window->setProperty("motion", QVariant());
}

// Repeater delegates belong to the visual tree, outside QObject::findChild.
QQuickItem *visualItem(QQuickItem *parent, const QString &name)
{
    for (auto *child : parent->childItems()) {
        if (child->objectName() == name) {
            return child;
        }
        if (auto *item = visualItem(child, name)) {
            return item;
        }
    }
    return nullptr;
}

void checkMotionPlayer(QQuickWindow *window)
{
    ClipDuration format(pCore->timecode());
    QQmlComponent component(Core::sharedQmlEngine());
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        MotionBinPreview {
            width: 335
            height: 302
            scene: ({scene_id: "first", fps: 25, frame_count: 100})
            motion: QtObject {
                property int start: -1
                property int stops: 0
                property bool singleFrame: false
                signal playbackFrame(int index, url image)
                signal playbackEnded(string error)
                signal playbackInterrupted()
                signal filesChanged(string id)
                function startPlayback(id, frame, still) { start = frame; singleFrame = still; return "" }
                function stopPlayback() { ++stops }
            }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    const QVariantMap toolbar{{u"timecode"_s, QVariant::fromValue(&format)}};
    const QVariantMap monitor{{u"clipMonitor"_s, true}, {u"clipToolbar"_s, toolbar}};
    std::unique_ptr<QQuickItem> player(qobject_cast<QQuickItem *>(component.createWithInitialProperties({{u"monitor"_s, monitor}})));
    REQUIRE(player);
    player->setParentItem(window->contentItem());
    auto *motion = player->property("motion").value<QObject *>();
    auto *play = visualItem(player.get(), u"motionBinPlay"_s);
    auto *previous = visualItem(player.get(), u"motionBinPrevious"_s);
    auto *next = visualItem(player.get(), u"motionBinNext"_s);
    auto *controls = player->findChild<QQuickItem *>(u"motionBinControls"_s);
    REQUIRE(motion);
    REQUIRE(play);
    REQUIRE(previous);
    REQUIRE(next);
    REQUIRE(controls);
    REQUIRE(QTest::qWaitFor([&] { return controls->width() == 335 && controls->property("stacked").toBool(); }));
    auto *field = controls->property("timeField").value<QQuickItem *>();
    REQUIRE(field);
    CHECK(field->property("text").toString() == format.formatFrame(0, 0));
    CHECK(controls->property("duration").toInt() == 100);
    CHECK_FALSE(previous->isEnabled());
    REQUIRE(QMetaObject::invokeMethod(play, "click"));
    CHECK(player->property("playing").toBool());
    CHECK(motion->property("start").toInt() == 0);
    player->setProperty("frame", 32);
    REQUIRE(QMetaObject::invokeMethod(play, "click"));
    CHECK_FALSE(player->property("playing").toBool());
    REQUIRE(QMetaObject::invokeMethod(play, "click"));
    CHECK(motion->property("start").toInt() == 32);
    player->setVisible(false);
    CHECK(motion->property("stops").toInt() == 2);
    CHECK_FALSE(player->property("playing").toBool());
    player->setVisible(true);
    REQUIRE(QMetaObject::invokeMethod(next, "click"));
    REQUIRE(QMetaObject::invokeMethod(next, "click"));
    REQUIRE(QTest::qWaitFor([&] { return motion->property("start").toInt() == 2; }));
    CHECK(motion->property("singleFrame").toBool());
    CHECK(field->property("text").toString() == format.formatFrame(2, 0));
    REQUIRE(QMetaObject::invokeMethod(previous, "click"));
    REQUIRE(QTest::qWaitFor([&] { return motion->property("start").toInt() == 1; }));
    REQUIRE(QMetaObject::invokeMethod(field, "frameEdited", Q_ARG(int, 99)));
    REQUIRE(QTest::qWaitFor([&] { return motion->property("start").toInt() == 99; }));
    CHECK_FALSE(next->isEnabled());
    REQUIRE(QMetaObject::invokeMethod(play, "click"));
    CHECK(motion->property("start").toInt() == 0);
    CHECK_FALSE(motion->property("singleFrame").toBool());
    player->setWidth(510);
    REQUIRE(QTest::qWaitFor([&] { return !controls->property("stacked").toBool(); }));
    CHECK(player->property("playing").toBool());
    player->setVisible(false);
}

void checkBinPreview(QQuickWindow *window, QQuickItem *bin)
{
    // A project can restore a tab group without selecting a named layout.
    QQmlComponent component(Core::sharedQmlEngine());
    component.setData(R"(
        import QtQuick
        Item {
            property bool binActive: true
            Item {
                objectName: "sourceMonitor"
                property bool embedded: false
                property bool clipMonitor: true
                property bool stillImage: false
                property bool allowZoom: true
                property QtObject sourceProxy: QtObject {
                    property int clipId: -1
                    property string clipName: "Preview.mp4"
                }
            }
        }
    )", QUrl());
    std::unique_ptr<QQuickItem> group(qobject_cast<QQuickItem *>(component.create()));
    REQUIRE(group);
    auto *monitor = group->findChild<QQuickItem *>(u"sourceMonitor"_s);
    auto *preview = bin->findChild<QQuickItem *>(u"binPreview"_s);
    REQUIRE(monitor);
    REQUIRE(preview);
    auto *proxy = monitor->property("sourceProxy").value<QObject *>();
    REQUIRE(proxy);
    REQUIRE(window->setProperty("binGroup", QVariant::fromValue(group.get())));
    REQUIRE(bin->setProperty("monitor", QVariant::fromValue(monitor)));
    CHECK(bin->property("combined").toBool());
    CHECK_FALSE(preview->isVisible());
    proxy->setProperty("clipId", 3);
    CHECK(preview->isVisible());
    CHECK(monitor->property("embedded").toBool());
    CHECK(preview->isAncestorOf(monitor));
    {
        SceneWorkspace scenes(QDir::tempPath(), {}, 25);
        REQUIRE(bin->setProperty("scenes", QVariant::fromValue(&scenes)));
        auto *sources = bin->findChild<QQuickItem *>(u"sceneSources"_s);
        auto *media = bin->findChild<QQuickItem *>(u"binViewport"_s);
        auto *tab = bin->findChild<QQuickItem *>(u"bin3dTab"_s);
        REQUIRE(sources);
        REQUIRE(media);
        REQUIRE(tab);
        REQUIRE(QMetaObject::invokeMethod(tab, "click"));
        CHECK(sources->isVisible());
        CHECK_FALSE(media->isVisible());
        CHECK_FALSE(preview->isVisible());
        CHECK_FALSE(monitor->property("embedded").toBool());
        Q_EMIT scenes.fileReady(u"take.mp4"_s);
        CHECK_FALSE(sources->isVisible());
        CHECK(media->isVisible());
        CHECK(preview->isAncestorOf(monitor));
        REQUIRE(bin->setProperty("sceneMode", true));
        CHECK(sources->isVisible());
        REQUIRE(bin->setProperty("sceneMode", false));
        REQUIRE(bin->setProperty("scenes", QVariant()));
    }
    group->setProperty("binActive", false);
    CHECK_FALSE(preview->isVisible());
    CHECK(monitor->parentItem() == group.get());
    group->setProperty("binActive", true);
    CHECK(preview->isAncestorOf(monitor));
    auto *entries = bin->property("entries").value<ProjectBinViewModel *>();
    REQUIRE(entries);
    const int rows = entries->rowCount();
    const auto thumbnail = QUrl(u"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='9'/%3E"_s);
    QVariantMap scene{{u"scene_id"_s, u"test-scene"_s}, {u"name"_s, u"Opening"_s}, {u"thumbnail"_s, thumbnail}};
    entries->setMotionSources({scene});
    REQUIRE(entries->rowCount() == rows + 1);
    REQUIRE(entries->motionId(rows) == u"test-scene"_s);
    QSignalSpy requested(entries, &ProjectBinViewModel::motionPreviewRequested);
    entries->selectScene(u"test-scene"_s, {});
    CHECK(requested.isEmpty());
    entries->select(rows, Qt::NoModifier);
    REQUIRE(requested.size() == 1);
    CHECK(requested.first().first().toString() == u"test-scene"_s);
    CHECK(entries->currentRow() == rows);
    CHECK(bin->property("motionSelected").toBool());
    CHECK_FALSE(preview->isAncestorOf(monitor));
    auto *still = bin->findChild<QQuickItem *>(u"motionBinPreview"_s);
    REQUIRE(still);
    CHECK(still->property("source").toUrl() == thumbnail);
    REQUIRE(visualItem(bin, u"motionBinPlay"_s));
    auto *seek = bin->findChild<QQuickItem *>(u"motionBinSeek"_s);
    REQUIRE(seek);
    QSignalSpy reset(entries, &QAbstractItemModel::modelReset);
    scene.insert(u"duration"_s, u"00:00:03:00"_s);
    scene.insert(u"frame_count"_s, 75);
    entries->setMotionSources({scene});
    CHECK(seek->property("to").toInt() == 74);
    CHECK(reset.isEmpty());
    CHECK(entries->currentRow() == rows);
    entries->setMotionSources({});
    CHECK_FALSE(bin->property("motionSelected").toBool());
    CHECK(preview->isAncestorOf(monitor));
    proxy->setProperty("clipId", -1);
    CHECK_FALSE(preview->isVisible());
    CHECK(monitor->parentItem() == group.get());
    bin->setProperty("monitor", QVariant());
    window->setProperty("binGroup", QVariant::fromValue<QQuickItem *>(nullptr));
}

void checkEscapePriority(QQuickWindow *window, QQuickItem *panel)
{
    QSignalSpy escape(window, SIGNAL(escapePressed()));
    REQUIRE(escape.isValid());
    MenuModel menu;
    menu.addAction(u"Settings"_s);
    QPointer<QQuickItem> slider;
    QuickMenu presenter(&menu, [&](QQuickItem *slot) {
        QQmlComponent component(Core::sharedQmlEngine());
        component.setData("import QtQuick.Controls\nSlider { width: 150 }", QUrl());
        slider = qobject_cast<QQuickItem *>(component.create());
        REQUIRE(slider);
        slider->setParent(slot);
        slider->setParentItem(slot);
    });
    QuickMenu::popup(&menu, panel, panel->mapToGlobal({10, 10}));
    auto *popup = panel->findChild<QObject *>(u"commandMenu"_s);
    REQUIRE(popup);
    REQUIRE(QTest::qWaitFor([popup] { return popup->property("opened").toBool(); }));
    REQUIRE(slider);
    REQUIRE(slider->window());
    slider->forceActiveFocus();
    REQUIRE(QTest::qWaitFor([&] { return slider && slider->hasActiveFocus(); }));
    QTest::keyClick(slider->window(), Qt::Key_Escape);
    REQUIRE(QTest::qWaitFor([&] { return !slider; }));
    CHECK(escape.isEmpty());
    REQUIRE(QTest::qWaitForWindowActive(window));

    panel->forceActiveFocus();
    QTest::keyClick(window, Qt::Key_Escape);
    CHECK(escape.count() == 1);
}

void checkBinDrop(ProjectBinView *view, const QPoint &local, const QModelIndex &destination)
{
    auto *item = view->rootObject();
    auto *window = item->window();
    const auto point = item->mapToScene(local).toPoint();
    QSignalSpy imported(pCore->projectItemModel().get(), &ProjectItemModel::urlsDropped);
    QMimeData files;
    files.setUrls({QUrl::fromLocalFile(u"/tmp/Second clip.mp4"_s), QUrl::fromLocalFile(u"/tmp/Первый кадр.png"_s)});
    const auto actions = Qt::CopyAction | Qt::MoveAction;
    QDragEnterEvent enter(point, actions, &files, Qt::LeftButton, Qt::ShiftModifier);
    QCoreApplication::sendEvent(window, &enter);
    REQUIRE(enter.isAccepted());
    QDragMoveEvent move(point, actions, &files, Qt::LeftButton, Qt::ShiftModifier);
    QCoreApplication::sendEvent(window, &move);
    REQUIRE(move.isAccepted());
    CHECK(item->property("dropRow").toInt() >= -1);
    QDropEvent drop(point, actions, &files, Qt::LeftButton, Qt::ShiftModifier);
    QCoreApplication::sendEvent(window, &drop);
    REQUIRE(drop.isAccepted());
    CHECK(drop.dropAction() == Qt::CopyAction);
    CHECK(item->property("dropRow").toInt() == -2);
    REQUIRE(imported.size() == 1);
    CHECK(imported.front().at(0).value<QList<QUrl>>() == files.urls());
    CHECK(imported.front().at(1).toModelIndex() == destination);

    QDragEnterEvent again(point, actions, &files, Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(window, &again);
    REQUIRE(again.isAccepted());
    QDragLeaveEvent leave;
    QCoreApplication::sendEvent(window, &leave);
    CHECK(item->property("dropRow").toInt() == -2);
    CHECK(imported.size() == 1);

    QDragEnterEvent moveOnly(point, Qt::MoveAction, &files, Qt::LeftButton, Qt::ShiftModifier);
    QCoreApplication::sendEvent(window, &moveOnly);
    CHECK(item->property("dropRow").toInt() == -2);
    QDropEvent refused(point, Qt::MoveAction, &files, Qt::LeftButton, Qt::ShiftModifier);
    QCoreApplication::sendEvent(window, &refused);
    CHECK_FALSE(refused.isAccepted());
    CHECK(imported.size() == 1);
}

void checkBin(ProjectBinPanel *bin, ProjectSortProxyModel &proxy)
{
    auto model = pCore->projectItemModel();
    Fun undo = [] { return true; };
    Fun redo = undo;
    QString folder;
    QString child;
    QString audio;
    REQUIRE(model->requestAddFolder(folder, u"Footage"_s, u"-1"_s, undo, redo));
    REQUIRE(model->requestAddFolder(child, u"Interviews"_s, folder, undo, redo));
    REQUIRE(model->requestAddFolder(audio, u"Audio"_s, u"-1"_s, undo, redo));
    proxy.setSourceModel(model.get());

    auto *sceneSources = bin->rootObject()->findChild<QQuickItem *>(u"sceneSources"_s);
    REQUIRE(sceneSources);
    auto *tree = bin->replaceView(false);
    CHECK_FALSE(sceneSources->property("tiles").toBool());
    tree->setIconSize({96, 54});
    tree->setProjectModel(&proxy);
    REQUIRE(tree->rootObject());
    auto *entries = tree->findChild<ProjectBinViewModel *>();
    REQUIRE(entries);
    bin->controls()->setSearchText(u"Interviews"_s);
    REQUIRE(entries->rowCount() == 2);
    REQUIRE(entries->modelIndex(1).data().toString() == u"Interviews"_s);
    const auto childIndex = entries->modelIndex(1);
    REQUIRE(QTest::qWaitFor([&] { return !tree->visualRect(childIndex).isEmpty(); }));
    checkBinDrop(tree, tree->visualRect(childIndex).center(), proxy.mapToSource(childIndex));
    const auto point = tree->rootObject()->mapToScene(tree->visualRect(childIndex).center());
    QTest::mouseClick(tree->rootObject()->window(), Qt::LeftButton, Qt::NoModifier, point.toPoint());
    REQUIRE(proxy.selectionModel()->isSelected(childIndex));
    bin->controls()->setSearchText({});
    REQUIRE(entries->rowCount() >= 3);
    entries->sortBy(ProjectBinViewModel::Name);
    REQUIRE(proxy.sortOrder() == Qt::AscendingOrder);
    entries->sortBy(ProjectBinViewModel::Name);
    REQUIRE(proxy.sortOrder() == Qt::DescendingOrder);

    auto *header = tree->header();
    header->restore(QByteArray::fromHex("000000ff00000000"), 160, 16);
    REQUIRE(header->isVisible(ProjectBinViewModel::Name));
    REQUIRE(header->width(ProjectBinViewModel::Name) == 255);
    REQUIRE_FALSE(header->isVisible(ProjectBinViewModel::Date));
    REQUIRE(header->width(ProjectBinViewModel::Rating) == 64);

    const QByteArray saved = R"({"0":{"width":273,"visible":false},"1":{"width":143,"visible":false},"2":{"visible":true}})";
    header->restore(saved, 96, 14);
    REQUIRE(header->isVisible(ProjectBinViewModel::Name));
    REQUIRE(header->width(0) == 273);
    REQUIRE_FALSE(header->isVisible(1));
    REQUIRE(header->isVisible(2));
    header->setVisible(1, true);
    REQUIRE(header->width(1) == 143);
    entries->resizeColumn(1, 157);
    header->setVisible(2, false);
    const auto columns = header->save();
    QPointer<QQuickItem> previous = tree->rootObject();
    auto *grid = bin->replaceView(true);
    REQUIRE_FALSE(previous);
    grid->setIconSize({96, 54});
    grid->setProjectModel(&proxy);
    REQUIRE(grid->rootObject());
    CHECK(sceneSources->property("tiles").toBool());
    CHECK(sceneSources->property("thumbnailHeight").toInt() == 54);
    const auto first = grid->findChild<ProjectBinViewModel *>()->modelIndex(0);
    REQUIRE(QTest::qWaitFor([&] { return !grid->visualRect(first).isEmpty(); }));
    const QRect cell = grid->visualRect(first);
    const QPoint gap(cell.left() + 1, cell.center().y());
    REQUIRE(grid->inViewport(gap));
    REQUIRE_FALSE(grid->indexAt(gap).isValid());
    REQUIRE(grid->indexAt(cell.center()) == first);
    checkBinDrop(grid, cell.center(), proxy.mapToSource(first));
    checkBinDrop(grid, gap, {});
    QSignalSpy clicks(grid, &ProjectBinView::itemClicked);
    const auto pointer = [grid](QEvent::Type type, QPoint pos) {
        const QPointF scene = grid->rootObject()->mapToScene(pos);
        QMouseEvent event(type, scene, grid->rootObject()->mapToGlobal(pos), Qt::LeftButton,
                          type == QEvent::MouseButtonPress ? Qt::LeftButton : Qt::NoButton, Qt::NoModifier);
        grid->forwardEvent(&event);
    };
    pointer(QEvent::MouseButtonPress, gap);
    pointer(QEvent::MouseButtonRelease, gap);
    pointer(QEvent::MouseButtonPress, cell.center());
    pointer(QEvent::MouseButtonRelease, gap);
    REQUIRE(clicks.isEmpty());
    pointer(QEvent::MouseButtonPress, cell.center());
    pointer(QEvent::MouseButtonRelease, cell.center());
    REQUIRE(clicks.size() == 1);
    auto *view = grid->rootObject();
    QTest::mouseClick(view->window(), Qt::LeftButton, Qt::NoModifier, view->mapToScene(cell.center()).toPoint());
    REQUIRE(proxy.selectionModel()->isSelected(first));
    pointer(QEvent::MouseButtonPress, gap);
    pointer(QEvent::MouseButtonRelease, gap);
    CHECK_FALSE(proxy.selectionModel()->hasSelection());
    CHECK(clicks.size() == 1);
    // A project can already contain folders while the import hint is shown.
    grid->setHasMedia(false);
    auto *hint = view->findChild<QQuickItem *>(u"binImportHint"_s);
    REQUIRE(hint);
    grid->setIconSize({174, 98});
    view->setSize({230, 550});
    REQUIRE(QTest::qWaitFor([&] { return hint->isVisible() && hint->y() > grid->visualRect(first).bottom(); }));
    const auto tileSize = grid->visualRect(first).size();
    view->setSize({368, 110});
    REQUIRE(QTest::qWaitFor([&] { return !hint->isVisible(); }));
    CHECK(grid->visualRect(first).size() == tileSize);
    view->setSize({368, 550});
    REQUIRE(QTest::qWaitFor([&] { return hint->isVisible(); }));
    grid->setHasMedia(true);
    CHECK_FALSE(hint->isVisible());
    entries = grid->findChild<ProjectBinViewModel *>();
    REQUIRE(entries);
    const int nativeRows = entries->rowCount();
    entries->setMotionSources({QVariantMap{{u"scene_id"_s, u"motion-grid"_s}, {u"name"_s, u"Titles"_s}}});
    REQUIRE(entries->rowCount() == nativeRows + 1);
    CHECK(entries->motionId(nativeRows) == u"motion-grid"_s);
    CHECK_FALSE(entries->modelIndex(nativeRows).isValid());
    bin->controls()->setSearchText(u"titles"_s);
    REQUIRE(entries->rowCount() == 1);
    CHECK(entries->motionId(0) == u"motion-grid"_s);
    bin->controls()->setMediaType(ProjectBinControls::Audio);
    CHECK_FALSE(entries->hasMotion());
    const int folders = entries->rowCount();
    bin->controls()->setMediaType(ProjectBinControls::Video);
    CHECK(entries->rowCount() == folders + 1);
    CHECK(entries->hasMotion());
    bin->controls()->setMediaType(ProjectBinControls::All);
    bin->controls()->setSearchText({});
    grid->setRootIndex(entries->modelIndex(0));
    CHECK_FALSE(entries->hasMotion());
    grid->setRootIndex({});
    CHECK(entries->hasMotion());
    entries->setMotionSources({});
    tree = bin->replaceView(false);
    CHECK_FALSE(sceneSources->property("tiles").toBool());
    tree->setIconSize({96, 54});
    tree->setProjectModel(&proxy);
    tree->header()->restore(columns, 96, 14);
    REQUIRE(tree->header()->save() == columns);
    REQUIRE(tree->header()->width(1) == 157);
    REQUIRE(tree->header()->isVisible(1));
    REQUIRE_FALSE(tree->header()->isVisible(2));
    tree->expandAll();
    tree->header()->setSort(0, Qt::AscendingOrder);
}

void checkBrowser(MediaBrowser *browser, const QString &path)
{
    REQUIRE(QDir(path).mkdir(u"Clips"_s));
    browser->navigate(path);
    REQUIRE(browser->url() == QUrl::fromLocalFile(path));
    const auto clips = QDir(path).filePath(u"Clips"_s);
    browser->navigate(clips);
    REQUIRE(browser->url() == QUrl::fromLocalFile(clips));
    // Let the previous floating window and popup finish deactivating before sending Alt shortcuts.
    REQUIRE(QTest::qWaitFor([browser] { return !browser->state().value(u"loading"_s).toBool(); }));
    auto *panel = browser->rootObject();
    panel->window()->requestActivate();
    REQUIRE(QTest::qWaitForWindowFocused(panel->window()));
    REQUIRE(QTest::qWaitFor([panel] { return panel->isVisible() && panel->window() && panel->window()->isActive(); }));
    panel->forceActiveFocus();
    REQUIRE(QTest::qWaitFor([panel] { return panel->hasActiveFocus(); }));
    const auto navigate = [panel, browser](Qt::Key key, const QString &destination) {
        REQUIRE(panel->hasActiveFocus());
        QTest::keyClick(panel->window(), key, Qt::AltModifier);
        REQUIRE(browser->url().toLocalFile() == destination);
    };
    navigate(Qt::Key_Left, path);
    navigate(Qt::Key_Right, clips);
    navigate(Qt::Key_Up, path);
}

LibraryWidget *createLibrary(QQuickItem *parent, const QString &path)
{
    const bool useDefault = WunjoSettings::librarytodefaultfolder();
    const QString previous = WunjoSettings::libraryfolder();
    WunjoSettings::setLibrarytodefaultfolder(false);
    WunjoSettings::setLibraryfolder(path);
    auto *library = new LibraryWidget(pCore->projectManager(), parent);
    WunjoSettings::setLibraryfolder(previous);
    WunjoSettings::setLibrarytodefaultfolder(useDefault);
    return library;
}

void checkLibrary(LibraryWidget *library, const QDir &folder, const QString &source)
{
    REQUIRE(library->state().value(u"available"_s).toBool());
    library->createFolder(u"Clips"_s);
    REQUIRE(QTest::qWaitFor([&] { return library->entries()->rowCount() == 1; }));
    library->select(0);
    library->renameItem(u"Interviews"_s);
    REQUIRE(QTest::qWaitFor([&] { return library->state().value(u"selectionName"_s) == u"Interviews"_s; }));
    REQUIRE(folder.exists(u"Interviews"_s));
    QSignalSpy added(library, &LibraryWidget::addProjectClips);
    library->addToProject();
    REQUIRE(added.size() == 1);
    REQUIRE(added.first().first().value<QList<QUrl>>() == QList<QUrl>{QUrl::fromLocalFile(folder.filePath(u"Interviews"_s))});

    QImage frame = testFrame();
    REQUIRE(frame.save(source));
    QMimeData data;
    data.setUrls({QUrl::fromLocalFile(source)});
    auto *item = library->rootObject();
    REQUIRE(library->dragSource() == item);
    const auto point = item->mapToScene(item->boundingRect().center()).toPoint();
    const auto actions = Qt::CopyAction | Qt::MoveAction;
    QDragEnterEvent enter(point, actions, &data, Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(item->window(), &enter);
    REQUIRE(enter.isAccepted());
    QDragMoveEvent move(point, actions, &data, Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(item->window(), &move);
    REQUIRE(move.isAccepted());
    REQUIRE(item->property("dropRow").toInt() == -1);
    QDropEvent drop(point, actions, &data, Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(item->window(), &drop);
    REQUIRE(drop.isAccepted());
    REQUIRE(drop.dropAction() == Qt::CopyAction);
    REQUIRE(item->property("dropRow").toInt() == -2);
    REQUIRE(QTest::qWaitFor([&] { return library->entries()->rowCount() == 2 && library->state().value(u"progress"_s).toInt() < 0; }));
    REQUIRE(QFileInfo::exists(source));
    REQUIRE(QImage(folder.filePath(QFileInfo(source).fileName())) == frame);
}

void checkMarkers(GuidesList *guides, QAction &lock)
{
    REQUIRE(guides->entries()->rowCount() == 3);
    guides->toggleLock();
    REQUIRE(lock.isChecked());
    REQUIRE(guides->state().value(u"locked"_s).toBool());
    lock.setChecked(false);
    REQUIRE_FALSE(guides->state().value(u"locked"_s).toBool());
    auto *item = guides->rootObject();
    REQUIRE(QMetaObject::invokeMethod(item, "focusList"));
    REQUIRE(guides->hasListFocus());
    QTest::keyClick(item->window(), Qt::Key_F, Qt::ControlModifier);
    REQUIRE(item->property("searchHasFocus").toBool());
    guides->filterView(u"Interview"_s);
    REQUIRE(guides->entries()->rowCount() == 1);
    guides->selectAll();
    REQUIRE(guides->state().value(u"selected"_s).toList().size() == 1);
}

void checkFloatingMarkerDialogs(GuidesList *guides)
{
    REQUIRE(guides->entries()->rowCount() == 1);
    bool owned = false;
    QTimer closer;
    QObject::connect(&closer, &QTimer::timeout, [&] {
        if (auto *dialog = QGuiApplication::modalWindow()) {
            owned = dialog->transientParent() == guides->ownerWindow() && dialog->modality() == Qt::WindowModal;
            dialog->close();
        }
    });
    closer.start(30);
    guides->editRow(0);
    REQUIRE(owned);
    owned = false;
    const auto format = WunjoSettings::exportGuidesFormat();
    guides->saveGuides();
    WunjoSettings::setExportGuidesFormat(format);
    REQUIRE(owned);
}

void checkSpeech(TextBasedEdit *speech)
{
    const auto model = pCore->projectItemModel();
    const auto id = WunjoTests::createProducerWithSound(pCore->getProjectProfile(), model, 240);
    const auto clip = model->getClipByBinID(id);
    REQUIRE(clip);
    clip->setName(u"Morning interview"_s);
    clip->setProducerProperty(u"wunjo:speech"_s,
                              u"<p><a href='#0.1:0.6'>Morning</a> <a href='#0.7:1.5'>light</a> on the lake.</p>"
                              u"<p><a href='#2.1:2.6'>Morning</a> in the mountains.</p>"_s);
    speech->openClip(clip);
    auto *item = speech->rootObject();
    REQUIRE(item->property("hasTranscript").toBool());
    REQUIRE(speech->paragraphs().size() == 2);
    item->forceActiveFocus();
    QTest::keyClick(item->window(), Qt::Key_F, Qt::ControlModifier);
    REQUIRE(item->property("searchOpen").toBool());
    REQUIRE(speech->findText(u"morning"_s, false, true));
    REQUIRE(item->property("selectionStart").toInt() == 0);
    REQUIRE(speech->findText(u"Morning"_s, false, false));
    REQUIRE(item->property("selectionStart").toInt() > 0);
    REQUIRE(speech->findText(u"MORNING"_s, true, false));
    REQUIRE(item->property("selectionStart").toInt() == 0);
    REQUIRE_FALSE(speech->findText(u"sunset"_s, false, false));
    speech->openClip(nullptr);
    REQUIRE_FALSE(item->property("hasTranscript").toBool());
    REQUIRE_FALSE(item->property("hasSelection").toBool());
    speech->openClip(clip);
    REQUIRE(speech->findText(u"light"_s, false, false));
    auto *confirmation = item->findChild<QObject *>(u"replacePlaylist"_s);
    REQUIRE(confirmation);
    REQUIRE(QMetaObject::invokeMethod(confirmation, "open"));
    REQUIRE(QTest::qWaitFor([&] { return confirmation->property("opened").toBool(); }));
    REQUIRE(confirmation->property("contentHeight").toReal() > 0);
    REQUIRE(QMetaObject::invokeMethod(confirmation, "reject"));
    REQUIRE(QTest::qWaitFor([&] { return !confirmation->property("visible").toBool(); }));
}

void installTestProvider(const QString &response)
{
    const auto path = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + u"/resourceproviders"_s;
    REQUIRE(QDir().mkpath(path));
    QTemporaryFile provider(path + u"/workspace-XXXXXX.json"_s);
    REQUIRE(provider.open());
    const auto json = R"({
        "name":"Studio footage", "integration":"buildin", "type":"video", "homepage":"https://example.invalid",
        "api":{"root":"%1","search":{"perPage":2,"req":{"method":"GET"},
            "res":{"format":"json","list":"items","resultCount":"total","id":"id","name":"title",
                   "author":"author","previewUrl":"preview","licenseUrl":"license",
                   "downloadUrls":{"key":"versions","url":"file","name":"label"}}}}
    })"_L1;
    REQUIRE(provider.write(QString(json).arg(QUrl::fromLocalFile(response).toString(QUrl::FullyEncoded)).toUtf8()) > 0);
    provider.close();
    REQUIRE(QFileInfo::exists(provider.fileName()));
    ProvidersRepository::get()->refresh();
}

void checkResources(ResourceWidget *resources, const QString &response)
{
    const auto providers = resources->state().value(u"providers"_s).toStringList();
    INFO(providers.join(u", "_s).toStdString());
    const int index = providers.indexOf(u"Studio footage"_s);
    REQUIRE(index >= 0);
    resources->activateProvider(index);
    resources->started();
    resources->setQuery(u"mountains"_s);
    resources->setZoom(5);
    QFile file(response);
    REQUIRE(file.open(QIODevice::WriteOnly));
    REQUIRE(file.write(R"({"total":3,"items":[
        {"id":"1","title":"Mountain sunrise","author":"Studio","preview":"file:///sunrise.mp4",
         "versions":[{"file":"file:///preview.mp4","label":"Preview"},{"file":"file:///source.mp4","label":"Source"}],"license":"https://creativecommons.org/licenses/by/4.0/"},
        {"id":"2","title":"Lake in the mountains","author":"Studio","preview":"file:///lake.mp4"}]})") > 0);
    file.close();
    resources->submitSearch();
    REQUIRE(QTest::qWaitFor([&] { return !resources->state().value(u"searching"_s).toBool(); }));
    REQUIRE(resources->results()->rowCount() == 2);
    REQUIRE(resources->state().value(u"pageCount"_s).toInt() == 2);
    resources->select(0);
    REQUIRE(resources->state().value(u"canImport"_s).toBool());
    REQUIRE(resources->state().value(u"canPreview"_s).toBool());
    REQUIRE_FALSE(resources->state().value(u"license"_s).toString().isEmpty());
    QSignalSpy preview(resources, &ResourceWidget::previewClip);
    resources->previewSelected();
    REQUIRE(preview.size() == 1);
    REQUIRE(preview.first().first().toString() == u"file:///sunrise.mp4"_s);
    auto *root = resources->rootObject();
    root->window()->requestActivate();
    REQUIRE(QTest::qWaitForWindowFocused(root->window()));
    root->forceActiveFocus();
    REQUIRE(QTest::qWaitFor([root] { return root->hasActiveFocus(); }));
    auto *previewButton = root->findChild<QQuickItem *>(u"previewResource"_s);
    auto *importButton = root->findChild<QQuickItem *>(u"importResource"_s);
    REQUIRE(previewButton);
    REQUIRE(importButton);
    REQUIRE(QTest::qWaitFor([&] { return previewButton->isVisible() && importButton->width() > 0; }));
    for (auto *button : {previewButton, importButton}) {
        CHECK(button->width() >= button->property("captionWidth").toReal() - 1);
        auto *background = button->property("background").value<QQuickItem *>();
        REQUIRE(background);
        CHECK_FALSE(background->property("text").isValid());
    }
    CHECK(previewButton->x() + previewButton->width() <= importButton->x());
    QSignalSpy versions(resources, &ResourceWidget::versionRequested);
    resources->importSelected();
    REQUIRE(versions.size() == 1);
    REQUIRE(versions.first().first().toStringList().size() == 2);
    REQUIRE_FALSE(resources->state().value(u"canImport"_s).toBool());
    auto *dialog = qmlContext(root)->objectForName(u"versionDialog"_s);
    REQUIRE(dialog);
    REQUIRE(QTest::qWaitFor([dialog] { return dialog->property("opened").toBool(); }));
    REQUIRE(QTest::qWaitFor([dialog] { return dialog->property("activeFocus").toBool(); }));
    QTest::keyClick(root->window(), Qt::Key_Escape);
    REQUIRE(QTest::qWaitFor([&] { return resources->state().value(u"canImport"_s).toBool(); }));
    resources->goToPage(2);
    REQUIRE(QTest::qWaitFor([&] { return !resources->state().value(u"searching"_s).toBool(); }));
    REQUIRE(resources->state().value(u"page"_s).toInt() == 2);
    REQUIRE_FALSE(resources->state().value(u"canPreview"_s).toBool());
    resources->goToPage(1);
    REQUIRE(QTest::qWaitFor([&] { return resources->results()->rowCount() == 2; }));
    resources->select(0);
}

void clickControl(QuickPanel *panel, const QString &name)
{
    auto *button = panel->rootObject()->findChild<QQuickItem *>(name);
    REQUIRE(button);
    REQUIRE(button->isVisible());
    REQUIRE(QTest::qWaitForWindowFocused(button->window()));
    const auto position = button->mapToScene(button->boundingRect().center()).toPoint();
    QTest::mouseClick(button->window(), Qt::LeftButton, Qt::NoModifier, position);
}

void checkScreenGrab(QuickPanel *grab, QAction &record, QAction &configure)
{
    auto *item = grab->rootObject();
    const int captureType = WunjoSettings::grab_capture_type();
    const auto restore = qScopeGuard([&] { WunjoSettings::setGrab_capture_type(captureType); });
    WunjoSettings::setGrab_capture_type(1);
    REQUIRE_FALSE(item->property("fullScreen").toBool());
    WunjoSettings::setGrab_capture_type(0);
    REQUIRE(item->property("fullScreen").toBool());
    QSignalSpy selected(item, SIGNAL(selectScreen(int)));
    REQUIRE(item->property("screenCount").toInt() == QGuiApplication::screens().size());
    REQUIRE(item->setProperty("screenCount", 2));
    REQUIRE(item->setProperty("screenIndex", 1));
    REQUIRE(selected.size() == 1);
    REQUIRE(selected.last().first().toInt() == 1);
    REQUIRE(item->setProperty("screenCount", 1));
    REQUIRE(selected.size() == 2);
    REQUIRE(selected.last().first().toInt() == 0);
    QSignalSpy settings(&configure, &QAction::triggered);
    QTest::qWait(50);
    clickControl(grab, u"configure"_s);
    REQUIRE(settings.size() == 1);
    clickControl(grab, u"record"_s);
    REQUIRE(record.isChecked());
    clickControl(grab, u"record"_s);
    REQUIRE_FALSE(record.isChecked());
    record.setEnabled(false);
    clickControl(grab, u"record"_s);
    REQUIRE_FALSE(record.isChecked());
    record.setEnabled(true);
}

void checkMixer(MixerManager *mixer, const std::shared_ptr<TimelineItemModel> &timeline)
{
    int voice = -1;
    int music = -1;
    REQUIRE(timeline->requestTrackInsertion(-1, voice, u"Voice"_s, true));
    REQUIRE(timeline->requestTrackInsertion(-1, music, u"Music"_s, true));
    mixer->checkAudioLevelVersion();
    mixer->setModel(timeline);
    auto *item = mixer->rootObject();
    REQUIRE(item);
    const auto registerTracks = [&] {
        mixer->registerTrack(music, WunjoTests::getTrackById_const(timeline, music)->getTrackService(), u"A2"_s, u"Music"_s);
        mixer->registerTrack(voice, WunjoTests::getTrackById_const(timeline, voice)->getTrackService(), u"A1"_s, u"Voice"_s);
        REQUIRE(QTest::qWaitFor([&] { return item->property("tracks").toList().size() == 2; }));
    };
    registerTracks();
    auto tracks = item->property("tracks").toList();
    auto *first = tracks.first().value<QObject *>();
    auto *second = tracks.last().value<QObject *>();
    REQUIRE(first);
    REQUIRE(second);
    REQUIRE(first->property("tid").toInt() == voice);
    // Test the strip geometry independently of the dock size chosen by the window manager.
    const auto originalWidth = item->width();
    item->setWidth(1057);
    auto *master = item->findChild<QQuickItem *>(u"mixerStrip-1"_s);
    REQUIRE(master);
    REQUIRE(master->width() > 0);
    CHECK(master->width() <= 132);
    CHECK(item->property("bankWidth").toInt() == 3 * master->width());
    CHECK(master->x() == 2 * master->width());
    item->setWidth(172);
    CHECK(item->property("visibleStrips").toInt() == 2);
    CHECK(master->x() == master->width());
    CHECK(master->x() + master->width() <= item->width());
    item->setWidth(originalWidth);
    REQUIRE(QMetaObject::invokeMethod(item, "volumeEdited", Q_ARG(int, voice), Q_ARG(double, -5.0)));
    REQUIRE(first->property("gain").toDouble() == -5.);
    REQUIRE(QMetaObject::invokeMethod(item, "balanceEdited", Q_ARG(int, music), Q_ARG(int, 20)));
    REQUIRE(second->property("balance").toInt() == 20);
    REQUIRE(QMetaObject::invokeMethod(item, "muteRequested", Q_ARG(int, music), Q_ARG(bool, true)));
    REQUIRE(second->property("muted").toBool());
    const auto solo = [&](int tid, bool enabled, bool additive) {
        REQUIRE(QMetaObject::invokeMethod(item, "soloRequested", Q_ARG(int, tid), Q_ARG(bool, enabled), Q_ARG(bool, additive)));
    };
    solo(voice, true, false);
    solo(music, true, true);
    REQUIRE_FALSE(second->property("muted").toBool());
    REQUIRE(first->property("solo").toBool());
    solo(voice, false, false);
    REQUIRE(first->property("muted").toBool());
    solo(music, false, false);
    REQUIRE_FALSE(first->property("muted").toBool());
    REQUIRE(second->property("muted").toBool());
    REQUIRE(QMetaObject::invokeMethod(item, "muteRequested", Q_ARG(int, music), Q_ARG(bool, false)));
    QSignalSpy effects(mixer, &MixerManager::showEffectStack);
    REQUIRE(QMetaObject::invokeMethod(item, "effectsRequested", Q_ARG(int, voice)));
    REQUIRE(effects.size() == 1);
    REQUIRE(effects.first().first().toInt() == voice);
    QPointer<QObject> old = first;
    mixer->cleanup();
    mixer->setModel(timeline);
    registerTracks();
    REQUIRE(QTest::qWaitFor([&] { return !old; }));
    tracks = item->property("tracks").toList();
    REQUIRE(tracks.first().value<QObject *>()->property("gain").toDouble() == -5.);
    REQUIRE(tracks.last().value<QObject *>()->property("balance").toInt() == 20);
    REQUIRE(QMetaObject::invokeMethod(item, "collapseRequested", Q_ARG(bool, true)));
    REQUIRE(item->property("collapsed").toBool());
    REQUIRE(QMetaObject::invokeMethod(item, "collapseRequested", Q_ARG(bool, false)));
    REQUIRE_FALSE(item->property("collapsed").toBool());
}

void checkMixerLevels(MixerManager *mixer, const std::shared_ptr<TimelineItemModel> &timeline)
{
    auto *item = mixer->rootObject();
    const QVector<double> levels{-6., -12.};
    Q_EMIT pCore->audioLevelsAvailable(levels);
    auto *master = item->property("master").value<QObject *>();
    REQUIRE(master);
    REQUIRE(master->property("levels").value<QVector<double>>() == levels);
    const auto tracks = item->property("tracks").toList();
    for (const auto &track : tracks) {
        auto *channel = track.value<QObject *>();
        const auto model = WunjoTests::getTrackById_const(timeline, channel->property("tid").toInt());
        auto *service = model->getTrackService();
        for (int i = 0; i < service->filter_count(); ++i) {
            std::unique_ptr<Mlt::Filter> filter(service->filter(i));
            if (QString::fromUtf8(filter->get("mlt_service")) == u"audiolevel"_s) {
                REQUIRE(filter->get_int("disable") == 0);
                filter->set("_audio_level.0", filter->get_int("dbpeak") ? -8. : 0.4);
                filter->set("_audio_level.1", filter->get_int("dbpeak") ? -16. : 0.2);
                filter->set("_position", 42);
                break;
            }
        }
    }
    Q_EMIT pCore->updateMixerLevels(42);
    for (const auto &track : tracks) {
        const auto values = track.value<QObject *>()->property("levels").value<QVector<double>>();
        REQUIRE(values.size() == 2);
        REQUIRE(values.first() > values.last());
        REQUIRE(values.last() > -100.);
    }
}
}

TEST_CASE("Quick docks preserve project edits, column settings and panel state", "[quickworkspace]")
{
    const bool testMode = QStandardPaths::isTestModeEnabled();
    QStandardPaths::setTestModeEnabled(true);
    KConfigGroup config(KSharedConfig::openConfig(), u"OnlineResources"_s);
    const auto saved = config.entryMap();
    const bool collapsed = WunjoSettings::mixerCollapse();
    const auto restoreSettings = qScopeGuard([&] {
        for (const auto &key : {u"provider"_s, u"zoom"_s, u"libraryZoom"_s}) {
            if (saved.contains(key)) {
                config.writeEntry(key, saved.value(key));
            } else {
                config.deleteEntry(key);
            }
        }
        config.sync();
        WunjoSettings::setMixerCollapse(collapsed);
        QStandardPaths::setTestModeEnabled(testMode);
    });
    WunjoTheme::instance()->init();
    QAction record(u"Screen Grab"_s);
    record.setCheckable(true);
    QAction configure(u"Configure Recording"_s);
    KDDockWidgets::initFrontend(KDDockWidgets::FrontendType::QtQuick);
    auto *engine = Core::sharedQmlEngine();
    QSignalSpy warnings(engine, &QQmlEngine::warnings);
    KDDockWidgets::QtQuick::Platform::instance()->setQmlEngine(engine);
    QUndoGroup group;
    QUndoStack stack(&group);
    group.setActiveStack(&stack);
    QAction clear(u"Clear"_s);
    ProjectSortProxyModel proxy;
    QAction lock;
    lock.setCheckable(true);
    auto undoStack = std::make_shared<DocUndoStack>(nullptr);
    WunjoDoc document(undoStack);
    pCore->projectManager()->testSetDocument(&document);
    const auto closeDocument = qScopeGuard([] { pCore->projectManager()->closeCurrentDocument(false, false); });
    auto markers = std::make_shared<MarkerListModel>(QString(), undoStack);
    auto sorted = std::make_shared<MarkerSortModel>();
    QTemporaryDir files;
    REQUIRE(files.isValid());
    const QStringList ids{u"notes_widget"_s, u"waveform"_s, u"vectorscope"_s, u"undo_history"_s, u"rgb_parade"_s, u"histogram"_s,
                          u"project_bin"_s, u"media_browser"_s, u"chat"_s, u"subtitles"_s, u"timeremap"_s, u"audiospectrum"_s,
                          u"library"_s, u"markers"_s, u"textedit"_s,
                          u"onlineresources"_s, u"mixer"_s, u"screengrab"_s};
    const QStringList titles{u"Project Notes"_s, u"Waveform"_s, u"Vectorscope"_s, u"Undo History"_s, u"RGB Parade"_s, u"Histogram"_s,
                             u"Project Bin"_s, u"Media Browser"_s, u"Chat"_s, u"Subtitles"_s, u"Time Remapping"_s, u"Audio Spectrum"_s,
                             u"Library"_s, u"Markers"_s, u"Speech Editor"_s,
                             u"Online Resources"_s, u"Audio Mixer"_s, u"Screen Grab"_s};
    QVariantList panels;
    for (int i = 0; i < ids.size(); ++i) {
        panels.append(QVariantMap{{u"id"_s, ids[i]}, {u"title"_s, titles[i]}});
    }
    QQmlComponent component(engine, QUrl::fromLocalFile(QStringLiteral(WUNJO_SOURCE_DIR "/src/layouts/QuickWorkspace.qml")));
    INFO(component.errorString().toStdString());
    REQUIRE(component.isReady());
    std::unique_ptr<QObject> root(component.createWithInitialProperties({{u"panels"_s, panels}, {u"width"_s, 1260}, {u"height"_s, 946}}));
    auto *window = qobject_cast<QQuickWindow *>(root.get());
    REQUIRE(window);
    window->show();
    REQUIRE(QTest::qWaitForWindowExposed(window));
    checkMotionTabs(document, window);
    checkMotionPlayer(window);
    checkMotionUpdateDialog(window);

    // Side controls share the top row with the monitor only while both
    // edge panels leave enough room for a middle dock.
    {
        auto *slot = window->findChild<QQuickItem *>(u"workspaceHeader"_s);
        REQUIRE(slot);
        QQuickItem controls(slot);
        controls.setImplicitHeight(44);
        auto *header = slot->parentItem();
        REQUIRE(header);
        REQUIRE(QTest::qWaitFor([&] { return header->height() == 44; }));
        QQuickItem left, right;
        left.setWidth(300);
        right.setWidth(320);
        window->setProperty("topLeftGroup", QVariant::fromValue(&left));
        window->setProperty("topRightGroup", QVariant::fromValue(&right));
        REQUIRE(QTest::qWaitFor([&] { return header->height() == 0; }));
        CHECK(window->property("sideHeaderHeight").toInt() == 44);

        // Dock restoration temporarily removes both groups. A pending
        // resize must not show the fallback header for an intermediate frame.
        window->setProperty("restoringLayout", true);
        window->setProperty("topLeftGroup", QVariant::fromValue<QQuickItem *>(nullptr));
        window->setProperty("topRightGroup", QVariant::fromValue<QQuickItem *>(nullptr));
        REQUIRE(QMetaObject::invokeMethod(window, "updateHeader"));
        CHECK(header->height() == 0);
        window->setProperty("topLeftGroup", QVariant::fromValue(&left));
        window->setProperty("topRightGroup", QVariant::fromValue(&right));
        REQUIRE(QMetaObject::invokeMethod(window, "finishLayoutRestore"));
        CHECK_FALSE(window->property("restoringLayout").toBool());
        CHECK(header->height() == 0);
        CHECK(window->property("presentingLayout").toBool());
        window->update();
        REQUIRE(QTest::qWaitFor([&] { return !window->property("presentingLayout").toBool(); }));

        right.setWidth(window->width() - left.width() - 30);
        REQUIRE(QTest::qWaitFor([&] { return header->height() == 44; }));
        CHECK(window->property("sideHeaderHeight").toInt() == 0);
        right.setWidth(320);
        REQUIRE(QTest::qWaitFor([&] { return header->height() == 0; }));
        window->setProperty("topRightGroup", QVariant::fromValue<QQuickItem *>(nullptr));
        REQUIRE(QTest::qWaitFor([&] { return header->height() == 44; }));
    }

    auto *registry = KDDockWidgets::DockRegistry::self();
    auto *area = registry->mainWindowByName(u"WunjoKDDock"_s);
    REQUIRE(area);
    QHash<QString, QQuickItem *> surfaces;
    for (int i = 0; i < ids.size(); ++i) {
        const QString &id = ids[i];
        QQuickItem *slot = nullptr;
        REQUIRE(QMetaObject::invokeMethod(window, "surfaceFor", Q_RETURN_ARG(QQuickItem *, slot), Q_ARG(QString, id)));
        REQUIRE(slot);
        surfaces.insert(id, slot);
        auto *dock = registry->dockByName(id);
        REQUIRE(dock);
        if (i < 3) {
            area->addDockWidget(dock, KDDockWidgets::Location_OnRight);
        } else if (i < 6) {
            area->addDockWidget(dock, KDDockWidgets::Location_OnBottom, registry->dockByName(ids[i - 3]));
        }
    }

    auto *notes = new NotesWidget(surfaces.value(u"notes_widget"_s));
    auto *undo = WorkspacePanels::undoHistory(surfaces.value(u"undo_history"_s), group, clear);
    checkPanel(notes, window);
    checkPanel(undo, window);
    const QString text = u"Opening shot\nCheck the sky before the cut."_s;
    notes->setHtml(u"<p>Opening shot</p><p>Check the sky before the cut.</p>"_s);
    REQUIRE(notes->toPlainText() == text);
    auto *history = undo->findChild<UndoHistoryModel *>();
    REQUIRE(history);
    stack.push(new QUndoCommand(u"Add clip"_s));
    stack.push(new QUndoCommand(u"Trim clip"_s));
    history->selectStep(1);
    REQUIRE(stack.index() == 1);

    const QImage frame = testFrame();
    const auto checkScope = [&](const QString &id, VideoScopeGraph::Kind kind) {
        const auto scope = WorkspacePanels::videoScope(surfaces.value(id), kind);
        checkPanel(scope.panel, window);
        QSignalSpy rendered(scope.graph, &VideoScopeGraph::frameRendered);
        scope.graph->setFrame(frame);
        REQUIRE(QTest::qWaitFor([&] { return !rendered.isEmpty(); }));
        REQUIRE(scope.graph->window() == window);
    };
    checkScope(u"vectorscope"_s, VideoScopeGraph::Vector);
    checkScope(u"waveform"_s, VideoScopeGraph::Waveform);
    checkScope(u"rgb_parade"_s, VideoScopeGraph::Parade);
    checkScope(u"histogram"_s, VideoScopeGraph::Histogram);
    if (qEnvironmentVariableIsSet("WUNJO_WORKSPACE_SNAPSHOT")) {
        REQUIRE(window->grabWindow().save(qEnvironmentVariable("WUNJO_WORKSPACE_SNAPSHOT")));
    }

    KDDockWidgets::LayoutSaver saver;
    const auto layout = saver.serializeLayout();
    REQUIRE_FALSE(layout.isEmpty());
    auto *dock = registry->dockByName(u"notes_widget"_s);
    REQUIRE(dock->setFloating(true));
    REQUIRE(QTest::qWaitFor([&] { return notes->ownerWindow() && notes->ownerWindow() != window; }));
    notes->addTextNote(u"Review exposure"_s);
    const auto edited = notes->toPlainText();
    REQUIRE(edited.contains(u"Review exposure"_s));
    REQUIRE(edited.contains(text));
    REQUIRE(saver.restoreLayout(layout));
    REQUIRE(QTest::qWaitFor([&] { return notes->ownerWindow() == window; }));
    checkPanel(notes, window);
    REQUIRE(notes->toPlainText() == edited);
    REQUIRE(history->currentStep() == 1);
    history->selectStep(2);
    REQUIRE(stack.index() == 2);
    const auto showTabs = [&](int first, int end, int destination = 0) {
        for (int i = first; i < end; ++i) {
            auto *tab = registry->dockByName(ids[i]);
            registry->dockByName(ids[destination + i - first])->addDockWidgetAsTab(tab);
            tab->setAsCurrentTab();
            REQUIRE(tab->isCurrentTab());
        }
    };
    const int libraryIndex = ids.indexOf(u"library"_s);
    showTabs(ids.indexOf(u"project_bin"_s), libraryIndex);
    auto *bin = new ProjectBinPanel(surfaces.value(u"project_bin"_s));
    checkPanel(bin, window);
    REQUIRE(bin->dockName() == u"project_bin"_s);
    checkBin(bin, proxy);
    checkBinPreview(window, bin->rootObject());
    checkEscapePriority(window, bin->rootObject());
    auto *browser = new MediaBrowser(surfaces.value(u"media_browser"_s));
    checkPanel(browser, window);
    checkBrowser(browser, files.path());
    auto *chat = new ChatWidget(surfaces.value(u"chat"_s));
    checkPanel(chat, window);
    auto *thread = chat->rootObject()->findChild<QQuickItem *>(u"chatThread"_s);
    REQUIRE(thread);
    auto *quick = chat->rootObject()->findChild<QQuickItem *>(u"chatQuickActions"_s);
    auto *draft = chat->rootObject()->findChild<QQuickItem *>(u"chatEditDraft"_s);
    REQUIRE(quick);
    REQUIRE(draft);
    REQUIRE(quick->isVisible());
    auto *motion = chat->rootObject()->findChild<QQuickItem *>(u"chatMotion"_s);
    REQUIRE(motion);
    REQUIRE(motion->isVisible());
    REQUIRE(QMetaObject::invokeMethod(motion, "click"));
    CHECK_FALSE(chat->rootObject()->property("motionMode").toBool());
    CHECK(chat->rootObject()->property("draft").toString().contains(u"Wunjo Motion"));
    CHECK_FALSE(quick->isVisible());
    CHECK(thread->property("count").toInt() == 0);
    REQUIRE(chat->rootObject()->setProperty("draft", QString()));
    REQUIRE(motion->isVisible());
    REQUIRE(QMetaObject::invokeMethod(chat->rootObject(), "prepareMotion"));
    REQUIRE(chat->rootObject()->property("motionMode").toBool());
    CHECK_FALSE(motion->isVisible());
    CHECK(chat->rootObject()->property("draft").toString().isEmpty());
    auto *exitMotion = chat->rootObject()->findChild<QQuickItem *>(u"exitMotionMode"_s);
    REQUIRE(exitMotion);
    REQUIRE(QMetaObject::invokeMethod(exitMotion, "click"));
    CHECK_FALSE(chat->rootObject()->property("motionMode").toBool());
    CHECK(motion->isVisible());

    auto *panel = chat->rootObject();
    REQUIRE(panel->setProperty("workspaceMode", u"scene3d"_s));
    CHECK(panel->property("sceneMode").toBool());
    CHECK_FALSE(panel->property("motionMode").toBool());
    CHECK_FALSE(motion->isVisible());
    CHECK_FALSE(draft->isVisible());
    auto *chip = panel->findChild<QQuickItem *>(u"sceneModeChip"_s);
    auto *exitScene = panel->findChild<QQuickItem *>(u"exitSceneMode"_s);
    REQUIRE(chip);
    REQUIRE(exitScene);
    CHECK(chip->isVisible());
    CHECK(panel->property("draft").toString().isEmpty());
    REQUIRE(panel->setProperty("draft", u"Two robots"_s));
    REQUIRE(QMetaObject::invokeMethod(exitScene, "click"));
    CHECK_FALSE(panel->property("sceneMode").toBool());
    CHECK_FALSE(chip->isVisible());
    CHECK(panel->property("workspaceMode").toString() == u"scene3d");
    REQUIRE(QMetaObject::invokeMethod(panel, "prepareMotion"));
    CHECK(panel->property("motionMode").toBool());
    CHECK_FALSE(panel->property("sceneMode").toBool());
    REQUIRE(QMetaObject::invokeMethod(panel, "prepareScene3D"));
    CHECK(panel->property("sceneMode").toBool());
    CHECK_FALSE(panel->property("motionMode").toBool());
    REQUIRE(panel->setProperty("workspaceMode", u"motion"_s));
    CHECK(panel->property("motionMode").toBool());
    CHECK_FALSE(panel->property("sceneMode").toBool());
    REQUIRE(panel->setProperty("workspaceMode", u"scene3d"_s));
    CHECK(panel->property("sceneMode").toBool());
    REQUIRE(panel->setProperty("workspaceMode", QString()));
    CHECK_FALSE(panel->property("motionMode").toBool());
    CHECK_FALSE(panel->property("sceneMode").toBool());
    CHECK(panel->property("draft").toString() == u"Two robots");
    CHECK(thread->property("count").toInt() == 0);
    REQUIRE(panel->setProperty("draft", QString()));
    REQUIRE(draft->isVisible());
    REQUIRE(QMetaObject::invokeMethod(draft, "click"));
    CHECK_FALSE(chat->rootObject()->property("draft").toString().isEmpty());
    REQUIRE(chat->rootObject()->setProperty("draft", QString()));
    REQUIRE(chat->rootObject()->setProperty("binPanel", QVariant::fromValue(bin->rootObject())));
    REQUIRE(bin->rootObject()->setProperty("hasMedia", true));
    REQUIRE(QTest::qWaitFor([&] { return draft->isVisible() && draft->width() > 0; }));
    REQUIRE(QMetaObject::invokeMethod(draft, "click"));
    CHECK_FALSE(chat->rootObject()->property("draft").toString().isEmpty());
    CHECK_FALSE(quick->isVisible());
    REQUIRE(thread->isVisible());
    CHECK(thread->property("count").toInt() == 0);
    REQUIRE(chat->rootObject()->setProperty("draft", QString()));
    const auto preparePrompt = [&](const QString &text) {
        REQUIRE(QMetaObject::invokeMethod(chat->rootObject(), "preparePluginPrompt", Q_ARG(QString, text), Q_ARG(QString, u"Describe the action."_s)));
        CHECK_FALSE(chat->rootObject()->property("motionMode").toBool());
        CHECK_FALSE(chat->rootObject()->property("sceneMode").toBool());
        CHECK(thread->property("count").toInt() == 0);
        return chat->rootObject()->property("draft").toString();
    };
    REQUIRE(QMetaObject::invokeMethod(chat->rootObject(), "prepareMotion"));
    auto *promptHint = chat->rootObject()->findChild<QQuickItem *>(u"pluginPromptHint"_s);
    REQUIRE(promptHint);
    CHECK(preparePrompt(u"Create."_s) == u"Create. ");
    CHECK(promptHint->isVisible());
    REQUIRE(chat->rootObject()->setProperty("draft", u"Create. A chase"_s));
    CHECK_FALSE(promptHint->isVisible());
    CHECK(preparePrompt(u"Create."_s) == u"Create. A chase");
    CHECK(preparePrompt(u"Create."_s) == u"Create. A chase");
    CHECK(preparePrompt(u"Edit."_s) == u"Edit. A chase");
    auto *chatInput = chat->rootObject()->findChild<QQuickItem *>(u"chatInput"_s);
    REQUIRE(chatInput);
    CHECK(chatInput->property("cursorPosition").toInt() == chatInput->property("length").toInt());
    REQUIRE(chat->rootObject()->setProperty("draft", u"Edited. A chase"_s));
    CHECK(preparePrompt(u"Render."_s) == u"Render. Edited. A chase");
    REQUIRE(chat->rootObject()->setProperty("draft", QString()));
    // A typed name, and two independent links to the very same object.
    const QVariantMap boxer{{u"scene_id"_s, u"scene"_s}, {u"object_id"_s, u"red"_s}, {u"name"_s, u"Red boxer"_s}};
    const auto edit = [&](int pos, Qt::Key key) {
        REQUIRE(chatInput->setProperty("cursorPosition", pos));
        QKeyEvent event(QEvent::KeyPress, key, Qt::NoModifier);
        QCoreApplication::sendEvent(chatInput, &event);
        return chat->rootObject()->property("draft").toString();
    };
    REQUIRE(chat->rootObject()->setProperty("draft", u"Red boxer:"_s));
    REQUIRE(chatInput->setProperty("cursorPosition", 10));
    chat->insertSceneObject(boxer);
    chat->insertSceneObject(boxer);
    CHECK(panel->property("sceneMode").toBool());
    REQUIRE(chatInput->property("text").toString() == u"Red boxer: Red boxer Red boxer");
    CHECK(edit(30, Qt::Key_Backspace) == u"Red boxer: Red boxer ");
    REQUIRE(QMetaObject::invokeMethod(chatInput, "undo"));
    CHECK(edit(14, Qt::Key_Delete) == u"Red boxer:  Red boxer");
    CHECK(edit(16, Qt::Key_Backspace) == u"Red boxer:  ");
    CHECK(edit(1, Qt::Key_Delete) == u"Rd boxer:  ");
    REQUIRE(QMetaObject::invokeMethod(exitScene, "click"));
    REQUIRE(chat->rootObject()->setProperty("draft", QString()));
    const QVariantMap selection{{u"selected"_s, true}, {u"name"_s, u"Scene.mp4"_s}};
    const QVariantMap chatTimeline{{u"chatContext"_s, selection}};
    REQUIRE(chat->rootObject()->setProperty("projectMonitor", QVariantMap{{u"timeline"_s, chatTimeline}}));
    CHECK(quick->isVisible());
    CHECK_FALSE(draft->isVisible());
    CHECK_FALSE(motion->isVisible());
    CHECK_FALSE(chat->rootObject()->findChild<QObject *>(u"setupModel"_s));
    // Reformat a streaming reply in place without changing the stored Markdown.
    chat->externalStreamAssistant(u"**First"_s);
    QQuickItem *message = nullptr;
    REQUIRE(QTest::qWaitFor([&] {
        auto *row = thread->property("currentItem").value<QQuickItem *>();
        auto *body = row ? row->property("item").value<QQuickItem *>() : nullptr;
        message = body ? body->findChild<QQuickItem *>(u"chatMessage"_s) : nullptr;
        return message && message->implicitHeight() > 0;
    }));
    auto *quickDoc = message->property("textDocument").value<QQuickTextDocument *>();
    REQUIRE(quickDoc);
    auto *reply = quickDoc->textDocument();
    REQUIRE(reply);
    const auto markdown = u"**First Light**\n\n- **Duration:** 5 seconds\n- *Format:* 1080p"_s;
    chat->externalStreamAssistant(markdown);
    REQUIRE(QTest::qWaitFor([&] { return reply->toPlainText().contains(u"Duration: 5 seconds"); }));
    CHECK(reply->find(u"First Light"_s).charFormat().fontWeight() == QFont::Bold);
    CHECK(reply->find(u"Duration"_s).currentList() != nullptr);
    CHECK(message->property("sourceText").toString() == markdown);
    const QString token(256, u'x');
    const QString prompt = u"### 1. 🥊 Последний раунд\n\n00:03 👩‍💻 16:9 :-)\n\n```text\n"_s + token + u"\n  :-)\n```"_s;
    chat->externalStreamAssistant(prompt);
    const QString plain = u"1. Последний раунд\n00:03 16:9\n"_s + token + u"\n  :-)"_s;
    REQUIRE(QTest::qWaitFor([&] { return reply->toPlainText() == plain; }));
    CHECK(message->property("sourceText").toString() == prompt);
    CHECK_FALSE(reply->find(token).blockFormat().nonBreakableLines());
    CHECK(reply->size().width() <= message->width() + 1);
    CHECK(reply->find(token).block().layout()->lineCount() > 1);
    auto *copy = message->parentItem()->findChild<QQuickItem *>(u"chatCopyReply"_s);
    REQUIRE(copy);
    REQUIRE(copy->isVisible());
    REQUIRE(QMetaObject::invokeMethod(copy, "click"));
    CHECK(QGuiApplication::clipboard()->text() == plain);
    chat->externalStreamAssistant(u"![Caption](https://example.invalid/clip.png) <b>literal</b>"_s);
    REQUIRE(QTest::qWaitFor([&] { return reply->toPlainText() == u"Caption <b>literal</b>"; }));
    REQUIRE(QMetaObject::invokeMethod(copy, "click"));
    CHECK(QGuiApplication::clipboard()->text() == reply->toPlainText());
    chat->startNewSession();
    REQUIRE(chat->rootObject()->setProperty("draft", u"Where does the interview start?"_s));
    auto *subtitles = new SubtitleEdit(surfaces.value(u"subtitles"_s));
    checkPanel(subtitles, window);
    REQUIRE(subtitles->rootObject()->property("subtitleDocument").value<QObject *>());
    auto *remap = new TimeRemap(surfaces.value(u"timeremap"_s));
    checkPanel(remap, window);
    REQUIRE(remap->currentClip().isEmpty());
    auto *audio = new AudioGraphSpectrum(pCore->monitorManager(), surfaces.value(u"audiospectrum"_s));
    checkPanel(audio, window);
    REQUIRE(!audio->rootObject()->property("frequencies").toStringList().isEmpty());
    auto *binDock = registry->dockByName(u"project_bin"_s);
    const auto tabbed = saver.serializeLayout();
    REQUIRE(binDock->setFloating(true));
    REQUIRE(QTest::qWaitFor([&] { return bin->ownerWindow() && bin->ownerWindow() != window; }));
    bin->controls()->setSearchText(u"Interviews"_s);
    REQUIRE(saver.restoreLayout(tabbed));
    REQUIRE(QTest::qWaitFor([&] { return bin->ownerWindow() == window; }));
    REQUIRE(bin->controls()->searchText() == u"Interviews"_s);
    REQUIRE(chat->rootObject()->property("draft").toString() == u"Where does the interview start?"_s);
    bin->controls()->setSearchText({});
    REQUIRE(QTest::qWaitFor([&] { return !browser->state().value(u"loading"_s).toBool() && browser->entries()->rowCount() > 0; }));
    if (qEnvironmentVariableIsSet("WUNJO_BIN_SNAPSHOT")) {
        REQUIRE(window->grabWindow().save(qEnvironmentVariable("WUNJO_BIN_SNAPSHOT")));
    }
    const int toolsIndex = ids.indexOf(u"onlineresources"_s);
    showTabs(libraryIndex, toolsIndex);
    for (int i = 0; i < libraryIndex; ++i) {
        registry->dockByName(ids[i])->close();
    }
    window->resize(1320, 540);
    const QDir folder(files.filePath(u"Library"_s));
    auto *library = createLibrary(surfaces.value(u"library"_s), folder.path());
    auto *guides = new GuidesList(surfaces.value(u"markers"_s), &lock);
    auto *speech = new TextBasedEdit(surfaces.value(u"textedit"_s));
    checkPanel(library, window);
    checkPanel(guides, window);
    checkPanel(speech, window);
    checkLibrary(library, folder, files.filePath(u"Opening frame.png"_s));
    markers->loadCategories({u"Review:0:#60b993"_s, u"Edit:1:#e3a552"_s}, false);
    REQUIRE(markers->addMarker(GenTime(1.0), u"Opening shot"_s, 0));
    REQUIRE(markers->addMarker(GenTime(3.0), u"Interview"_s, 1));
    REQUIRE(markers->addMarker(GenTime(6.0), u"Closing credits"_s, 0));
    sorted->setSourceModel(markers.get());
    guides->setModel(markers, sorted);
    guides->renameTimeline({}, u"Sequence 1"_s);
    REQUIRE(guides->state().value(u"name"_s) == u"Sequence 1"_s);
    checkMarkers(guides, lock);
    checkSpeech(speech);
    const auto trio = saver.serializeLayout();
    REQUIRE(registry->dockByName(u"markers"_s)->setFloating(true));
    REQUIRE(QTest::qWaitFor([&] { return guides->ownerWindow() && guides->ownerWindow() != window; }));
    checkFloatingMarkerDialogs(guides);
    REQUIRE(saver.restoreLayout(trio));
    REQUIRE(QTest::qWaitFor([&] { return guides->ownerWindow() == window; }));
    REQUIRE(guides->state().value(u"search"_s) == u"Interview"_s);
    guides->filterView({});
    REQUIRE(guides->entries()->rowCount() == 3);
    REQUIRE(library->entries()->rowCount() == 2);
    REQUIRE(speech->rootObject()->property("hasSelection").toBool());
    if (qEnvironmentVariableIsSet("WUNJO_TRIO_SNAPSHOT")) {
        QTest::qWait(200);
        REQUIRE(window->grabWindow().save(qEnvironmentVariable("WUNJO_TRIO_SNAPSHOT")));
    }
    showTabs(toolsIndex, ids.size(), libraryIndex);
    for (int i = libraryIndex; i < toolsIndex; ++i) {
        registry->dockByName(ids[i])->close();
    }
    window->resize(1320, 620);
    const auto response = files.filePath(u"resources.json"_s);
    installTestProvider(response);
    auto *resources = new ResourceWidget(surfaces.value(u"onlineresources"_s));
    resources->setService(new ResourceService(resources));
    checkPanel(resources, window);
    checkResources(resources, response);
    auto *grab = WorkspacePanels::screenGrab(surfaces.value(u"screengrab"_s), record, configure);
    checkPanel(grab, window);
    checkScreenGrab(grab, record, configure);
    auto timeline = WunjoTests::createTimelineModel(document.uuid(), undoStack);
    WunjoTests::finishTimelineConstruct(timeline);
    pCore->projectManager()->testSetActiveTimeline(timeline);
    auto *mixer = new MixerManager(surfaces.value(u"mixer"_s));
    checkMixer(mixer, timeline);
    checkPanel(mixer, window);
    const auto toolsLayout = saver.serializeLayout();
    REQUIRE(registry->dockByName(u"mixer"_s)->setFloating(true));
    REQUIRE(QTest::qWaitFor([&] { return mixer->ownerWindow() && mixer->ownerWindow() != window; }));
    REQUIRE(saver.restoreLayout(toolsLayout));
    REQUIRE(QTest::qWaitFor([&] { return mixer->ownerWindow() == window; }));
    REQUIRE(resources->state().value(u"selectedRow"_s).toInt() == 0);
    REQUIRE(resources->state().value(u"query"_s).toString() == u"mountains"_s);
    REQUIRE(mixer->rootObject()->property("tracks").toList().size() == 2);
    checkMixerLevels(mixer, timeline);
    const auto snapshot = qEnvironmentVariable("WUNJO_TOOLS_SNAPSHOT");
    if (!snapshot.isEmpty()) {
        QTest::qWait(250);
        REQUIRE(window->grabWindow().save(snapshot));
    }
    window->resize(978, 386);
    grab->rootObject()->setProperty("screenCount", 2);
    const auto checkBounds = [](QuickPanel *panel, const QString &name) {
        auto *item = panel->rootObject()->findChild<QQuickItem *>(name);
        REQUIRE(item);
        REQUIRE(QTest::qWaitFor([&] {
            return item->isVisible() && item->width() > 0 &&
                panel->rootObject()->boundingRect().contains(item->mapRectToItem(panel->rootObject(), item->boundingRect()));
        }));
    };
    REQUIRE(QTest::qWaitFor([&] { return resources->rootObject()->width() < 330; }));
    checkBounds(resources, u"searchResources"_s);
    checkBounds(resources, u"importResource"_s);
    checkBounds(grab, u"record"_s);
    checkBounds(grab, u"configure"_s);
    if (!snapshot.isEmpty()) {
        QTest::qWait(150);
        REQUIRE(window->grabWindow().save(QFileInfo(snapshot).dir().filePath(QFileInfo(snapshot).completeBaseName() + u"-compact.png"_s)));
    }
    // A queued import can resume while the document is closing. It must not
    // append a command or try to access a bin after the close has started.
    const int commandsBeforeClose = undoStack->count();
    document.closing = true;
    const auto pending = QUrl::fromLocalFile(files.filePath(u"pending.mp4"_s));
    CHECK(ClipCreator::createClipsFromList({pending}, false, QStringLiteral("-1"), pCore->projectItemModel()).isEmpty());
    CHECK(undoStack->count() == commandsBeforeClose);
    document.closing = false;

    root.reset();
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    CHECK(warnings.isEmpty());
}
