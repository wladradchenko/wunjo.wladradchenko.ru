// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include <KLocalizedQmlContext>
#include <KLocalizedString>
#include "catch.hpp"
#include "project/dialogs/clipjobdialog.h"
#include "project/dialogs/mediapicker.h"
#include "project/dialogs/projectdialog.h"
#include "assets/assetlist/view/assetlistwidget.hpp"
#include "dialogs/localresources.h"
#include <QScopeGuard>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QFileInfo>
#include <QTest>
#include "project/invaliddialog.h"
#include "widgets/quickpanel.h"
#include "widgets/panelpointerfilter.h"
#include "widgets/quickmenu.h"
#include "bin/bin.h"
#include "bin/mediafiledialog.h"
#include "widgets/menumodel.h"
#include "widgets/kdemenus.h"
#include "plugins/plugineffects.h"
#include "pythoninterfaces/abstractpythoninterface.h"
#include <QApplication>
#include <QDragEnterEvent>
#include <QMimeData>
#include <QMenu>
#include <QScreen>
#include <KActionCollection>
#include <QShortcut>
#include "layouts/editorcommands.h"
#include "layouts/commandfile.h"
#include "layouts/commandlayout.h"
#include "layouts/commandsettings.h"

#include <QJSValue>
#include <QQmlComponent>
#include <QQmlContext>
#include <QQmlEngine>
#include <QQuickItem>
#include <QQuickWindow>
#include <QSignalSpy>
#include <QEventLoop>
#include <QTimer>

using namespace Qt::StringLiterals;

TEST_CASE("A panel sees child presses in its own viewport after redocking", "[quickpanel][pointer]")
{
    QQmlEngine engine;
    QQuickWindow first;
    QQuickWindow second;
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        Item {
            x: 60; y: 40; width: 100; height: 80
            property int clicks: 0
            MouseArea {
                anchors.fill: parent
                acceptedButtons: Qt.RightButton
                onClicked: parent.clicks++
            }
        }
    )", QUrl());
    std::unique_ptr<QQuickItem> viewport(qobject_cast<QQuickItem *>(component.create()));
    REQUIRE(viewport);
    viewport->setParentItem(first.contentItem());
    QList<QPointF> clicks;
    new PanelPointerFilter(viewport.get(), [&clicks](QEvent *event) {
        if (event->type() == QEvent::MouseButtonPress) {
            clicks.append(static_cast<QMouseEvent *>(event)->globalPosition());
        }
        return false;
    });
    for (auto *window : {&first, &second}) {
        window->resize(300, 200);
        window->show();
        REQUIRE(QTest::qWaitForWindowExposed(window));
    }
    const QPoint inside(112, 87);
    QTest::mouseClick(&first, Qt::RightButton, Qt::NoModifier, {8, 12});
    QTest::mouseClick(&first, Qt::RightButton, Qt::NoModifier, inside);
    viewport->setParentItem(second.contentItem());
    QTest::mouseClick(&first, Qt::RightButton, Qt::NoModifier, inside);
    QTest::mouseClick(&second, Qt::RightButton, Qt::NoModifier, inside);
    viewport->setVisible(false);
    QTest::mouseClick(&second, Qt::RightButton, Qt::NoModifier, inside);
    CHECK(clicks == QList<QPointF>{first.mapToGlobal(inside), second.mapToGlobal(inside)});
    CHECK(viewport->property("clicks").toInt() == 2);
}

TEST_CASE("Button hints wrap above clipped panels in their own window", "[quickpanel][tooltip]")
{
    QQmlEngine engine;
    QQuickWindow window;
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import QtQuick.Controls
        Item {
            width: 30; height: 30; clip: true
            property bool showHint: false
            readonly property var hint: button.ToolTip.toolTip
            ToolButton {
                id: button
                anchors.fill: parent
                ToolTip.text: "Long translated description of a button in a very narrow panel. ".repeat(3)
                ToolTip.visible: parent.showHint
            }
        }
    )", QUrl());
    const auto checkHint = [&](QQuickWindow *host) {
        std::unique_ptr<QQuickItem> panel(qobject_cast<QQuickItem *>(component.create()));
        REQUIRE(panel);
        panel->setParentItem(host->contentItem());
        host->resize(480, 240);
        host->show();
        REQUIRE(QTest::qWaitForWindowExposed(host));
        panel->setProperty("showHint", true);
        auto *hint = panel->property("hint").value<QObject *>();
        REQUIRE(hint);
        REQUIRE(QTest::qWaitFor([&] { return hint->property("opened").toBool(); }));
        auto *text = hint->property("contentItem").value<QQuickItem *>();
        REQUIRE(text);
        REQUIRE(text->window());
        CHECK(text->window() != host);
        CHECK(text->window()->isVisible());
        CHECK(text->property("lineCount").toInt() > 1);
        CHECK_FALSE(text->property("truncated").toBool());
        panel->setProperty("showHint", false);
        REQUIRE(QTest::qWaitFor([&] { return !hint->property("visible").toBool(); }));
    };
    checkHint(&window);
    {
        QQuickWindow dialog;
        dialog.setModality(Qt::ApplicationModal);
        checkHint(&dialog);
    }
    checkHint(&window);
}

TEST_CASE("A native panel follows its slot size and releases the previous scene", "[quickpanel]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQuickWindow window;
    QQuickItem surface(window.contentItem());
    surface.setSize({360, 38});
    QObject owner;
    QuickPanel panel(&engine, &surface);
    REQUIRE(panel.parent() == &surface);
    const auto load = [&panel](int level) {
        panel.setInitialProperties({{u"level"_s, level}});
        panel.loadFromModule(u"online.wunjo.make"_s, u"MonitorVolume"_s);
    };
    load(0);
    QPointer<QQuickItem> first(panel.rootObject());
    REQUIRE(first);
    CHECK(first->parentItem() == &surface);
    CHECK(panel.ownerWindow() == &window);
    CHECK(first->size() == surface.size());
    surface.setWidth(254);
    CHECK(first->width() == 254);
    panel.setParent(&owner);
    load(88);
    panel.setParent(nullptr);
    REQUIRE_FALSE(first);
    REQUIRE(panel.rootObject());
    auto *slider = panel.rootObject()->findChild<QObject *>(u"monitorVolume"_s);
    REQUIRE(slider);
    CHECK(slider->property("value").toInt() == 88);
    QSignalSpy changed(panel.rootObject(), SIGNAL(edited(int)));
    REQUIRE(slider->setProperty("value", 0));
    REQUIRE(QMetaObject::invokeMethod(slider, "moved"));
    REQUIRE(changed.count() == 1);
    CHECK(changed.first().first().toInt() == 0);
    panel.unload();
    CHECK_FALSE(panel.rootObject());
    CHECK(surface.childItems().isEmpty());
}

TEST_CASE("About links align with the description at minimum width", "[quickpanel]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQmlComponent component(&engine);
    component.loadFromModule(u"online.wunjo.make"_s, u"EditorAboutWindow"_s);
    const QVariantMap app{{u"displayName"_s, u"Wunjo Make"_s}, {u"version"_s, u"1.0"_s}, {u"shortDescription"_s, u"Video editor"_s},
                          {u"copyrightStatement"_s, u"Copyright"_s}, {u"homepage"_s, u"https://wunjo.online"_s}};
    const QString issues = u"https://github.com/example/long-repository-name/issues/new/choose"_s;
    const QVariantMap backend{{u"app"_s, app}, {u"kde"_s, false}, {u"issueTracker"_s, issues}};
    std::unique_ptr<QObject> view(component.createWithInitialProperties({{u"backend"_s, backend}}));
    auto *window = qobject_cast<QQuickWindow *>(view.get());
    REQUIRE(window);
    auto *description = window->findChild<QQuickItem *>(u"aboutDescription"_s);
    auto *home = window->findChild<QQuickItem *>(u"aboutHome"_s);
    auto *report = window->findChild<QQuickItem *>(u"aboutIssues"_s);
    REQUIRE(description);
    REQUIRE(home);
    REQUIRE(report);
    CHECK(report->property("url").toString() == issues);
    window->resize(window->minimumSize());
    window->show();
    REQUIRE(QTest::qWaitFor([&] { return report->width() > 0 && report->height() > 0; }));
    for (auto *link : {home, report}) {
        auto *label = link->property("contentItem").value<QQuickItem *>();
        REQUIRE(label);
        CHECK(label->mapToScene({}).x() == description->mapToScene({}).x());
        CHECK(label->property("paintedWidth").toReal() <= label->width() + 1);
        CHECK(label->mapToScene({}).x() + label->width() <= window->width());
    }
    CHECK(report->y() >= home->y() + home->height());
}

TEST_CASE("Invalid clips arriving during review keep their original removal order", "[quickpanel]")
{
    InvalidDialog dialog(u"Review"_s);
    QSignalSpy changed(&dialog, &InvalidDialog::clipsChanged);
    dialog.addClip(u"2"_s, u"sequence.mov"_s);
    dialog.addClip(u"2"_s, u"sequence.mov"_s);
    dialog.addClip(u"1"_s, u"sequence.mov"_s);
    CHECK(changed.count() == 2);
    CHECK(dialog.paths().size() == 2);
    CHECK(dialog.getIds() == QStringList({u"2"_s, u"1"_s}));
}

TEST_CASE("Tag changes preserve identity and reject duplicate colors", "[quickpanel]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    const QVariantList tags{QVariantMap{{u"key"_s, 1}, {u"shade"_s, u"#ff0000"_s}, {u"name"_s, u"Intro"_s}},
                            QVariantMap{{u"key"_s, 2}, {u"shade"_s, u"#0000ff"_s}, {u"name"_s, u"Review"_s}}};
    ClipJobDialog draft({{u"tags"_s, tags}});
    QQmlComponent component(&engine);
    component.loadFromModule(u"online.wunjo.make"_s, u"TagManagerWindow"_s);
    INFO(component.errorString().toStdString());
    REQUIRE(component.isReady());
    std::unique_ptr<QObject> window(component.createWithInitialProperties({{u"backend"_s, QVariant::fromValue(&draft)}}));
    REQUIRE(window);
    auto *editor = window.get();
    REQUIRE(QMetaObject::invokeMethod(editor, "edit", Q_ARG(int, 1)));
    REQUIRE(editor->setProperty("shade", QColor(Qt::red)));
    REQUIRE(QMetaObject::invokeMethod(editor, "checkColor"));
    REQUIRE(QMetaObject::invokeMethod(editor, "applyEdit"));
    CHECK(editor->property("editing").toInt() == 1);
    CHECK_FALSE(draft.result());
    REQUIRE(editor->setProperty("shade", QColor(Qt::green)));
    REQUIRE(QMetaObject::invokeMethod(editor, "checkColor"));
    REQUIRE(QMetaObject::invokeMethod(editor, "applyEdit"));
    REQUIRE(QMetaObject::invokeMethod(editor, "move", Q_ARG(int, 1), Q_ARG(int, 0)));
    REQUIRE(QMetaObject::invokeMethod(editor, "submit"));
    REQUIRE(draft.result());
    const auto result = draft.result()->value(u"tags"_s).toList();
    REQUIRE(result.size() == 2);
    CHECK(result.first().toMap().value(u"key"_s).toInt() == 2);
    CHECK(result.first().toMap().value(u"shade"_s).toString() == u"#00ff00"_s);
    CHECK(result.last() == tags.first());
}

TEST_CASE("Monitor messages release their height when dismissed and reset their timeout", "[quickpanel]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQuickWindow window;
    QQuickItem surface(window.contentItem());
    surface.setSize({360, 38});
    QuickPanel panel(&engine, &surface);
    panel.loadFromModule(u"online.wunjo.make"_s, u"MonitorControls"_s);
    auto *controls = panel.rootObject();
    REQUIRE(controls);
    window.show();
    auto settle = []() {
        QEventLoop loop;
        QTimer::singleShot(120, &loop, &QEventLoop::quit);
        loop.exec();
    };
    settle();
    REQUIRE(controls->implicitHeight() == 0);
    auto show = [controls](int delay) {
        const QVariantMap message{{u"text"_s, u"Warning"_s}, {u"timeout"_s, delay}, {u"warning"_s, true}, {u"closable"_s, true}};
        REQUIRE(controls->setProperty("notice", message));
    };
    show(40);
    show(-1);
    settle();
    CHECK(controls->implicitHeight() > 0);
    CHECK(controls->property("notice").toMap().value(u"text"_s).toString() == u"Warning"_s);
    show(40);
    settle();
    CHECK(controls->property("notice").toMap().isEmpty());
    CHECK(controls->implicitHeight() == 0);
}

TEST_CASE("Effect reveal finds the visible card by model row and highlights only new effects", "[quickpanel][effects]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQmlComponent component(&engine);
    component.setData(R"(
        pragma ComponentBehavior: Bound
        import QtQuick
        import online.wunjo.make
        StackEffects {
            id: stack
            width: 320
            builtins: null
            host: QtObject { signal revealRow(int row, bool highlight) }
            property int highlighted: -1
            property real revealedTop: -1
            onReveal: (top, bottom) => revealedTop = top
            component Card: QtObject {
                id: card
                required property int modelRow
                property bool shown: true
                property Item item: Item {
                    implicitHeight: 48
                    function highlightAdded() { stack.highlighted = card.modelRow }
                }
            }
            property Card first: Card { modelRow: 1 }
            property Card second: Card { modelRow: 4 }
            // Hidden helpers occupy model rows but have no cards.
            rows: [{row: 1, controller: first}, {row: 4, controller: second}]
            function added() { host.revealRow(4, true) }
            function existing() { host.revealRow(1, false) }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickItem> stack(qobject_cast<QQuickItem *>(component.create()));
    REQUIRE(stack);
    REQUIRE(QMetaObject::invokeMethod(stack.get(), "added"));
    REQUIRE(QTest::qWaitFor([&] { return stack->property("highlighted").toInt() == 4; }));
    CHECK(stack->property("revealedTop").toReal() >= 48);
    REQUIRE(QMetaObject::invokeMethod(stack.get(), "existing"));
    REQUIRE(QTest::qWaitFor([&] { return stack->property("revealedTop").toReal() == 0; }));
    CHECK(stack->property("highlighted").toInt() == 4);
}

TEST_CASE("Monitor playback floats on the video window and yields to direct editing", "[quickpanel][monitor]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQuickWindow video;
    video.resize(800, 400);
    engine.rootContext()->setContextProperty(u"previewWindow"_s, &video);
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        MonitorControls {
            width: 800
            height: implicitHeight
            workspace: QtObject {
                property var video: previewWindow
                property bool stillPreview: false
            }
            scene: QtObject {
                property int viewType: SceneType.MonitorSceneDefault
                property var controller: ({rulerHeight: 24})
            }
            function transformScene() { scene.viewType = SceneType.MonitorSceneGeometry }
            function maskScene() { scene.viewType = SceneType.MonitorSceneAutoMask }
            function normalScene() { scene.viewType = SceneType.MonitorSceneDefault }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickItem> controls(qobject_cast<QQuickItem *>(component.create()));
    REQUIRE(controls);
    auto *slot = controls->findChild<QQuickItem *>(u"monitorToolbar"_s);
    auto *finish = controls->findChild<QQuickItem *>(u"finishMonitorEdit"_s);
    auto *status = controls->findChild<QQuickItem *>(u"monitorEditStatus"_s);
    REQUIRE(slot);
    REQUIRE(finish);
    REQUIRE(status);
    QQuickItem toolbar(slot);
    toolbar.setImplicitWidth(430);
    toolbar.setImplicitHeight(48);
    video.show();
    REQUIRE(QTest::qWaitForWindowExposed(&video));
    REQUIRE(QTest::qWaitFor([&] { return slot->isVisible() && slot->width() == 430; }));
    CHECK(slot->window() == &video);
    CHECK(slot->x() == 185);
    CHECK(slot->y() + slot->height() < video.height() - 24);
    CHECK(controls->implicitHeight() == 0);
    CHECK_FALSE(finish->isVisible());
    QTest::mouseMove(&video, QPoint(60, 50));
    REQUIRE(QTest::qWaitFor([&] { return !slot->isVisible(); }, 4500));
    QTest::mouseMove(&video, QPoint(100, 50));
    REQUIRE(QTest::qWaitFor([&] { return slot->isVisible(); }));
    REQUIRE(QMetaObject::invokeMethod(controls.get(), "transformScene"));
    CHECK_FALSE(slot->isVisible());
    CHECK(finish->isVisible());
    video.resize(260, 220);
    REQUIRE(QMetaObject::invokeMethod(controls.get(), "maskScene"));
    CHECK_FALSE(slot->isVisible());
    CHECK_FALSE(status->isVisible());
    CHECK_FALSE(finish->isVisible());
    REQUIRE(QMetaObject::invokeMethod(controls.get(), "normalScene"));
    REQUIRE(QTest::qWaitFor([&] { return slot->isVisible() && slot->width() < 260; }));
    CHECK_FALSE(finish->isVisible());
}

TEST_CASE("Mask tools switch between the bottom and top edges and keep clicks off the frame", "[quickpanel][monitor]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQuickWindow window;
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        MaskToolBar {
            monitorController: null
            isClipMonitor: true
            preview: false
            canGenerate: false
            property bool requested: false
            property bool exited: false
            onRequestGeneration: requested = true
            onRequestExit: exited = true
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickItem> tools(qobject_cast<QQuickItem *>(component.createWithInitialProperties({{u"parent"_s, QVariant::fromValue(window.contentItem())}})));
    REQUIRE(tools);
    window.resize(240, 118);
    window.show();
    REQUIRE(QTest::qWaitForWindowExposed(&window));
    auto click = [&](const QString &name) {
        auto *button = tools->findChild<QQuickItem *>(name);
        REQUIRE(button);
        REQUIRE(button->isVisible());
        REQUIRE(button->width() >= 24);
        REQUIRE(window.contentItem()->boundingRect().contains(button->mapRectToScene(button->boundingRect())));
        QTest::mouseClick(&window, Qt::LeftButton, {}, button->mapToScene(button->boundingRect().center()).toPoint());
    };
    CHECK(tools->height() == 48);
    CHECK(tools->y() + tools->height() == window.height() - 6);
    CHECK(tools->x() * 2 + tools->width() == window.width());
    click(u"generateFrames"_s);
    CHECK_FALSE(tools->property("requested").toBool());
    REQUIRE(tools->setProperty("canGenerate", true));
    click(u"generateFrames"_s);
    CHECK(tools->property("requested").toBool());
    click(u"moveBar"_s);
    CHECK(tools->y() == 6);
    click(u"abortMask"_s);
    CHECK(tools->property("exited").toBool());
    window.resize(820, 450);
    tools->setProperty("isClipMonitor", false);
    REQUIRE(QTest::qWaitFor([&] { return tools->y() == 14 && tools->height() == 48; }));
    CHECK(tools->x() * 2 + tools->width() == window.width());
    click(u"moveBar"_s);
    CHECK(tools->y() + tools->height() == window.height() - 14);
    window.resize(160, 180);
    REQUIRE(QTest::qWaitFor([&] { return tools->height() == 76; }));
    click(u"moveBar"_s);
    CHECK(tools->y() == 6);
}

TEST_CASE("Object mask offers the first mask only after setup and routes its click", "[quickpanel][monitor]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQuickWindow window;
    window.resize(300, 420);
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        StackPanel {
            id: inspector
            anchors.fill: parent
            host: masks
            toolbar: null
            stack: null
            transition: null
            mix: null
            pluginSets: null
            masks: QtObject {
                id: controller
                property bool shown: true
                function command(action, value) { item.lastAction = action }
                property var item: MaskPanel {
                    objectName: "maskPanel"
                    property string lastAction
                    host: controller
                    fillColor: "red"
                    strokeColor: "red"
                    strokeWidth: 0
                    message: configured ? "" : "Please configure the SAM2 plugin"
                    action: configured ? "" : "configure"
                }
            }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickItem> inspector(qobject_cast<QQuickItem *>(component.create()));
    REQUIRE(inspector);
    inspector->setParentItem(window.contentItem());
    auto *panel = inspector->findChild<QQuickItem *>(u"maskPanel"_s);
    REQUIRE(panel);
    auto *button = panel->findChild<QQuickItem *>(u"createFirstMask"_s);
    REQUIRE(button);
    window.show();
    REQUIRE(QTest::qWaitForWindowExposed(&window));
    CHECK_FALSE(button->isVisible());
    auto *notice = panel->findChild<QQuickItem *>(u"maskNotice"_s);
    REQUIRE(notice);
    for (int width : {400, 230}) {
        window.resize(width, 420);
        REQUIRE(QTest::qWaitFor([&] { return notice->width() == width - 20 && notice->height() > 0; }));
        const auto box = notice->mapRectToScene(notice->boundingRect());
        CHECK(box.left() >= 8);
        CHECK(box.right() <= width - 8);
        CHECK(box.top() >= 8);
    }
    panel->setProperty("configured", true);
    REQUIRE(QTest::qWaitFor([&] { return button->isVisible() && button->width() == panel->width() && button->height() > 0; }));
    panel->setProperty("busy", true);
    CHECK_FALSE(button->isEnabled());
    panel->setProperty("busy", false);
    REQUIRE(button->isEnabled());
    QTest::mouseClick(&window, Qt::LeftButton, {}, button->mapToScene(button->boundingRect().center()).toPoint());
    CHECK(panel->property("lastAction").toString() == u"add"_s);
    panel->setProperty("creating", true);
    CHECK_FALSE(button->isVisible());
}

TEST_CASE("Opening projects filters archives and keeps selection separate from import", "[quickpanel][files]")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    REQUIRE(QDir(temp.path()).mkdir(u"Folder"_s));
    for (const auto &name : {u"A.wmproj"_s, u"B.wmproj"_s, u"C.zip"_s, u"D.tar.gz"_s, u"E.zip"_s, u"F.mp4"_s}) {
        QFile file(temp.filePath(name));
        REQUIRE(file.open(QIODevice::WriteOnly));
    }
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QSignalSpy warnings(&engine, &QQmlEngine::warnings);
    for (bool multiple : {false, true}) {
        MediaPicker picker({{u"title"_s, u"Open Project"_s}, {u"opening"_s, true}, {u"multiple"_s, multiple}, {u"folder"_s, temp.path()},
                            {u"filters"_s, QStringList{u"Project (*.wmproj)"_s, u"Archive (*.tar.gz *.zip)"_s}}});
        auto view = ProjectDialog::createWindow(&engine, nullptr, u"MediaPickerWindow"_s, &picker);
        REQUIRE(view);
        view->show();
        auto *files = view->findChild<QObject *>(u"files"_s);
        auto *filters = view->findChild<QObject *>(u"fileFilters"_s);
        REQUIRE(files);
        REQUIRE(filters);
        REQUIRE(QTest::qWaitFor([&] { return files->property("count").toInt() == 3; }));
        REQUIRE(QMetaObject::invokeMethod(view.get(), "select", Q_ARG(int, 0), Q_ARG(int, 0)));
        CHECK_FALSE(view->property("canSubmit").toBool());
        REQUIRE(QMetaObject::invokeMethod(view.get(), "select", Q_ARG(int, 1), Q_ARG(int, 0)));
        REQUIRE(view->property("canSubmit").toBool());
        filters->setProperty("currentIndex", 1);
        REQUIRE(QMetaObject::invokeMethod(filters, "activated", Q_ARG(int, 1)));
        CHECK_FALSE(view->property("canSubmit").toBool());
        const auto zip = temp.filePath(u"C.zip"_s);
        REQUIRE(QTest::qWaitFor([&] { return files->property("count").toInt() == 4; }));
        REQUIRE(QMetaObject::invokeMethod(view.get(), "select", Q_ARG(int, 1), Q_ARG(int, 0)));
        REQUIRE(QMetaObject::invokeMethod(view.get(), "select", Q_ARG(int, 2), Q_ARG(int, int(Qt::ShiftModifier))));
        REQUIRE(QMetaObject::invokeMethod(view.get(), "submit"));
        REQUIRE(picker.result());
        QList<QUrl> expected{QUrl::fromLocalFile(temp.filePath(u"D.tar.gz"_s))};
        if (multiple) {
            expected.prepend(QUrl::fromLocalFile(zip));
        }
        CHECK(picker.result()->value(u"urls"_s).value<QList<QUrl>>() == expected);
    }
    CHECK(warnings.isEmpty());
}

TEST_CASE("Media selection keeps mixed files and folders, PNG export and Cancel separate", "[quickpanel][files]")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const QString file = temp.filePath(u"My clip 1.mp4"_s);
    const QString folder = temp.filePath(u"My clips"_s);
    REQUIRE(QDir().mkdir(folder));
    QFile sample(file);
    REQUIRE(sample.open(QIODevice::WriteOnly));
    sample.close();
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QSignalSpy warnings(&engine, &QQmlEngine::warnings);
    const QVariantMap initial{{u"title"_s, u"Import"_s}, {u"folder"_s, temp.path()}, {u"saving"_s, false}, {u"sequence"_s, true},
                              {u"filters"_s, QStringList{u"Clips (*.mp4)"_s}}};
    MediaPicker import(initial);
    auto view = ProjectDialog::createWindow(&engine, nullptr, u"MediaPickerWindow"_s, &import);
    REQUIRE(view);
    view->show();
    auto *files = view->findChild<QObject *>(u"files"_s);
    REQUIRE(files);
    REQUIRE(QTest::qWaitFor([files]() { return files->property("count").toInt() == 2; }));
    REQUIRE(QMetaObject::invokeMethod(view.get(), "select", Q_ARG(int, 0), Q_ARG(int, 0)));
    REQUIRE(QMetaObject::invokeMethod(view.get(), "select", Q_ARG(int, 1), Q_ARG(int, int(Qt::ControlModifier))));
    REQUIRE(QMetaObject::invokeMethod(view.get(), "submit"));
    REQUIRE(import.result());
    const auto selected = import.result()->value(u"urls"_s).value<QList<QUrl>>();
    CHECK(selected == QList<QUrl>{QUrl::fromLocalFile(folder), QUrl::fromLocalFile(file)});
    CHECK(import.result()->value(u"sequence"_s).toBool());
    CHECK_FALSE(import.result()->value(u"flatten"_s).toBool());
    view.reset();

    auto attachments = initial;
    attachments.insert(u"attachments"_s, true);
    MediaPicker chat(attachments);
    view = ProjectDialog::createWindow(&engine, nullptr, u"MediaPickerWindow"_s, &chat);
    REQUIRE(view);
    view->show();
    files = view->findChild<QObject *>(u"files"_s);
    REQUIRE(files);
    REQUIRE(QTest::qWaitFor([files]() { return files->property("count").toInt() == 2; }));
    REQUIRE(QMetaObject::invokeMethod(view.get(), "select", Q_ARG(int, 0), Q_ARG(int, 0)));
    CHECK_FALSE(view->property("canSubmit").toBool());
    REQUIRE(QMetaObject::invokeMethod(view.get(), "select", Q_ARG(int, 1), Q_ARG(int, int(Qt::ShiftModifier))));
    REQUIRE(view->property("canSubmit").toBool());
    REQUIRE(QMetaObject::invokeMethod(view.get(), "submit"));
    REQUIRE(chat.result());
    CHECK(chat.result()->value(u"urls"_s).value<QList<QUrl>>() == QList<QUrl>{QUrl::fromLocalFile(file)});
    view.reset();

    MediaPicker cancelled(initial);
    view = ProjectDialog::createWindow(&engine, nullptr, u"MediaPickerWindow"_s, &cancelled);
    REQUIRE(view);
    view->show();
    view->close();
    CHECK_FALSE(cancelled.result());
    view.reset();

    MediaPicker frame({{u"title"_s, u"Save Image"_s}, {u"folder"_s, temp.path()}, {u"saving"_s, true}, {u"name"_s, u"Frame 01"_s}, {u"extensions"_s, QStringList{u"png"_s}},
                       {u"filters"_s, QStringList{u"Images (*.png)"_s}}, {u"showSource"_s, true}, {u"source"_s, true}});
    view = ProjectDialog::createWindow(&engine, nullptr, u"MediaPickerWindow"_s, &frame);
    REQUIRE(view);
    view->show();
    REQUIRE(QMetaObject::invokeMethod(view.get(), "submit"));
    REQUIRE(frame.result());
    CHECK(frame.result()->value(u"path"_s).toString() == temp.filePath(u"Frame 01.png"_s));
    CHECK(frame.result()->value(u"source"_s).toBool());
    view.reset();
    CHECK(warnings.isEmpty());
}

TEST_CASE("Save As shows the suggested name and returns the final path", "[quickpanel][files]")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    MediaPicker project({{u"title"_s, u"Save Project"_s}, {u"folder"_s, temp.path()}, {u"saving"_s, true},
                         {u"name"_s, u"Project copy"_s}, {u"extensions"_s, QStringList{u"wmproj"_s}}, {u"filters"_s, QStringList{u"Projects (*.wmproj)"_s}}});
    auto view = ProjectDialog::createWindow(&engine, nullptr, u"MediaPickerWindow"_s, &project);
    REQUIRE(view);
    view->show();
    auto *name = view->findChild<QQuickItem *>(u"saveFileName"_s);
    REQUIRE(name);
    REQUIRE(QTest::qWaitFor([name] { return name->isVisible() && name->width() > 0; }));
    CHECK(name->property("text").toString() == u"Project copy"_s);
    REQUIRE(QTest::qWaitForWindowExposed(view.get()));
    name->forceActiveFocus();
    REQUIRE(name->hasActiveFocus());
    QTest::keyClick(view.get(), Qt::Key_Return);
    REQUIRE(QTest::qWaitFor([&project] { return project.result().has_value(); }));
    CHECK(project.result()->value(u"path"_s).toString() == temp.filePath(u"Project copy.wmproj"_s));
    CHECK(project.result()->value(u"filterIndex"_s).toInt() == 0);
}

TEST_CASE("Project Bin zoom is callable from the QML controls", "[quickpanel]")
{
    const auto &meta = Bin::staticMetaObject;
    const int index = meta.indexOfMethod("slotSetIconSize(int)");
    REQUIRE(index >= 0);
    CHECK(meta.method(index).access() == QMetaMethod::Public);
}

TEST_CASE("Menu groups discard temporary entries and retain shared commands", "[quickpanel][menu]")
{
    MenuModel root;
    QAction shared(u"Shared"_s);
    QPointer<MenuModel> child = root.addMenu(u"Tools"_s);
    QPointer<QAction> temporary = child->addAction(u"Temporary"_s);
    child->addAction(&shared);
    child->addAction(&shared);
    child->insertAction(temporary, &shared);
    REQUIRE(child->actions().size() == 2);
    CHECK(child->actions().first() == &shared);
    CHECK(MenuModel::submenu(child->menuAction()) == child);
    CHECK_FALSE(MenuModel::submenu(temporary));
    QSignalSpy received(&root, &MenuModel::triggered);
    shared.trigger();
    REQUIRE(received.count() == 1);
    CHECK(received.first().first().value<QAction *>() == &shared);
    root.clear();
    CHECK_FALSE(child);
    CHECK_FALSE(temporary);
    CHECK(root.isEmpty());
    shared.trigger();
    CHECK(received.count() == 1);
}

#ifdef Q_OS_UNIX
TEST_CASE("Plugin updates install missing packages in the existing environment", "[quickpanel][plugins]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    REQUIRE(QDir(folder.path()).mkdir(u"bin"_s));
    // Substitute only the package checker. Never use the user's interpreter or packages.
    QFile script(folder.filePath(u"check.sh"_s));
    REQUIRE(script.open(QIODevice::WriteOnly));
    script.write(R"(case "$1" in
        --check) echo "Missing: addon" ;;
        --install) echo "$2" > "$0.installed" ;;
        *) exit 1 ;;
    esac)");
    script.close();
    struct Environment : AbstractPythonInterface {
        explicit Environment(const QString &script)
        {
            m_scripts.clear();
            m_scripts.insert(u"checkpackages.py"_s, script);
            addDependency(u"addon"_s, {});
        }
        const QString getVenvPath() override { return QFileInfo(getScript(u"checkpackages.py"_s)).absolutePath(); }
        PythonExec venvPythonExecs(bool) override { return {u"/bin/sh"_s, u"/bin/sh"_s}; }
    } env(script.fileName());
    env.checkDependencies(true, false);
    REQUIRE(env.status() == AbstractPythonInterface::MissingDependencies);
    QSignalSpy finished(&env, &AbstractPythonInterface::scriptFinished);
    REQUIRE(env.checkVenv(false, true));
    REQUIRE(QTest::qWaitFor([&] { return !finished.isEmpty(); }));
    REQUIRE(QFileInfo::exists(script.fileName()));
    QFile installed(script.fileName() + u".installed"_s);
    REQUIRE(installed.open(QIODevice::ReadOnly));
    CHECK(installed.readAll().trimmed() == "addon");
}
#endif

TEST_CASE("Plugin prompts use a single command or a named submenu", "[quickpanel][menu]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    QFile entry(folder.filePath(u"entry.py"_s));
    REQUIRE(entry.open(QIODevice::WriteOnly));
    entry.close();
    const auto readPlugin = [&](const QByteArray &commands) {
        QFile manifest(folder.filePath(u"plugin.json"_s));
        REQUIRE(manifest.open(QIODevice::WriteOnly));
        manifest.write(R"({"manifest_version":1,"id":"draft","name":"Draft","version":"1.0","kind":"local","target":"prompt","entry":"entry.py","prompts":[)");
        manifest.write(commands);
        manifest.write("]}");
        manifest.close();
        return PluginManifest::fromDir(folder.path(), false);
    };
    const QByteArray first = R"({"id":"one","title":"Create","text":"Create a scene.","hint":"Describe the action."})";
    const QByteArray second = R"({"id":"two","title":"Edit","text":"Edit the scene."})";
    CHECK_FALSE(readPlugin({}).isValid());
    CHECK_FALSE(readPlugin(first + ',' + first).isValid());
    CHECK_FALSE(readPlugin(R"({"id":"one","title":"Create","text":" "})").isValid());
    for (const int count : {1, 2}) {
        const auto plugin = readPlugin(count == 1 ? first : first + ',' + second);
        REQUIRE(plugin.isValid());
        REQUIRE(plugin.prompts().size() == count);
        CHECK(plugin.prompts().first().hint == u"Describe the action.");
        CHECK(PluginEffects::declaredActions(plugin) == count);
        CHECK_FALSE(plugin.isGenerator());
        MenuModel menu;
        QString draft;
        QList<PluginEffects::MenuEntry> commands;
        for (const auto &prompt : plugin.prompts()) {
            commands.append(PluginEffects::MenuEntry{prompt.title, [&, text = prompt.text] { draft = text; }, prompt.id});
        }
        auto *item = PluginEffects::addToMenu(&menu, plugin, commands);
        REQUIRE(item);
        CHECK(item->text() == plugin.name());
        auto *branch = MenuModel::submenu(item);
        if (count == 1) {
            CHECK_FALSE(branch);
            item->trigger();
            CHECK(draft == u"Create a scene.");
        } else {
            REQUIRE(branch);
            REQUIRE(branch->actions().size() == count);
            CHECK(branch->actions().last()->text() == u"Edit");
            branch->actions().last()->trigger();
            CHECK(draft == u"Edit the scene.");
        }
    }
}

TEST_CASE("Plugin menus replace dynamic groups without removing built-in commands", "[quickpanel][menu]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    QFile manifest(folder.filePath(u"plugin.json"_s));
    REQUIRE(manifest.open(QIODevice::WriteOnly));
    manifest.write(R"({"manifest_version":1,"id":"menu-test","name":"Menu test","version":"1.0","kind":"local","target":"video","entry":"entry.py",
        "previews":{"example":{"image":"sample.jpg","before":"../outside.png","video":"example.webm",
            "inputs":["sample.jpg","../outside.png","https://example.org/a.jpg"],
            "more":[{"image":"sample.jpg","before":"sample.jpg","comparison":"example.webm"},{"image":"missing.jpg"}]},"broken":{"image":"missing.jpg"},"url":{"audio":"https://example.org/a.wav"}}})");
    manifest.close();
    QFile entry(folder.filePath(u"entry.py"_s));
    REQUIRE(entry.open(QIODevice::WriteOnly));
    entry.close();
    QFile sample(folder.filePath(u"sample.jpg"_s));
    REQUIRE(sample.open(QIODevice::WriteOnly));
    sample.close();
    QFile video(folder.filePath(u"example.webm"_s));
    REQUIRE(video.open(QIODevice::WriteOnly));
    video.close();
    const auto plugin = PluginManifest::fromDir(folder.path(), false);
    REQUIRE(plugin.isValid());

    MenuModel root;
    auto *original = root.addAction(u"Built-in"_s);
    int calls = 0;
    CHECK(plugin.preview(u"broken"_s).isEmpty());
    CHECK(plugin.preview(u"url"_s).isEmpty());
    const PluginEffects::MenuEntry first{u"First"_s, [&] { ++calls; }, u"example"_s};
    const PluginEffects::MenuEntry second{u"Second"_s, [&] { calls += 10; }};
    const auto dynamic = u"ai_plugin_dynamic"_s;
    for (int visit = 0; visit < 2; ++visit) {
        root.addSeparator()->setObjectName(dynamic);
        auto *item = PluginEffects::addToMenu(&root, plugin, {first, second});
        REQUIRE(item);
        item->setObjectName(dynamic);
        QPointer<MenuModel> branch = MenuModel::submenu(item);
        REQUIRE(branch);
        REQUIRE(branch->actions().size() == 2);
        const auto preview = branch->actions().first()->property("example").toMap();
        CHECK(preview.value(u"image"_s).toUrl().toLocalFile() == QFileInfo(sample).canonicalFilePath());
        CHECK_FALSE(preview.contains(u"before"_s));
        CHECK(preview.value(u"video"_s).toUrl().toLocalFile() == QFileInfo(video).canonicalFilePath());
        CHECK(preview.value(u"inputs"_s).toList().size() == 1);
        const auto more = preview.value(u"more"_s).toList();
        REQUIRE(more.size() == 1);
        CHECK(more.first().toMap().value(u"comparison"_s).toUrl().toLocalFile() == QFileInfo(video).canonicalFilePath());
        auto *plain = branch->actions().last();
        CHECK(plain->property("example").toMap().isEmpty());
        CHECK(plain->property("pluginTitle").toString() == second.text);
        CHECK(plain->property("pluginKind").toString() == u"local");
        CHECK(plain->property("pluginName").toString() == plugin.name());
        CHECK(plain->property("pluginIcon").canConvert<QIcon>());
        branch->actions().first()->trigger();
        CHECK(calls == visit + 1);
        PluginEffects::clearMenuEntries(&root, dynamic);
        CHECK_FALSE(branch);
        REQUIRE(root.actions().size() == 1);
        CHECK(root.actions().first() == original);
    }
    auto *single = PluginEffects::addToMenu(&root, plugin, {second});
    REQUIRE(single);
    CHECK_FALSE(MenuModel::submenu(single));
    CHECK(single->text() == plugin.name());
    CHECK(single->property("pluginTitle").toString() == second.text);
    CHECK(single->property("pluginKind").toString() == u"local");
    single->trigger();
    CHECK(calls == 12);
}

TEST_CASE("XMLGUI action lists stay in sync with the Quick model", "[quickpanel][menu]")
{
    QMenu native;
    auto *original = native.addAction(u"Original"_s);
    auto *group = KdeMenus::fromNative(&native);
    REQUIRE(group);
    CHECK(KdeMenus::forAction(native.menuAction()) == group);
    QAction first(u"First"_s);
    native.insertAction(original, &first);
    REQUIRE(group->actions().size() == 2);
    CHECK(group->actions().first() == &first);
    native.removeAction(&first);
    REQUIRE(group->actions().size() == 1);
    CHECK(group->actions().first() == original);
    native.clear();
    CHECK(group->isEmpty());
    auto *branch = native.addMenu(u"Dynamic"_s);
    auto *child = MenuModel::submenu(branch->menuAction());
    REQUIRE(child);
    QObject::connect(branch, &QMenu::aboutToShow, branch, [branch] {
        branch->clear();
        branch->addAction(u"New command"_s);
    });
    QuickMenu presenter(group);
    CHECK(presenter.prepare(child).size() == 1);
    CHECK(presenter.prepare(child).size() == 1);
    QSignalSpy hidden(branch, &QMenu::aboutToHide);
    presenter.dismissed(child);
    CHECK(hidden.count() == 1);
    delete branch;
    CHECK(group->isEmpty());
}

TEST_CASE("Menus contrast with light windows and follow dark palettes after attachment", "[quickpanel][palette]")
{
    QQmlEngine engine;
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        Window {
            id: host
            visible: true
            width: 440
            height: 240
            palette.window: "#141414"
            palette.windowText: "#eeeeee"
            EditorDialog { id: dialog }
            EditorPopup { id: popup }
            EditorMenu { id: menu }
            function matchesWindow() {
                const dark = host.palette.window.hslLightness < 0.5
                return Qt.colorEqual(menu.palette.window, dark ? host.palette.window : "#202020")
                    && Qt.colorEqual(menu.palette.windowText, dark ? host.palette.windowText : "#ffffff")
                    && [dialog, popup].every(item =>
                        Qt.colorEqual(item.palette.window, host.palette.window)
                        && Qt.colorEqual(item.palette.windowText, host.palette.windowText))
            }
            function changeTheme() {
                host.palette.window = "#fafafa"
                host.palette.windowText = "#272727"
            }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickWindow> window(qobject_cast<QQuickWindow *>(component.create()));
    REQUIRE(window);
    REQUIRE(QTest::qWaitForWindowExposed(window.get()));
    auto matchesWindow = [&] {
        QVariant matches;
        return QMetaObject::invokeMethod(window.get(), "matchesWindow", Q_RETURN_ARG(QVariant, matches)) && matches.toBool();
    };
    REQUIRE(QTest::qWaitFor(matchesWindow, 1000));
    REQUIRE(QMetaObject::invokeMethod(window.get(), "changeTheme"));
    REQUIRE(QTest::qWaitFor(matchesWindow, 1000));
}

TEST_CASE("A highlighted device uses the selection background and activates its value", "[quickpanel][palette]")
{
    QQmlEngine engine;
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        Window {
            id: frame
            visible: true
            width: 440
            height: 240
            property alias choice: device
            property string selected: ""
            EditorComboBox {
                id: device
                width: parent.width
                model: [{label: "Automatic", value: "auto"}, {label: "Graphics card", value: "gpu"}]
                textRole: "label"
                valueRole: "value"
                palette.light: "#e6e6e6"
                palette.highlight: "#126746"
                palette.highlightedText: "#ffffff"
                onActivated: frame.selected = currentValue
            }
            function openList() { device.popup.open() }
            function checkSelection() {
                const row = device.popup.contentItem.itemAtIndex(1)
                return !!row && row.highlighted && row.text === "Graphics card"
                    && Qt.colorEqual(row.background.color, device.palette.highlight)
                    && Qt.colorEqual(row.palette.highlightedText, device.palette.highlightedText)
            }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickWindow> window(qobject_cast<QQuickWindow *>(component.create()));
    REQUIRE(window);
    REQUIRE(QTest::qWaitForWindowExposed(window.get()));
    auto *choice = window->property("choice").value<QQuickItem *>();
    REQUIRE(choice);
    choice->forceActiveFocus();
    REQUIRE(QMetaObject::invokeMethod(window.get(), "openList"));
    QTest::keyClick(window.get(), Qt::Key_Down);
    REQUIRE(QTest::qWaitFor([&] {
        QVariant selected;
        return QMetaObject::invokeMethod(window.get(), "checkSelection", Q_RETURN_ARG(QVariant, selected)) && selected.toBool();
    }, 1000));
    QTest::keyClick(window.get(), Qt::Key_Return);
    CHECK(window->property("selected").toString() == u"gpu"_s);
}

static void clickPanelItem(QQuickWindow *window, QQuickItem *item)
{
    REQUIRE(item);
    REQUIRE(item->window() == window);
    const QPoint pos = item->mapToScene(item->boundingRect().center()).toPoint();
    REQUIRE(window->contentItem()->contains(pos));
    QTest::mouseMove(window, pos);
    QTest::mouseClick(window, Qt::LeftButton, Qt::NoModifier, pos);
}

static QQuickItem *panelChoice(QQuickWindow *window, const QString &text)
{
    for (auto *item : window->findChildren<QQuickItem *>()) {
        if (item->isVisible() && item->property("currentText").toString() == text) {
            return item;
        }
    }
    return nullptr;
}

static void selectPanelChoice(QQuickWindow *window, QQuickItem *combo, int index)
{
    clickPanelItem(window, combo);
    auto *popup = combo->property("popup").value<QObject *>();
    REQUIRE(popup);
    REQUIRE(QTest::qWaitFor([&] { return popup->property("opened").toBool(); }));
    // The popup can report opened before the overlay has processed its first frame.
    QSignalSpy frame(window, &QQuickWindow::afterAnimating);
    window->update();
    REQUIRE(frame.wait(1500));
    auto *list = popup->property("contentItem").value<QQuickItem *>();
    REQUIRE(list);
    QQuickItem *row = nullptr;
    REQUIRE(QTest::qWaitFor([&] {
        return QMetaObject::invokeMethod(list, "itemAtIndex", Q_RETURN_ARG(QQuickItem *, row), Q_ARG(int, index)) && row && row->window()
            && list->contains(row->mapToItem(list, row->boundingRect().center()));
    }));
    // Sending events directly to a separate popup bypasses the panel's mouse grab.
    clickPanelItem(window, row);
    REQUIRE(QTest::qWaitFor([&] { return !popup->property("visible").toBool(); }));
}

TEST_CASE("Effect choices commit a mouse selection through the panel window", "[quickpanel][effects]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        Window {
            id: panel
            visible: true
            width: 320
            height: 260
            property int commits: 0
            property alias selected: parameter.selected
            function command(action, row) {
                if (action === "select") {
                    parameter.selected = row
                    ++commits
                }
            }
            EffectParameter {
                id: parameter
                host: panel
                kind: "choice"
                label: "Interpolation"
                comment: ""
                width: parent.width
                anchors.bottom: parent.bottom
                choices: ["Nearest", "Trilinear", "Tetrahedral"].map(text => ({text, image: "", hint: ""}))
                selected: 2
            }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickWindow> window(qobject_cast<QQuickWindow *>(component.create()));
    REQUIRE(window);
    REQUIRE(QTest::qWaitForWindowExposed(window.get()));
    auto *combo = panelChoice(window.get(), u"Tetrahedral"_s);
    for (int index : {0, 1}) {
        selectPanelChoice(window.get(), combo, index);
        CHECK(window->property("commits").toInt() == index + 1);
        CHECK(window->property("selected").toInt() == index);
        CHECK(combo->property("currentIndex").toInt() == index);
    }
    window->setProperty("selected", 2);
    CHECK(combo->property("currentText").toString() == u"Tetrahedral"_s);
}

TEST_CASE("Composition and recording choices send the clicked value", "[quickpanel][effects][monitor]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        Window {
            id: panel
            width: 420
            height: 460
            visible: true
            property var tool: ({visible: false, enabled: true, checked: false, text: "", toolTip: "", trigger: () => {}})
            property string action
            property var value
            function command(name, data) { action = name; value = data }
            function formatFrame(frame, offset) { return "00:00:00:00" }
            Column {
                width: parent.width
                spacing: 24
                StackToolbar {
                    width: parent.width
                    host: panel
                    groups: panel.tool
                    sameOnly: panel.tool
                    split: panel.tool
                    stack: panel.tool
                    mask: panel.tool
                    save: panel.tool
                    help: panel.tool
                    timeline: panel.tool
                    transitions: [{label: "Dissolve", id: "dissolve"}, {label: "Wipe", id: "wipe"}]
                    compositionId: "dissolve"
                    switchVisible: true
                }
                CompositionControls {
                    width: parent.width
                    host: panel
                    mix: false
                    tracks: [{name: "V1", id: 7}, {name: "V2", id: 9}]
                    track: 7
                }
                MonitorRecording {
                    width: parent.width
                    preview: panel.tool
                    switchAction: panel.tool
                    devices: ["Mic A", "Mic B"]
                    audioIndex: 0
                    device: 0
                    volume: 50
                    onAudioEdited: name => panel.command("audio", name)
                    onVideoEdited: index => panel.command("video", index)
                }
            }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickWindow> window(qobject_cast<QQuickWindow *>(component.create()));
    REQUIRE(window);
    REQUIRE(QTest::qWaitForWindowExposed(window.get()));
    const auto checkChoice = [&](const QString &initial, const QString &action, const QVariant &value) {
        INFO(initial.toStdString());
        selectPanelChoice(window.get(), panelChoice(window.get(), initial), 1);
        CHECK(window->property("action").toString() == action);
        CHECK(window->property("value") == value);
    };
    checkChoice(u"Dissolve"_s, u"transition"_s, u"wipe"_s);
    checkChoice(u"V1"_s, u"track"_s, 9);
    checkChoice(u"Mic A"_s, u"audio"_s, u"Mic B"_s);
    checkChoice(i18n("Webcam"), u"video"_s, 1);
}

TEST_CASE("Effect presets have a clickable row and load the selected preset", "[quickpanel][effects][menu]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        Window {
            id: panel
            width: 400
            height: 420
            visible: true
            property var presets: ["Warm", "Cool"]
            property string currentPreset: "Warm"
            function refreshPresets() {}
            function slotLoadPreset(name) { currentPreset = name }
            EffectPresetButton { objectName: "presetButton"; backend: panel }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickWindow> window(qobject_cast<QQuickWindow *>(component.create()));
    REQUIRE(window);
    REQUIRE(QTest::qWaitForWindowExposed(window.get()));
    clickPanelItem(window.get(), window->findChild<QQuickItem *>(u"presetButton"_s));
    QQuickItem *row = nullptr;
    REQUIRE(QTest::qWaitFor([&] {
        for (auto *item : window->findChildren<QQuickItem *>()) {
            if (item->property("checkable").toBool() && item->property("text").toString() == u"Cool"_s && item->window() && item->isVisible()) {
                row = item;
                return true;
            }
        }
        return false;
    }));
    REQUIRE(row->width() >= row->implicitWidth());
    clickPanelItem(row->window(), row);
    CHECK(window->property("currentPreset").toString() == u"Cool"_s);
}

TEST_CASE("A command over the timeline does not seek the track underneath", "[quickpanel][menu][pointer]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQuickWindow window;
    window.resize(660, 420);
    QQmlComponent surface(&engine);
    surface.setData(R"(
        import QtQuick
        MouseArea {
            width: 660; height: 420
            property int frame: 77
            onPressed: mouse => frame = Math.round(mouse.x)
        }
    )", QUrl());
    std::unique_ptr<QQuickItem> track(qobject_cast<QQuickItem *>(surface.create()));
    REQUIRE(track);
    track->setParentItem(window.contentItem());
    window.show();
    REQUIRE(QTest::qWaitForWindowExposed(&window));
    MenuModel menu;
    QAction *command = nullptr;
    SECTION("Cut Clip")
    {
        command = menu.addAction(u"Cut Clip"_s);
    }
    SECTION("Markers submenu")
    {
        command = menu.addMenu(u"Markers"_s)->addAction(u"Add Marker"_s);
    }
    REQUIRE(command);
    command->setObjectName(u"trackCommand"_s);
    int frame = -1;
    QObject::connect(command, &QAction::triggered, &window, [&] { frame = track->property("frame").toInt(); });
    auto *popup = QuickMenu::popup(&menu, track.get(), track->mapToGlobal({160, 160}));
    REQUIRE(popup);
    REQUIRE(QTest::qWaitFor([&] { return popup->property("opened").toBool(); }));
    if (menu.actions().first() != command) {
        auto *content = popup->property("contentItem").value<QQuickItem *>();
        REQUIRE(content);
        QTest::keyClick(content->window(), Qt::Key_Down);
        QTest::keyClick(content->window(), Qt::Key_Right);
    }
    QQuickItem *row = nullptr;
    REQUIRE(QTest::qWaitFor([&] {
        row = popup->findChild<QQuickItem *>(u"trackCommand"_s);
        return row && row->window() && row->isVisible();
    }));
    const auto point = window.mapFromGlobal(row->mapToGlobal(row->boundingRect().center()).toPoint());
    REQUIRE(track->contains(point));
    auto *menuWindow = row->window();
    REQUIRE(menuWindow);
    const auto menuPoint = row->mapToScene(row->boundingRect().center()).toPoint();
    QTest::mousePress(menuWindow, Qt::LeftButton, Qt::NoModifier, menuPoint);
    if (menuWindow != &window) {
        // Replay the extra owner-window delivery observed with an X11 popup grab.
        QMouseEvent replay(QEvent::MouseButtonPress, point, window.mapToGlobal(point), Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
        QCoreApplication::sendEvent(&window, &replay);
    }
    QTest::mouseRelease(menuWindow, Qt::LeftButton, Qt::NoModifier, menuPoint);
    REQUIRE(QTest::qWaitFor([&] { return frame >= 0; }));
    CHECK(frame == 77);
    CHECK(track->property("frame").toInt() == 77);
    QTest::mouseClick(&window, Qt::LeftButton, Qt::NoModifier, {111, 120});
    CHECK(track->property("frame").toInt() == 111);
}

TEST_CASE("Menu actions can open a modal dialog and replace their menu host", "[quickpanel][menu]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQuickWindow window;
    window.resize(640, 420);
    QQmlComponent surface(&engine);
    surface.setData("import QtQuick\nItem { width: 640; height: 420 }", QUrl());
    std::unique_ptr<QObject> owner(surface.create());
    auto *anchor = qobject_cast<QQuickItem *>(owner.get());
    REQUIRE(anchor);
    anchor->setParentItem(window.contentItem());
    window.show();
    REQUIRE(QTest::qWaitForWindowExposed(&window));

    MenuModel menu;
    QAction *command = nullptr;
    SECTION("Settings opens Manage Cached Data directly")
    {
        command = menu.addAction(u"Manage Cached Data"_s);
    }
    SECTION("Open Recent opens a missing project from a submenu")
    {
        command = menu.addMenu(u"Open Recent"_s)->addAction(u"Missing.wmproj"_s);
    }
    REQUIRE(command);
    command->setObjectName(u"modalCommand"_s);
    QPointer<QObject> popup = QuickMenu::popup(&menu, anchor, anchor->mapToGlobal({12, 12}));
    REQUIRE(popup);
    REQUIRE(QTest::qWaitFor([&] { return popup->property("opened").toBool(); }));
    auto *content = popup->property("contentItem").value<QQuickItem *>();
    REQUIRE(content);
    REQUIRE(content->window());
    QTest::keyClick(content->window(), Qt::Key_Down);
    if (menu.actions().first() != command) {
        QTest::keyClick(content->window(), Qt::Key_Right);
    }
    auto entry = [&] { return popup->findChild<QQuickItem *>(u"modalCommand"_s); };
    REQUIRE(QTest::qWaitFor([&] { return entry() && entry()->hasActiveFocus(); }));
    bool finished = false;
    bool closedBeforeCommand = false;
    QSignalSpy triggered(command, &QAction::triggered);
    QObject::connect(command, &QAction::triggered, &window, [&] {
        closedBeforeCommand = !popup || !popup->property("visible").toBool();
        // Like a modal error prompt, process events while the command is running.
        QEventLoop modal;
        QTimer::singleShot(0, &modal, [&] {
            owner.reset();
            modal.quit();
        });
        modal.exec();
        finished = true;
    });
    auto *row = entry();
    REQUIRE(row->window());
    QTest::mouseClick(row->window(), Qt::LeftButton, Qt::NoModifier, row->mapToScene(row->boundingRect().center()).toPoint());
    REQUIRE(QTest::qWaitFor([&] { return finished; }));
    CHECK(closedBeforeCommand);
    CHECK_FALSE(popup);
    CHECK(triggered.count() == 1);
}

TEST_CASE("Quick menus refresh their commands, preserve shortcuts and deliver one trigger", "[quickpanel]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQuickWindow window;
    window.resize(640, 420);
    QQmlComponent surface(&engine);
    surface.setData("import QtQuick\nItem { width: 640; height: 420 }", QUrl());
    std::unique_ptr<QObject> owner(surface.create());
    auto *anchor = qobject_cast<QQuickItem *>(owner.get());
    REQUIRE(anchor);
    anchor->setParentItem(window.contentItem());
    window.show();
    REQUIRE(QTest::qWaitForWindowExposed(&window));

    MenuModel source;
    source.addSeparator();
    source.addAction(u"Hidden"_s)->setVisible(false);
    auto *toggle = source.addAction(u"Show Date"_s);
    toggle->setObjectName(u"showDate"_s);
    toggle->setCheckable(true);
    toggle->setShortcut(QKeySequence(Qt::CTRL | Qt::Key_D));
    source.addSeparator();
    source.addSeparator();
    auto *submenu = source.addMenu(u"View Mode"_s);
    submenu->addAction(u"List"_s)->setObjectName(u"listMode"_s);
    source.addSeparator();
    QSignalSpy shown(&source, &MenuModel::aboutToShow);
    QSignalSpy hidden(&source, &MenuModel::aboutToHide);
    QSignalSpy invoked(toggle, &QAction::triggered);
    QSignalSpy forwarded(&source, &MenuModel::triggered);
    const auto open = [&] {
        QuickMenu::popup(&source, anchor, anchor->mapToGlobal({10, 10}));
        auto *view = anchor->findChild<QObject *>(u"commandMenu"_s);
        REQUIRE(view);
        REQUIRE(QTest::qWaitFor([view] { return view->property("opened").toBool(); }));
        CHECK_FALSE(QApplication::activePopupWidget());
        return QPointer<QObject>(view);
    };
    auto view = open();
    CHECK(view->property("count").toInt() == 3);
    auto *presenter = source.findChild<QuickMenu *>();
    REQUIRE(presenter);
    CHECK(presenter->shortcut(toggle) == toggle->shortcut().toString(QKeySequence::NativeText));
    auto *item = view->findChild<QQuickItem *>(u"showDate"_s);
    REQUIRE(item);
    REQUIRE(item->window());
    QTest::mouseClick(item->window(), Qt::LeftButton, Qt::NoModifier, item->mapToScene(item->boundingRect().center()).toPoint());
    REQUIRE(QTest::qWaitFor([&view] { return !view; }));
    CHECK(toggle->isChecked());
    CHECK(invoked.count() == 1);
    CHECK(forwarded.count() == 1);
    // A menu opened after a hover must never reuse the previous popup's focused item.
    constexpr int repeat = 6;
    toggle->setText(u"Show modification date in the project bin"_s);
    for (int attempt = 0; attempt < repeat; ++attempt) {
        view = open();
        auto *row = view->findChild<QQuickItem *>(u"showDate"_s);
        REQUIRE(row);
        auto *caption = row->findChild<QQuickItem *>(u"menuCaption"_s);
        REQUIRE(caption);
        REQUIRE(row->window());
        QTest::mouseMove(row->window(), QPoint(1, 1));
        QTest::mouseMove(row->window(), row->mapToScene(row->boundingRect().center()).toPoint());
        REQUIRE(QTest::qWaitFor([row] { return row->property("highlighted").toBool(); }));
        CHECK_FALSE(caption->property("truncated").toBool());
        auto *background = row->property("background").value<QQuickItem *>();
        REQUIRE(background);
        const auto fill = background->property("color").value<QColor>();
        CHECK(fill.alpha() == 255);
        const auto ink = caption->property("color").value<QColor>();
        CHECK(qAbs(ink.lightness() - fill.lightness()) > 60);
        QTest::keyClick(row->window(), Qt::Key_Escape);
        REQUIRE(QTest::qWaitFor([&view] { return !view; }));
    }
    QObject::connect(&source, &MenuModel::aboutToShow, toggle, [toggle] { toggle->setVisible(false); });
    view = open();
    CHECK(view->property("count").toInt() == 1);
    auto *content = view->property("contentItem").value<QQuickItem *>();
    REQUIRE(content);
    REQUIRE(content->window());
    QTest::keyClick(content->window(), Qt::Key_Down);
    for (int visit = 0; visit < 2; ++visit) {
        QTest::keyClick(content->window(), Qt::Key_Right);
        const auto findItem = [&view] { return view->findChild<QQuickItem *>(u"listMode"_s); };
        REQUIRE(QTest::qWaitFor([&] { return findItem() && findItem()->hasActiveFocus(); }));
        QPointer<QQuickItem> current = findItem();
        QTest::keyClick(current->window(), Qt::Key_Left);
        REQUIRE(QTest::qWaitFor([&] { return !current; }));
        REQUIRE(view);
        CHECK(view->property("opened").toBool());
    }
    QTest::keyClick(content->window(), Qt::Key_Escape);
    REQUIRE(QTest::qWaitFor([&view] { return !view; }));
    CHECK(shown.count() == 2 + repeat);
    CHECK(hidden.count() == 2 + repeat);
    CHECK(invoked.count() == 1);
}

TEST_CASE("Editor commands follow the Quick window without a widget host", "[quickpanel][commands]")
{
    EditorCommands commands;
    auto *collection = commands.actionCollection();
    REQUIRE(collection->parentGUIClient() == &commands);
    CHECK(commands.xmlFile() == u"ui.rc"_s);
    QQuickWindow window;
    window.resize(400, 200);
    window.show();
    window.requestActivate();
    REQUIRE(QTest::qWaitForWindowActive(&window));
    const auto bindings = [&] { return window.findChildren<QShortcut *>().size(); };
    const auto initial = bindings();
    QAction first(u"&Original"_s, nullptr);
    commands.add(u"sample"_s, &first, Qt::Key_X, u"monitor"_s);
    commands.bindShortcuts(&window);
    commands.bindShortcuts(&window);
    REQUIRE(bindings() == initial + 1);
    CHECK(commands.categoryActions(u"monitor"_s).contains(&first));
    CHECK(commands.mappableActions().value(u"Original"_s) == u"sample"_s);
    const auto matches = commands.search(u"  orgnl  "_s);
    REQUIRE(matches.size() == 1);
    CHECK(matches.first().toMap().value(u"command"_s).value<QAction *>() == &first);
    CHECK(matches.first().toMap().value(u"label"_s).toString() == u"Original"_s);
    CHECK(commands.search(u"absent"_s).isEmpty());
    QSignalSpy calls(&first, &QAction::triggered);
    QTest::keyClick(&window, Qt::Key_X);
    CHECK(calls.count() == 1);
    first.setEnabled(false);
    CHECK(commands.search({}).isEmpty());
    QTest::keyClick(&window, Qt::Key_X);
    first.setEnabled(true);
    first.setVisible(false);
    CHECK(commands.search({}).isEmpty());
    QTest::keyClick(&window, Qt::Key_X);
    first.setVisible(true);
    CHECK(calls.count() == 1);

    first.setShortcuts({QKeySequence(Qt::Key_Y), QKeySequence(Qt::Key_Z)});
    CHECK(commands.shortcuts().value(u"sample"_s) == first.shortcuts());
    calls.clear();
    const QKeyEvent keypad(QEvent::KeyPress, Qt::Key_Z, Qt::KeypadModifier);
    CHECK(commands.triggerMonitorShortcut(keypad));
    CHECK(calls.count() == 1);
    first.setEnabled(false);
    CHECK_FALSE(commands.triggerMonitorShortcut(keypad));
    CHECK(calls.count() == 1);
    first.setEnabled(true);

    calls.clear();
    QTest::keyClick(&window, Qt::Key_X);
    CHECK(calls.isEmpty());
    QTest::keyClick(&window, Qt::Key_Y);
    QTest::keyClick(&window, Qt::Key_Z);
    CHECK(calls.count() == 2);

    REQUIRE(collection->takeAction(&first) == &first);
    CHECK(commands.mappableActions().isEmpty());
    REQUIRE(QTest::qWaitFor([&] { return bindings() == initial; }));
    QAction second(u"Replacement"_s, nullptr);
    commands.add(u"sample"_s, &second, Qt::Key_X);
    QSignalSpy replacement(&second, &QAction::triggered);
    REQUIRE(QTest::qWaitFor([&] { return bindings() == initial + 1; }));
    QTest::keyClick(&window, Qt::Key_X);
    CHECK(replacement.count() == 1);
    CHECK(calls.count() == 2);
    second.setShortcuts({});
    CHECK(bindings() == initial);
    CHECK(commands.shortcuts().value(u"sample"_s).isEmpty());
    commands.bindShortcuts(nullptr);
    second.setShortcut(Qt::Key_X);
    CHECK(bindings() == initial);
}

TEST_CASE("Offline libraries separate file types and preserve originals", "[quickpanel][resources]")
{
    QTemporaryDir dir;
    REQUIRE(dir.isValid());
    const auto token = QFileInfo(dir.path()).fileName();
    const bool wasTesting = QStandardPaths::isTestModeEnabled();
    QStandardPaths::setTestModeEnabled(true);
    QStringList installed;
    const auto cleanup = qScopeGuard([&] {
        for (const auto &path : std::as_const(installed)) {
            QFile::remove(path);
        }
        QStandardPaths::setTestModeEnabled(wasTesting);
    });

    const auto source = [&dir](const QString &name, const QByteArray &data) {
        QFile file(dir.filePath(name));
        REQUIRE(file.open(QIODevice::WriteOnly));
        REQUIRE(file.write(data) == data.size());
        return file.fileName();
    };
    const auto checkImport = [&](ResourceKind kind, const QString &file, const QString &folder, const QString &name) {
        LocalResources library(kind);
        const auto base = kind == ResourceKind::Shortcuts || kind == ResourceKind::Effects
            ? QStandardPaths::AppDataLocation : QStandardPaths::AppLocalDataLocation;
        const auto target = QStandardPaths::writableLocation(base) + u'/' + folder + u'/' + name;
        REQUIRE_FALSE(QFile::exists(target));
        const auto error = library.importFile(file);
        INFO(error.toStdString());
        REQUIRE(error.isEmpty());
        installed << target;
        CHECK(QFile::exists(target));
        CHECK(library.files().contains(name));
        CHECK_FALSE(library.importFile(file).isEmpty());
        library.remove(u"../"_s + name);
        CHECK(QFile::exists(target));
        CHECK(QFile::exists(file));
    };
    const auto xml = token + u".xml"_s;
    const auto cube = token + u".cube"_s;
    const auto title = token + u".kdenlivetitle"_s;
    const auto wipe = token + u".png"_s;
    const auto effect = source(xml, R"(<effect tag="volume" id="user-volume" type="customAudio"/>)");
    checkImport(ResourceKind::Effects, effect, u"effect-templates"_s, xml);
    LocalResources presets(ResourceKind::RenderPresets);
    CHECK_FALSE(presets.importFile(effect).isEmpty());
    const QByteArray profile = R"(<profiles version="1"><profile name="Test" extension="mp4" args="f=mp4"/></profiles>)";
    for (const auto &reserved : {u"profiles.xml"_s, u"customprofiles.xml"_s}) {
        CHECK_FALSE(presets.importFile(source(reserved, profile)).isEmpty());
    }
    checkImport(ResourceKind::RenderPresets, source(xml, profile), u"export"_s, xml);
    checkImport(ResourceKind::Titles, source(title, "<kdenlivetitle/>"), u"titles"_s, title);
    checkImport(ResourceKind::Luts, source(cube, "LUT_3D_SIZE 2\n0 0 0\n"), u"luts"_s, cube);
    LocalResources wipes(ResourceKind::Wipes);
    CHECK_FALSE(wipes.importFile(source(wipe, "not an image")).isEmpty());
    QImage image(8, 8, QImage::Format_Grayscale8);
    image.fill(Qt::black);
    REQUIRE(image.save(dir.filePath(wipe)));
    checkImport(ResourceKind::Wipes, dir.filePath(wipe), u"lumas/HD"_s, wipe);
    checkImport(ResourceKind::Shortcuts, source(token + u".shortcuts"_s, "[Shortcuts]\nfile_open=Ctrl+O\n"), u"shortcuts"_s, token);
    LocalResources schemes(ResourceKind::Shortcuts, token);
    CHECK(schemes.isActive(token));
    schemes.remove(token);
    CHECK(schemes.files().contains(token));
    CHECK_FALSE(schemes.importFile(source(u"Default"_s, "[Shortcuts]\nfile_open=Ctrl+O\n")).isEmpty());
}

TEST_CASE("Asset help resolves known pages and falls back to a manual section", "[quickpanel][resources]")
{
    const auto url = AssetListWidget::buildLink(u"opencv.tracker"_s, AssetListType::Video);
    CHECK(url.endsWith(u"/motion_tracker.html"));
    CHECK(AssetListWidget::buildLink(u"unknown"_s, AssetListType::Video).endsWith(u"/effects_and_filters.html"));
    CHECK(AssetListWidget::buildLink(u"unknown"_s, AssetListType::VideoTransition).endsWith(u"/compositing.html"));
    CHECK(AssetListWidget::buildLink(u"luma01.pgm"_s, AssetListType::LumaTransition).isEmpty());
}

TEST_CASE("Media file previews preserve extensions and reject ambiguous destinations", "[quickpanel][media]")
{
    QTemporaryDir dir;
    REQUIRE(dir.isValid());
    const auto item = [&dir](const QString &name) { return KFileItem(QUrl::fromLocalFile(dir.filePath(name))); };
    const KFileItemList files{item(u"scene A.mp4"_s), item(u"scene B.mp4"_s)};
    const QStringList numbered{u"Shot 009.mp4"_s, u"Shot 010.mp4"_s};
    CHECK(MediaFiles::plannedNames(files, u"Shot ###"_s, 9) == numbered);
    CHECK(MediaFiles::plannedNames(files, u"clip"_s, 1, u"scene"_s).first() == u"clip A.mp4"_s);
    CHECK(MediaFiles::plannedNames(files, u"raw-"_s, 1, {}, 1).last() == u"raw-scene B.mp4"_s);
    CHECK(MediaFiles::plannedNames(files, u"-raw"_s, 1, {}, 2).last() == u"scene B-raw.mp4"_s);
    CHECK(MediaFiles::plannedNames(files, u"A"_s, 1, u"B"_s).isEmpty());
    CHECK(MediaFiles::plannedNames({files.first()}, u"new.mov"_s, 1).first() == u"new.mov"_s);
    for (const auto &name : {u".."_s, u" "_s, u"../outside"_s, u"sub\\file"_s}) {
        CHECK(MediaFiles::plannedNames({files.first()}, name, 1).isEmpty());
    }
}

TEST_CASE("Shortcut search retains the action hierarchy and follows edited bindings", "[quickpanel][commands]")
{
    EditorCommands commands;
    QAction plain(u"About"_s, nullptr);
    QAction nested(u"Title"_s, nullptr);
    QAction other(u"Color"_s, nullptr);
    commands.add(u"about"_s, &plain, Qt::Key_S);
    commands.add(u"new_title"_s, &nested, Qt::Key_X, u"addclip"_s);
    commands.add(u"new_color"_s, &other, Qt::Key_C, u"addclip"_s);
    CommandLayout layout(commands, nullptr);
    CommandSettings settings(&layout);
    auto *tree = settings.shortcutTree();
    REQUIRE(tree->rowCount() == 1);
    const auto general = tree->index(0, 0);
    REQUIRE(tree->rowCount(general) == 2);
    const int folder = tree->hasChildren(tree->index(0, 0, general)) ? 0 : 1;
    const auto group = tree->index(folder, 0, general);
    REQUIRE(tree->rowCount(group) == 2);
    CHECK(tree->index(1 - folder, 0, general).data() == u"About"_s);
    settings.filterShortcuts(group.data().toString());
    CHECK(tree->rowCount(tree->index(0, 0, tree->index(0, 0))) == 2);

    settings.assign(u"new_title"_s, 1, u"F7"_s);
    for (const auto &query : {u" new_TITLE "_s, u"Title"_s, u"F7"_s}) {
        settings.filterShortcuts(query);
        const auto root = tree->index(0, 0);
        REQUIRE(tree->rowCount(root) == 1);
        const auto category = tree->index(0, 0, root);
        REQUIRE(tree->rowCount(category) == 1);
        CHECK(tree->index(0, 0, category).data() == u"Title"_s);
    }
    settings.reset(u"new_title"_s);
    CHECK(tree->rowCount() == 0);
    settings.filterShortcuts({});
    CHECK(tree->rowCount(tree->index(0, 0)) == 2);
}

TEST_CASE("Editing a shortcut is isolated until it is saved", "[quickpanel][commands]")
{
    EditorCommands commands;
    QAction razor(u"Razor"_s, nullptr);
    QAction select(u"Select"_s, nullptr);
    commands.add(u"razor_tool"_s, &razor, Qt::Key_X);
    commands.add(u"select_tool"_s, &select, Qt::Key_S);
    select.setShortcuts({QKeySequence(Qt::Key_S), QKeySequence(Qt::Key_F8)});
    CommandLayout layout(commands, nullptr);
    CommandSettings settings(&layout);
    const auto row = [&](const QString &id) {
        const auto rows = settings.commands();
        for (const auto &entry : rows) {
            if (entry.toMap().value(u"id"_s) == id) {
                return entry.toMap();
            }
        }
        return QVariantMap{};
    };
    CHECK(settings.capture(Qt::Key_Control, Qt::ControlModifier).isEmpty());
    CHECK(settings.conflict(u"razor_tool"_s, 0, u"S"_s) == u"Select"_s);
    settings.assign(u"razor_tool"_s, 0, u"S"_s);
    CHECK(row(u"razor_tool"_s).value(u"primary"_s) == u"S"_s);
    CHECK(row(u"select_tool"_s).value(u"primary"_s).toString().isEmpty());
    CHECK(row(u"select_tool"_s).value(u"alternate"_s) == u"F8"_s);
    settings.assign(u"razor_tool"_s, 1, u"F7"_s);
    settings.assign(u"razor_tool"_s, 0, u"S"_s);
    CHECK(row(u"razor_tool"_s).value(u"alternate"_s) == u"F7"_s);
    settings.reset({});
    CHECK(row(u"razor_tool"_s).value(u"primary"_s) == u"X"_s);
    CHECK(razor.shortcut() == QKeySequence(Qt::Key_X));
    CHECK(select.shortcuts().size() == 2);
}

TEST_CASE("Shortcut files preserve toolbar order, unknown actions and cleared keys", "[quickpanel][commands]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    const auto path = folder.filePath(u"ui.rc"_s);
    QDomDocument doc;
    REQUIRE(bool(doc.setContent(uR"(<gui><ToolBar name="timelineToolBar"><Action name="select_tool"/><Spacer/></ToolBar>
        <ActionProperties><Action name="plugin_command" shortcut="F8"/>
        <Action name="select_tool" shortcut="none"/></ActionProperties></gui>)"_s)));
    auto group = CommandFile::properties(doc, u"Default"_s);
    auto action = doc.createElement(u"Action"_s);
    action.setAttribute(u"name"_s, u"razor_tool"_s);
    const QList<QKeySequence> keys{QKeySequence(Qt::CTRL | Qt::Key_F8), QKeySequence(Qt::CTRL | Qt::Key_F9)};
    action.setAttribute(u"shortcut"_s, QKeySequence::listToString(keys));
    group.appendChild(action);
    REQUIRE(CommandFile::write(doc, path));
    CHECK_FALSE(CommandFile::write(QDomDocument(), path));
    const auto bar = CommandFile::read(path).documentElement().firstChildElement(u"ToolBar"_s);
    CHECK(bar.firstChildElement().attribute(u"name"_s) == u"select_tool"_s);
    CHECK(bar.lastChildElement().tagName() == u"Spacer"_s);
    CommandFile::Keys loaded;
    REQUIRE(CommandFile::readKeys(path, loaded));
    REQUIRE(loaded.contains(u"select_tool"_s));
    CHECK(loaded.value(u"select_tool"_s).isEmpty());
    CHECK(loaded.value(u"razor_tool"_s) == keys);
    CHECK(loaded.value(u"plugin_command"_s).first() == QKeySequence(Qt::Key_F8));
    CHECK(CommandFile::schemePath(u"../other"_s).isEmpty());
}

TEST_CASE("Chat preview thumbnails activate the same draft as their captions", "[quickpanel][chat][pointer]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        Window {
            visible: true
            width: 360
            height: 360
            property string result
            ChatMessages {
                objectName: "suggestionsThread"
                anchors.fill: parent
                panel: QtObject {
                    id: panel
                    objectName: "suggestionsPanel"
                    property var projectMonitor: ({timeline: panel})
                    property var chatContext: ({choices: [
                        {label: "Import", symbol: "list-add", command: {objectName: "add_clip"}},
                        {label: "Mask", symbol: "edit-cut", command: {visible: true, enabled: true}},
                        {label: "Effect", symbol: "plugins", provider: "Example", command: {visible: true, enabled: true}},
                        {label: "Audio", symbol: "plugins", provider: "Example", example: {audio: "sample.wav"},
                         command: {visible: true, enabled: true}}
                    ]})
                    function triggerChatAction(command) { result = command.objectName }
                    property bool motionMode: false
                    property bool thinking: false
                    property bool busy: false
                    property string draft: ""
                    property var attachments: []
                    property var messages: []
                    property color divider: "gray"
                    function prepareEdit(prompt) { result = prompt }
                }
            }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickWindow> window(qobject_cast<QQuickWindow *>(component.create()));
    REQUIRE(window);
    REQUIRE(QTest::qWaitForWindowExposed(window.get()));
    for (int width : {360, 285, 200}) {
        window->setWidth(width);
        auto *add = window->findChild<QQuickItem *>(u"chatAddClip"_s);
        REQUIRE(add);
        REQUIRE(QTest::qWaitFor([&] { return add->isVisible() && add->width() == width - 14; }));
        QSignalSpy frame(window.get(), &QQuickWindow::afterAnimating);
        window->update();
        REQUIRE(frame.wait(1500));
        auto *placeholder = add->findChild<QQuickItem *>(u"actionPlaceholder"_s);
        REQUIRE(placeholder);
        REQUIRE(placeholder->isVisible());
        QTest::mouseClick(window.get(), Qt::LeftButton, {}, placeholder->mapToScene(placeholder->boundingRect().center()).toPoint());
        CHECK(window->property("result").toString() == u"add_clip"_s);
        window->setProperty("result", QString());
        auto *others = window->findChild<QQuickItem *>(u"chatOtherActions"_s);
        REQUIRE(others);
        REQUIRE(others->isVisible());
        auto *reference = add->findChild<QQuickItem *>(u"actionTile"_s);
        REQUIRE(reference);
        for (const auto &caption : {u"Mask"_s, u"Effect"_s, u"Audio"_s}) {
            int count = 0;
            bool found = false;
            for (auto *card : add->parentItem()->childItems()) {
                auto *tile = card->findChild<QQuickItem *>(u"actionTile"_s);
                if (!card->isVisible() || !tile) {
                    continue;
                }
                if (!tile->isVisible()) {
                    tile = card->findChild<QQuickItem *>(u"audioTile"_s);
                }
                REQUIRE(tile);
                REQUIRE(tile->isVisible());
                CHECK(tile->size() == reference->size());
                auto *title = card->findChild<QQuickItem *>(u"actionTitle"_s);
                REQUIRE(title);
                const auto rect = tile->mapRectToItem(card, tile->boundingRect());
                CHECK(rect.left() > 0);
                CHECK(rect.right() < title->mapToItem(card, QPointF()).x());
                CHECK(rect.top() > 0);
                CHECK(rect.bottom() < card->height());
                found |= title->property("text").toString() == caption;
                ++count;
            }
            CHECK(count == 4);
            CHECK(found);
            QTest::mouseClick(window.get(), Qt::LeftButton, {}, others->mapToScene(others->boundingRect().center()).toPoint());
            window->update();
            REQUIRE(frame.wait(1500));
        }
        for (const auto &name : {u"chatMotion"_s, u"chatEditDraft"_s}) {
            auto *button = window->findChild<QQuickItem *>(name);
            REQUIRE(button);
            auto *thumb = button->findChild<QQuickItem *>(u"actionPreview"_s);
            REQUIRE(thumb);
            REQUIRE(QTest::qWaitFor([&] { return thumb->isVisible() && button->width() == width - 14; }));
            const auto base = name == u"chatMotion"_s ? u"motion"_s : u"cut"_s;
            CHECK(button->property("preview").toString() == base);
            CHECK(QFileInfo(u":/previews/"_s + base + u".webm"_s).size() > 0);
            CHECK_FALSE(QImage(u":/previews/"_s + base + u".jpg"_s).isNull());
            CHECK(thumb->size() == reference->size());
            const auto point = thumb->mapToScene(thumb->boundingRect().center()).toPoint();
            QTest::mouseMove(window.get(), point);
            REQUIRE(QTest::qWaitFor([&] { return thumb->property("playing").toBool(); }));
            QTest::mouseClick(window.get(), Qt::LeftButton, Qt::NoModifier, point);
            const QString prompt = window->property("result").toString();
            REQUIRE_FALSE(prompt.isEmpty());
            window->setProperty("result", QString());
            const auto label = button->mapToScene({button->width() - 16, button->height() / 2}).toPoint();
            QTest::mouseClick(window.get(), Qt::LeftButton, Qt::NoModifier, label);
            CHECK(window->property("result").toString() == prompt);
            window->setProperty("result", QString());
        }
    }
    auto *actions = window->findChild<QQuickItem *>(u"chatQuickActions"_s);
    auto *add = window->findChild<QQuickItem *>(u"chatAddClip"_s);
    REQUIRE(actions);
    REQUIRE(add);
    auto *cards = add->parentItem();
    const int bottom = qCeil(cards->mapToItem(actions, QPointF(0, cards->height())).y());
    window->setHeight(bottom + 4);
    REQUIRE(QTest::qWaitFor([&] { return actions->height() == bottom + 4; }));
    CHECK(actions->property("contentHeight").toReal() <= actions->height());
    window->setHeight(bottom - 8);
    REQUIRE(QTest::qWaitFor([&] { return actions->height() == bottom - 8; }));
    CHECK(actions->property("contentHeight").toReal() >= bottom);

    SECTION("Video and audio page independently and use the newly selected clip's commands")
    {
        auto *panel = window->findChild<QObject *>(u"suggestionsPanel"_s);
        auto *thread = window->findChild<QObject *>(u"suggestionsThread"_s);
        auto *others = window->findChild<QQuickItem *>(u"chatOtherActions"_s);
        REQUIRE(panel);
        REQUIRE(thread);
        REQUIRE(others);
        auto select = [&](const QString &kind, const QString &name, int count) {
            QVariantList choices;
            for (int i = 0; i < count; ++i) {
                const auto number = QString::number(i);
                const QVariantMap command{{u"objectName"_s, QString(name + number)}, {u"visible"_s, true}, {u"enabled"_s, true}};
                choices.append(QVariantMap{{u"command"_s, command}, {u"label"_s, QString(kind + number)}, {u"symbol"_s, u"plugins"_s}});
            }
            const QVariantMap context{{u"choices"_s, choices}, {u"selected"_s, true}, {u"target"_s, kind}, {u"name"_s, name}};
            REQUIRE(panel->setProperty("chatContext", context));
        };
        auto labels = [&]() {
            QStringList result;
            for (auto *item : cards->childItems()) {
                if (item->isVisible() && item->objectName().startsWith(u"chatChoice")) {
                    result << item->property("text").toString();
                }
            }
            return result.join(u',');
        };
        select(u"video"_s, u"first"_s, 7);
        CHECK(labels() == u"video0,video1,video2,video3"_s);
        REQUIRE(QMetaObject::invokeMethod(others, "click"));
        CHECK(labels() == u"video4,video5,video6"_s);
        select(u"audio"_s, u"voice"_s, 6);
        CHECK(labels() == u"audio0,audio1,audio2"_s);
        select(u"video"_s, u"second"_s, 7);
        CHECK(labels() == u"video4,video5,video6"_s);
        for (auto *item : cards->childItems()) {
            if (item->objectName() == u"chatChoice0"_s) {
                REQUIRE(QMetaObject::invokeMethod(item, "click"));
            }
        }
        CHECK(window->property("result").toString() == u"second4"_s);
        REQUIRE(QMetaObject::invokeMethod(thread, "advanceSuggestions"));
        CHECK(labels() == u"video0,video1,video2,video3"_s);
        select(u"audio"_s, u"voice"_s, 6);
        CHECK(labels() == u"audio3,audio4,audio5"_s);
        select(u"audio"_s, u"short"_s, 2);
        CHECK(labels() == u"audio0,audio1"_s);
        CHECK_FALSE(others->isVisible());
    }
}

TEST_CASE("Plugin set results stay inside the effects panel and back remains reachable", "[quickpanel][plugins][pointer]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        Window {
            id: win
            visible: true
            width: 390
            height: 580
            property bool analysed: false
            property bool sound: false
            property string lastCommand
            QtObject {
                id: controller
                property bool shown: true
                function command(action, value) {
                    win.lastCommand = action
                    if (action === "close") shown = false
                }
                property var item: PluginSets {
                    host: controller
                    plugin: "Test"
                    description: "Select a recording or a photograph and analyse it."
                    chooseLabel: "Choose file…"
                    analyseLabel: "Analyse"
                    filename: "Recorded_take_with_a_very_long_filename_1234567890.png"
                    source: filename
                    audio: win.sound
                    detail: audio ? "Duration" : "Frames"
                    message: win.analysed ? "Recorded " + filename : ""
                    rows: win.analysed ? [{name: filename, count: 1, tip: "Recorded", thumb: "", preview: "", source: filename}] : []
                }
            }
            StackPanel {
                anchors.fill: parent
                host: controller
                toolbar: null
                masks: null
                transition: null
                mix: null
                stack: null
                pluginSets: controller
            }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickWindow> window(qobject_cast<QQuickWindow *>(component.create()));
    REQUIRE(window);
    REQUIRE(QTest::qWaitForWindowExposed(window.get()));
    auto *back = window->findChild<QQuickItem *>(u"backToEffects"_s);
    REQUIRE(back);
    QTest::mouseMove(window.get(), QPoint(2, 2));
    REQUIRE(window->setProperty("analysed", true));
    QTest::qWait(550); // A result added away from the pointer must not open a tooltip.
    for (auto *popup : QGuiApplication::topLevelWindows()) {
        if (popup->type() == Qt::ToolTip || popup->type() == Qt::Popup) {
            CHECK_FALSE(popup->isVisible());
        }
    }
    for (const bool audio : {false, true}) {
        REQUIRE(window->setProperty("sound", audio));
        for (const auto &size : {QSize(390, 580), QSize(226, 285)}) {
            window->resize(size);
            QSignalSpy frame(window.get(), &QQuickWindow::afterAnimating);
            window->update();
            REQUIRE(frame.wait(1500));
            const auto header = back->mapRectToScene(back->boundingRect());
            CHECK(header.left() >= 6);
            CHECK(header.right() <= size.width() - 6);
            CHECK(header.bottom() < 70);
            for (const auto &key : {u"setPlugin"_s, u"setDescription"_s, u"setStatus"_s}) {
                auto *label = window->findChild<QQuickItem *>(key);
                REQUIRE(label);
                const auto rect = label->mapRectToScene(label->boundingRect());
                CHECK(rect.left() >= 8);
                CHECK(rect.right() <= size.width() - 8);
                CHECK(rect.top() >= header.bottom());
            }
        }
    }
    QTest::mouseClick(window.get(), Qt::LeftButton, {}, back->mapToScene(back->boundingRect().center()).toPoint());
    CHECK(window->property("lastCommand").toString() == u"close"_s);
    CHECK_FALSE(back->isVisible());
}


TEST_CASE("Monitor timecodes fit beside the frame arrows in both toolbar layouts", "[quickpanel][monitor]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        Window {
            visible: true
            width: 810
            height: 110
            EditorToolBar {
                objectName: "controls"
                width: parent.width
                monitor: true
                activeMonitor: true
                frame: 10
                onSeek: value => frame = value
                backend: null
                entries: [{kind: "time", action: null, symbol: "time"}]
                timecode: QtObject {
                    property string inputMask: "99:99:99:999"
                    function formatFrame(frame, offset) { return "00:00:07:123" }
                }
            }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickWindow> window(qobject_cast<QQuickWindow *>(component.create()));
    REQUIRE(window);
    REQUIRE(QTest::qWaitForWindowExposed(window.get()));
    auto *toolbar = window->findChild<QQuickItem *>(u"controls"_s);
    REQUIRE(toolbar);
    for (int width : {810, 310, 810}) {
        window->setWidth(width);
        REQUIRE(QTest::qWaitFor([&] {
            auto *field = toolbar->property("timeField").value<QQuickItem *>();
            return toolbar->width() == width && field && field->isVisible() && field->width() > 0;
        }));
        auto *field = toolbar->property("timeField").value<QQuickItem *>();
        CHECK(field->property("text").toString() == u"00:00:07:123"_s);
        CHECK(field->property("contentWidth").toReal() <= field->width() - field->property("leftPadding").toReal() - field->property("rightPadding").toReal());
        for (int direction : {1, -1}) {
            QQuickItem *button = nullptr;
            for (auto *child : field->findChildren<QQuickItem *>()) {
                if (child->property("direction").toInt() == direction && child->property("symbol").isValid()) {
                    button = child;
                    break;
                }
            }
            REQUIRE(button);
            auto *icon = button->property("contentItem").value<QQuickItem *>();
            REQUIRE(icon);
            CHECK(icon->width() >= 12);
            CHECK(icon->height() >= 12);
            QTest::mouseClick(window.get(), Qt::LeftButton, {}, button->mapToScene(button->boundingRect().center()).toPoint());
            CHECK(toolbar->property("frame").toInt() == (direction == 1 ? 11 : 10));
        }
    }
}

TEST_CASE("Localized action labels reflow and keep their full text in compact dialogs", "[quickpanel][palette]")
{
    QQmlEngine engine;
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        Window {
            visible: true
            width: 720
            height: 300
            SettingsActionButton {
                objectName: "wrappedAction"
                width: 680
                text: "Восстановить настройки по умолчанию"
                icon.name: "document-revert"
            }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickWindow> window(qobject_cast<QQuickWindow *>(component.create()));
    REQUIRE(window);
    REQUIRE(QTest::qWaitForWindowExposed(window.get()));
    auto *button = window->findChild<QQuickItem *>(u"wrappedAction"_s);
    REQUIRE(button);
    const auto lineHeight = button->implicitHeight();
    button->setWidth(138);
    REQUIRE(QTest::qWaitFor([&] { return button->implicitHeight() > lineHeight; }, 1500));
    button->setWidth(680);
    REQUIRE(QTest::qWaitFor([&] { return button->implicitHeight() == lineHeight; }, 1500));
}

TEST_CASE("The layout picker follows external changes and selects by id, including custom layouts", "[quickpanel][layouts]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQuickWindow window;
    window.resize(640, 420);
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        LayoutBar {
            x: 300
            property string selected: "editing"
            property int loads: 0
            backend: QtObject {
                property string currentLayout: selected
                property var shortcuts: [
                    {id: "editing", name: "Редактирование"},
                    {id: "audio", name: "Звук"},
                    {id: "custom", name: "Звук"}
                ]
                function slotLoadLayoutById(id) { selected = id; ++loads }
            }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickItem> picker(qobject_cast<QQuickItem *>(component.create()));
    REQUIRE(picker);
    picker->setParentItem(window.contentItem());
    window.show();
    REQUIRE(QTest::qWaitForWindowExposed(&window));
    CHECK(picker->property("currentIndex").toInt() == 0);
    picker->setProperty("selected", u"audio"_s);
    CHECK(picker->property("currentIndex").toInt() == 1);
    CHECK(picker->property("displayText").toString() == u"Звук"_s);
    auto *popup = picker->property("popup").value<QObject *>();
    REQUIRE(popup);
    const auto selectLayout = [&](int index) {
        QTest::mouseClick(&window, Qt::LeftButton, Qt::NoModifier, picker->mapToScene(picker->boundingRect().center()).toPoint());
        REQUIRE(QTest::qWaitFor([&] { return popup->property("opened").toBool(); }, 1500));
        auto *list = popup->property("contentItem").value<QQuickItem *>();
        REQUIRE(list);
        QQuickItem *row = nullptr;
        REQUIRE(QMetaObject::invokeMethod(list, "itemAtIndex", Q_RETURN_ARG(QQuickItem *, row), Q_ARG(int, index)));
        REQUIRE(row);
        REQUIRE(row->window());
        QTest::mouseClick(row->window(), Qt::LeftButton, Qt::NoModifier, row->mapToScene(row->boundingRect().center()).toPoint());
        REQUIRE(QTest::qWaitFor([&] { return !popup->property("visible").toBool() && picker->property("currentIndex").toInt() == index; }, 1500));
    };
    selectLayout(2);
    CHECK(picker->property("selected").toString() == u"custom"_s);
    CHECK(picker->property("currentIndex").toInt() == 2);
    selectLayout(0);
    CHECK(picker->property("selected").toString() == u"editing"_s);
    CHECK(picker->property("loads").toInt() == 2);
}

TEST_CASE("Command search focuses the query on reopen and closes before dispatch", "[quickpanel][commands]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQuickWindow editor;
    editor.resize(800, 520);
    editor.show();
    REQUIRE(QTest::qWaitForWindowExposed(&editor));
    QQmlComponent component(&engine);
    component.setData(R"(
        import QtQuick
        import online.wunjo.make
        CommandSearch {
            id: search
            property string chosen
            shell: QtObject {
                function searchCommands(query) {
                    return ["Open", "Save"].filter(label => label.toLowerCase().includes(query)).map(label => ({
                        label, shortcut: "", command: {label, enabled: true, visible: true}
                    }))
                }
                function runCommand(command, point) { search.chosen = search.visible ? "still open" : command.label }
                function iconName(command) { return "" }
            }
        }
    )", QUrl());
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickWindow> search(qobject_cast<QQuickWindow *>(component.create()));
    REQUIRE(search);
    search->setTransientParent(&editor);
    const auto *query = search->findChild<QQuickItem *>(u"commandQuery"_s);
    REQUIRE(query);
    auto open = [&] {
        REQUIRE(QMetaObject::invokeMethod(search.get(), "open"));
        REQUIRE(QTest::qWaitForWindowActive(search.get()));
        REQUIRE(QTest::qWaitFor([&] { return query->hasActiveFocus(); }));
        CHECK(query->property("text").toString().isEmpty());
    };
    open();
    QTest::keyClick(search.get(), Qt::Key_X);
    QTest::keyClick(search.get(), Qt::Key_Return);
    CHECK(search->isVisible());
    QTest::keyClick(search.get(), Qt::Key_Escape);
    REQUIRE_FALSE(search->isVisible());
    open();
    QTest::keyClick(search.get(), Qt::Key_Down);
    QTest::keyClick(search.get(), Qt::Key_Return);
    CHECK(search->property("chosen").toString() == u"Save"_s);
    CHECK_FALSE(search->isVisible());
    open();
    auto *matches = search->findChild<QQuickItem *>(u"commandMatches"_s);
    REQUIRE(matches);
    QQuickItem *first = nullptr;
    REQUIRE(QTest::qWaitFor([&] {
        return QMetaObject::invokeMethod(matches, "itemAtIndex", Q_RETURN_ARG(QQuickItem *, first), Q_ARG(int, 0)) && first && first->isVisible();
    }));
    clickPanelItem(search.get(), first);
    CHECK(search->property("chosen").toString() == u"Open"_s);
    CHECK_FALSE(search->isVisible());
}

TEST_CASE("Welcome actions stay visible when scrolling and resizing", "[quickpanel][welcome]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQmlComponent component(&engine);
    component.loadFromModule(u"online.wunjo.make"_s, u"Splash"_s);
    std::unique_ptr<QQuickWindow> window(qobject_cast<QQuickWindow *>(
        component.createWithInitialProperties({{u"firstRun"_s, false}, {u"actionsEnabled"_s, true}})));
    REQUIRE(window);
    REQUIRE(QTest::qWaitForWindowExposed(window.get()));
    auto *search = window->findChild<QQuickItem *>(u"welcomeSearch"_s);
    auto *editor = window->findChild<QQuickItem *>(u"welcomeOpenEditor"_s);
    auto *scroll = window->findChild<QQuickItem *>(u"welcomeScroll"_s);
    auto *bar = window->findChild<QQuickItem *>(u"welcomeScrollBar"_s);
    auto *contribute = window->findChild<QQuickItem *>(u"welcomeContribute"_s);
    auto *startup = window->findChild<QQuickItem *>(u"welcomeOnStartup"_s);
    REQUIRE(search);
    REQUIRE(editor);
    REQUIRE(scroll);
    REQUIRE(bar);
    REQUIRE(contribute);
    REQUIRE(startup);
    auto *field = search->property("background").value<QQuickItem *>();
    auto *surface = editor->property("background").value<QQuickItem *>();
    REQUIRE(field);
    REQUIRE(surface);
    const auto bounds = [](QQuickItem *item) { return item->mapRectToScene(item->boundingRect()); };
    for (const QSize size : {QSize(1870, 800), window->minimumSize()}) {
        window->resize(size);
        REQUIRE(QTest::qWaitFor([&] { return bounds(bar).right() == size.width(); }));
        CHECK(bounds(field).top() == bounds(surface).top());
        CHECK(bounds(field).height() == bounds(surface).height());
        const auto left = bounds(contribute);
        const auto right = bounds(startup);
        CHECK(left.top() >= bounds(scroll).bottom());
        CHECK(right.right() <= size.width());
        CHECK(right.bottom() <= size.height());
        CHECK_FALSE(left.intersects(right));
        REQUIRE(scroll->setProperty("contentY", 100));
        CHECK(bounds(contribute) == left);
        CHECK(bounds(startup) == right);
    }
    QSignalSpy link(window.get(), SIGNAL(openLink(QString)));
    QTest::mouseClick(window.get(), Qt::LeftButton, {}, bounds(contribute).center().toPoint());
    REQUIRE(link.size() == 1);
    CHECK(link.first().first().toString() == u"https://github.com/wladradchenko/wunjo.wladradchenko.ru/discussions"_s);
    CHECK_FALSE(window->property("starting").toBool());
}

TEST_CASE("Welcome search opens one installed generator, without starting another project", "[quickpanel][welcome]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQmlComponent component(&engine);
    component.loadFromModule(u"online.wunjo.make"_s, u"Splash"_s);
    INFO(component.errorString().toStdString());
    const QVariantMap card{{u"plugin"_s, u"example"_s}, {u"generator"_s, u"scene"_s}, {u"name"_s, u"Test Generator"_s}};
    const QVariantMap initial{{u"firstRun"_s, false}, {u"actionsEnabled"_s, true}, {u"tools"_s, QVariantList{card}},
                              {u"urls"_s, QStringList{u"clip.wmproj"_s}}, {u"fileNames"_s, QStringList{u"clip.wmproj"_s}}};
    std::unique_ptr<QQuickWindow> window(qobject_cast<QQuickWindow *>(component.createWithInitialProperties(initial)));
    REQUIRE(window);
    window->resize(740, 520);
    REQUIRE(QTest::qWaitForWindowExposed(window.get()));
    auto *search = window->findChild<QQuickItem *>(u"welcomeSearch"_s);
    REQUIRE(search);
    QSignalSpy opened(window.get(), SIGNAL(openTool(QString, QString, QString)));
    QSignalSpy project(window.get(), SIGNAL(openFile(QString)));
    search->forceActiveFocus();
    search->setProperty("text", u"no such entry"_s);
    QTest::keyClick(window.get(), Qt::Key_Return);
    REQUIRE(opened.isEmpty());
    search->setProperty("text", u"test GENERATOR"_s);
    QTest::keyClick(window.get(), Qt::Key_Down);
    REQUIRE(window->activeFocusItem() != search);
    QTest::keyClick(window.get(), Qt::Key_Return);
    QTest::keyClick(window.get(), Qt::Key_Return);
    REQUIRE(opened.size() == 1);
    CHECK(opened.first().at(1).toString() == u"example"_s);
    CHECK(opened.first().at(2).toString() == u"scene"_s);
    CHECK(project.isEmpty());
}

// Repeater delegates are visual children, owned by the repeater's model.
static QQuickItem *welcomeItem(QQuickItem *parent, const QString &name)
{
    if (parent->objectName() == name && parent->isVisible()) {
        return parent;
    }
    for (auto *child : parent->childItems()) {
        if (auto *match = welcomeItem(child, name)) {
            return match;
        }
    }
    return nullptr;
}

TEST_CASE("Welcome uses bin commands and keeps setup on the home page", "[quickpanel][welcome]")
{
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQmlComponent component(&engine);
    component.loadFromModule(u"online.wunjo.make"_s, u"Splash"_s);
    INFO(component.errorString().toStdString());
    std::unique_ptr<QQuickWindow> window(qobject_cast<QQuickWindow *>(component.createWithInitialProperties({{u"actionsEnabled"_s, true}})));
    REQUIRE(window);
    REQUIRE(QTest::qWaitForWindowExposed(window.get()));
    const auto item = [&](const QString &name) { return welcomeItem(window->contentItem(), name); };
    const auto click = [&](const QString &name) {
        auto *button = item(name);
        REQUIRE(button);
        REQUIRE(button->isEnabled());
        REQUIRE(QMetaObject::invokeMethod(button, "click"));
    };
    QSignalSpy started(window.get(), SIGNAL(firstStart(QString, QString, bool, int, int)));
    QSignalSpy tool(window.get(), SIGNAL(openTool(QString, QString, QString)));
    QSignalSpy blank(window.get(), SIGNAL(openBlank()));
    REQUIRE(item(u"welcomeProfile"_s));
    REQUIRE(item(u"welcomeLight"_s));
    REQUIRE(item(u"welcomeDark"_s));
    REQUIRE(item(u"welcomeHardware"_s));

    SECTION("Recent profiles display a compact format and open the original file")
    {
        const auto path = u"/profiles/customprofile12"_s;
        window->setProperty("profileNames", QStringList{u"720x1280 24.00fps"_s, u"HD 1080p 25 fps"_s});
        window->setProperty("profileIds", QStringList{path, u"atsc_1080p_25"_s});
        click(u"welcomePage2"_s);
        auto *row = item(u"welcomeResult"_s);
        REQUIRE(row);
        CHECK(row->property("text").toString() == u"720 × 1280"_s);
        QSignalSpy opened(window.get(), SIGNAL(openTemplate(QString)));
        click(u"welcomeResult"_s);
        REQUIRE(opened.size() == 1);
        CHECK(opened.first().first().toString() == path);
    }
    SECTION("The default cover lines up with both project buttons")
    {
        auto *title = item(u"welcomeTitle"_s);
        auto *first = item(u"welcomePrimary"_s);
        auto *last = item(u"welcomeOpenFile"_s);
        REQUIRE(title);
        REQUIRE(first);
        REQUIRE(last);
        const auto titleWidth = title->property("paintedWidth").toReal();
        const auto buttonsWidth = last->mapToItem(first, {last->width(), 0}).x();
        CHECK(qAbs(titleWidth - buttonsWidth) < 9);
        CHECK(title->property("font").value<QFont>().family() == u"Inter"_s);
        CHECK(title->property("text").toString() == u"Wunjo Make"_s);
    }
    SECTION("The welcome video is suspended outside the overview")
    {
        auto *intro = item(u"welcomeIntro"_s);
        REQUIRE(intro);
        REQUIRE(intro->property("inView").toBool());
        click(u"welcomePage2"_s);
        CHECK_FALSE(intro->property("inView").toBool());
        CHECK_FALSE(intro->property("playing").toBool());
        click(u"welcomePage0"_s);
        CHECK(item(u"welcomeIntro"_s) == intro);
        CHECK(intro->property("inView").toBool());
    }
    SECTION("Recent project cover opens the indicated project")
    {
        REQUIRE(item(u"welcomeIntro"_s));
        QSignalSpy opened(window.get(), SIGNAL(openFile(QString)));
        auto *title = item(u"welcomeTitle"_s);
        REQUIRE(title);
        const QFont brand = title->property("font").value<QFont>();
        window->setProperty("fileNames", QStringList{u"Journey.wmproj"_s});
        window->setProperty("urls", QStringList{u"/media/Journey.wmproj"_s});
        CHECK_FALSE(item(u"welcomeIntro"_s));
        CHECK(title->property("text").toString() == u"Journey"_s);
        const QFont recent = title->property("font").value<QFont>();
        CHECK(recent.family() == brand.family());
        CHECK(recent.variableAxisValue("wght") == 700);
        click(u"welcomePrimary"_s);
        REQUIRE(opened.size() == 1);
        CHECK(opened.first().first().toString() == u"/media/Journey.wmproj"_s);
        CHECK(blank.isEmpty());
    }
    SECTION("Quick actions dispatch once without a plugin")
    {
        const auto command = GENERATE("add_clip", "add_text_clip", "motion_graphics", "add_slide_clip", "add_color_clip");
        click(QString::fromLatin1(command));
        REQUIRE(tool.size() == 1);
        CHECK(tool.first() == QVariantList{QString::fromLatin1(command), QString(), QString()});
        CHECK(blank.isEmpty());
        CHECK(started.isEmpty());
    }
    SECTION("Vertical profile is applied before a single editor launch")
    {
        click(u"welcomeProfile"_s);
        click(u"portraitProfile"_s);
        click(u"welcomeApply"_s);
        REQUIRE(item(u"welcomeLight"_s));
        CHECK(started.isEmpty());
        CHECK(blank.isEmpty());
        click(u"welcomeOpenEditor"_s);
        REQUIRE(started.size() == 1);
        CHECK(started.first() == QVariantList{u"1080x1920x709x1x1x9x16"_s, u"25"_s, false, 2, 2});
        CHECK(blank.size() == 1);
    }
    SECTION("Esc cancels draft profile changes")
    {
        click(u"welcomePrimary"_s);
        click(u"portraitProfile"_s);
        QTest::keyClick(window.get(), Qt::Key_Escape);
        REQUIRE(item(u"welcomeProfile"_s));
        click(u"welcomeOpenEditor"_s);
        CHECK(blank.size() == 1);
        CHECK(started.isEmpty());
    }
    SECTION("Overview and Plugins accept a single plugin archive even before the first import")
    {
        const bool overview = GENERATE(true, false);
        if (!overview) {
            click(u"welcomePage3"_s);
        }
        auto *zone = item(overview ? u"homeAddPlugin"_s : u"welcomeAddPlugin"_s);
        REQUIRE(zone);
        REQUIRE(QTest::qWaitFor([zone, overview] { return zone->width() > 80 && zone->height() >= (overview ? 38 : 76); }));
        const auto point = overview ? QPoint(100, 100) : zone->mapToScene(zone->boundingRect().center()).toPoint();
        const auto archive = QUrl::fromLocalFile(u"/tmp/example.wmplugin"_s);
        const auto zip = QUrl::fromLocalFile(u"/tmp/example.zip"_s);
        auto accepts = [&](const QList<QUrl> &files) {
            QMimeData mime;
            mime.setUrls(files);
            QDragEnterEvent enter(point, Qt::CopyAction, &mime, Qt::LeftButton, Qt::NoModifier);
            QCoreApplication::sendEvent(window.get(), &enter);
            QDragLeaveEvent leave;
            QCoreApplication::sendEvent(window.get(), &leave);
            return enter.isAccepted();
        };
        CHECK(accepts({archive}));
        CHECK(accepts({zip}));
        CHECK_FALSE(accepts({archive, zip}));
        CHECK_FALSE(accepts({QUrl::fromLocalFile(u"/tmp/example.mp4"_s)}));
        click(u"welcomePage1"_s);
        CHECK_FALSE(accepts({archive}));
        CHECK_FALSE(item(u"homePluginBar"_s));
    }
    SECTION("The two plugin actions stay adjacent and aligned at the right edge")
    {
        const int width = GENERATE(720, 1440);
        window->resize(width, 900);
        auto *bar = item(u"homePluginBar"_s);
        auto *add = item(u"homeAddPlugin"_s);
        auto *plugins = item(u"homePlugins"_s);
        REQUIRE(bar);
        REQUIRE(add);
        REQUIRE(plugins);
        REQUIRE(QTest::qWaitFor([&] { return bar->width() > width * 0.75 && bar->width() < width && plugins->width() > 0; }));
        const auto left = add->mapRectToItem(bar, add->boundingRect());
        const auto right = plugins->mapRectToItem(bar, plugins->boundingRect());
        CHECK(qAbs(left.center().y() - right.center().y()) <= 1);
        CHECK(qAbs(left.height() - right.height()) <= 1);
        CHECK(qAbs(right.left() - left.right() - 14) <= 1);
        CHECK(qAbs(bar->width() - right.right() - 18) <= 1);
    }
    SECTION("The overview keeps its plugin controls after installing a plugin and opens the library internally")
    {
        QSignalSpy link(window.get(), SIGNAL(openLink(QString)));
        REQUIRE(item(u"homePluginBar"_s));
        REQUIRE(item(u"homeAddPlugin"_s));
        window->setProperty("installed", QVariantList{QVariantMap{{u"name"_s, u"Local"_s}, {u"installed"_s, true}}});
        REQUIRE(item(u"homeAddPlugin"_s));
        window->setProperty("importNotice", u"Imported"_s);
        REQUIRE(item(u"homePluginNotice"_s));
        CHECK_FALSE(window->property("catalogRequested").toBool());
        click(u"homePlugins"_s);
        CHECK(window->property("page").toInt() == 3);
        CHECK(window->property("catalogRequested").toBool());
        CHECK_FALSE(item(u"homePluginBar"_s));
        REQUIRE(item(u"installedPlugin"_s));
        REQUIRE(item(u"welcomeAddPlugin"_s));
        CHECK(link.isEmpty());
    }
    SECTION("Installed rows are informational and only catalog links open the browser")
    {
        QSignalSpy link(window.get(), SIGNAL(openLink(QString)));
        const QVariantMap local{{u"name"_s, u"Local"_s}, {u"installed"_s, true}};
        const QVariantMap remote{{u"name"_s, u"Remote"_s}, {u"url"_s, u"https://example.org/product"_s}};
        window->setProperty("installed", QVariantList{local});
        window->setProperty("available", QVariantList{remote});
        click(u"welcomePage3"_s);
        REQUIRE(item(u"welcomeAddPlugin"_s));
        REQUIRE(item(u"installedPlugin"_s));
        CHECK_FALSE(item(u"installedPlugin"_s)->isEnabled());
        click(u"storePlugin"_s);
        REQUIRE(link.size() == 1);
        CHECK(link.first().first().toString() == remote.value(u"url"_s).toString());
        CHECK_FALSE(window->property("starting").toBool());
        CHECK(tool.isEmpty());
        click(u"welcomePage0"_s);
        REQUIRE(item(u"welcomeProfile"_s));
    }
}

TEST_CASE("Quick suggestions exclude generators requiring media without a selection", "[quickpanel][plugins]")
{
    PluginGenerator card;
    PluginField field;
    field.type = GENERATE(u"media"_s, u"media_list"_s);
    card.fields.append(field);
    CHECK_FALSE(card.requiresMedia());
    card.fields.first().required = true;
    CHECK(card.requiresMedia());
    card.fields.first().type = u"text"_s;
    CHECK_FALSE(card.requiresMedia());
}

TEST_CASE("Tall nested command menus keep their last action reachable", "[quickpanel][menu]")
{
    const bool useMouse = GENERATE(false, true);
    CAPTURE(useMouse);
    QQmlEngine engine;
    KLocalization::setupLocalizedContext(&engine);
    QQuickWindow window;
    window.resize(480, 300);
    QQmlComponent surface(&engine);
    surface.setData("import QtQuick\nItem { width: 480; height: 300 }", QUrl());
    std::unique_ptr<QObject> owner(surface.create());
    auto *anchor = qobject_cast<QQuickItem *>(owner.get());
    REQUIRE(anchor);
    anchor->setParentItem(window.contentItem());
    window.show();
    REQUIRE(QTest::qWaitForWindowExposed(&window));
    MenuModel menu;
    auto *branch = menu.addMenu(u"Plugins"_s);
    auto *tools = branch->addMenu(u"Tools"_s);
    const auto area = window.screen()->availableGeometry();
    const int count = area.height() / 24 + 10;
    for (int i = 0; i < count; ++i) {
        tools->addAction(QString::number(i));
    }
    auto *last = tools->addAction(u"Last"_s);
    last->setObjectName(u"lastAction"_s);
    QSignalSpy clicked(last, &QAction::triggered);
    QPointer<QObject> view = QuickMenu::popup(&menu, anchor, area.bottomRight() - QPoint(30, 20));
    REQUIRE(view);
    auto *content = view->property("contentItem").value<QQuickItem *>();
    REQUIRE(content);
    REQUIRE(QTest::qWaitFor([&] { return content->window() && view->property("opened").toBool(); }));
    QWindow *popup = content->window();
    QTest::keyClick(popup, Qt::Key_Down);
    for (int depth = 0; depth < 2; ++depth) {
        auto *previous = popup;
        QTest::keyClick(previous, Qt::Key_Right);
        REQUIRE(QTest::qWaitFor([&] {
            popup = QGuiApplication::focusWindow();
            return popup && popup != previous && popup != &window;
        }));
    }
    auto *item = view->findChild<QQuickItem *>(u"lastAction"_s);
    REQUIRE(item);
    REQUIRE(QTest::qWaitFor([&] { return item->window() && item->window()->isVisible(); }));
    CHECK(item->window()->geometry().bottom() <= area.bottom());
    CHECK(item->window()->geometry().top() >= area.top());
    for (int i = 0; i < count; ++i) {
        QTest::keyClick(popup, Qt::Key_Down);
    }
    REQUIRE(QTest::qWaitFor([&] { return item->hasActiveFocus() && area.contains(item->mapToGlobal(item->boundingRect().center()).toPoint()); }));
    if (useMouse) {
        // Keyboard navigation animates the list. Wait for the entire row to scroll into view.
        REQUIRE(QTest::qWaitFor([&] {
            return item->window()->contentItem()->boundingRect().contains(item->mapRectToScene(item->boundingRect()));
        }));
        clickPanelItem(item->window(), item);
    } else {
        QTest::keyClick(popup, Qt::Key_Return);
    }
    CHECK(QTest::qWaitFor([&] { return clicked.count() == 1; }));
}
