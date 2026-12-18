// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "dialogs/userprompt.h"
#include "statusmessages.h"
#include "widgets/rendertask.h"

#include <KConfigGroup>
#include <KLocalizedQmlContext>
#include <KSharedConfig>
#include <QGuiApplication>
#include <QQuickWindow>
#include <QScopeGuard>
#include <QTemporaryDir>
#include <QCoreApplication>
#include <QQuickView>
#include <QQuickItem>

using namespace Qt::StringLiterals;

TEST_CASE("Acknowledging an MLT error never interrupts a background job", "[status]")
{
    StatusMessages status;
    int stops = 0;
    int errors = 0;
    QObject::connect(&status, &StatusMessages::stopRequested, &status, [&] { ++stops; });
    QObject::connect(&status, &StatusMessages::errorReported, &status, [&] { ++errors; });
    status.setMessage(u"Hint"_s, TooltipMessage);
    status.setProgressMessage(u"Loading"_s, ProcessingJobMessage, 25, true);
    QCoreApplication::processEvents();
    REQUIRE(status.canStop());
    status.setMessage(u"First"_s, MltError);
    QCoreApplication::processEvents();
    REQUIRE(status.persistent());
    CHECK_FALSE(status.canStop());
    status.setMessage(u"First"_s, MltError);
    status.setMessage(u"Second"_s, MltError);
    status.setProgressMessage(u"Loading"_s, ProcessingJobMessage, 70, true);
    CHECK(errors == 2);
    CHECK(status.text() == u"First"_s);
    status.stop();
    status.dismiss();
    CHECK(status.text() == u"Second"_s);
    CHECK(stops == 0);
    status.dismiss();
    REQUIRE(status.processing());
    CHECK(status.progress() == 70);
    status.stop();
    status.stop();
    CHECK(stops == 1);
    status.setProgressMessage(u"Loading"_s, ProcessingJobMessage, 100, true);
    QCoreApplication::processEvents();
    CHECK_FALSE(status.processing());
    CHECK_FALSE(status.canStop());
    CHECK(status.text() == u"Hint"_s);
}

TEST_CASE("Status text handles temporary hints, monitor shortcuts and encoded job logs", "[status]")
{
    StatusMessages status;
    QList<bool> monitor;
    QStringList logs;
    QObject::connect(&status, &StatusMessages::monitorRequested, &status, [&](bool clip) { monitor.append(clip); });
    QObject::connect(&status, &StatusMessages::logRequested, &status, [&](const QString &text) { logs.append(text); });
    status.setKeyMap(u"Default"_s);
    status.setTmpKeyMap(u"Temporary"_s);
    CHECK(status.keys() == u"Temporary"_s);
    status.setTmpKeyMap({});
    CHECK(status.keys() == u"Default"_s);
    status.activateLink(u"#clipmonitor"_s);
    status.activateLink(u"#projectmonitor"_s);
    REQUIRE(monitor.size() == 2);
    CHECK(monitor.first());
    CHECK_FALSE(monitor.last());
    status.activateLink(u"File%20not%20found%0A%3Cb%3E"_s);
    REQUIRE(logs.size() == 1);
    CHECK(logs.first() == u"File not found\n<b>"_s);
}

TEST_CASE("Preview and render switch actions only while running", "[render]")
{
    QAction start;
    QAction stop;
    RenderTask preview(nullptr, 1000);
    preview.configure(&start, &stop, {&stop, nullptr, &start});
    RenderTask render(nullptr, 100);
    render.configure(&start, &start, {&start, &stop});
    CHECK(preview.activeCommand() == &start);
    preview.setProgress(0);
    REQUIRE(preview.activeCommand() == &stop);
    preview.setProgress(500);
    CHECK(preview.progress() == 0.5);
    CHECK_FALSE(preview.remaining().isEmpty());
    render.setProgress(50);
    CHECK(render.progress() == 0.5);
    CHECK(render.activeCommand() == &start);
    preview.setProgress(-1);
    CHECK_FALSE(preview.busy());
    CHECK(preview.remaining().isEmpty());
    CHECK(preview.activeCommand() == &start);
    render.setProgress(100);
    CHECK_FALSE(render.busy());
    preview.setProgress(1000);
    CHECK_FALSE(preview.busy());
    CHECK(preview.progress() == 1.0);
}

TEST_CASE("A preview menu can be configured after its QML view loads", "[render]")
{
    QAction start;
    QAction stop;
    start.setObjectName(u"preview"_s);
    RenderTask task(nullptr, 1000);
    QQuickView view;
    KLocalization::setupLocalizedContext(view.engine());
    view.setInitialProperties({{u"task"_s, QVariant::fromValue(&task)}});
    view.loadFromModule(u"online.wunjo.make"_s, u"RenderTaskButton"_s);
    REQUIRE(view.status() == QQuickView::Ready);
    task.configure(&start, &stop, {&stop, nullptr, &start});
    auto *menu = view.rootObject()->findChild<QObject *>(u"previewMenu"_s);
    REQUIRE(menu);
    CHECK(menu->property("count").toInt() == 3);
}

TEST_CASE("Closing a permission request cannot authorize a paid operation", "[prompt]")
{
    QWindow owner;
    owner.show();
    QObject context;
    bool answered = false;
    bool approved = false;
    Prompt::requestPermission(&owner, &context, u"Example"_s, u"Use 10 credits?"_s, u"Generate"_s, [&](bool accepted) {
        answered = true;
        approved = accepted;
    });
    QCoreApplication::processEvents();
    auto *prompt = qobject_cast<QQuickWindow *>(QGuiApplication::modalWindow());
    REQUIRE(prompt);
    REQUIRE(prompt->objectName() == u"userPrompt"_s);
    REQUIRE(prompt->activeFocusItem());
    CHECK(prompt->activeFocusItem()->objectName() == u"cancel"_s);
    CHECK_FALSE(answered);
    prompt->close();
    QCoreApplication::processEvents();
    CHECK(answered);
    CHECK_FALSE(approved);
}

TEST_CASE("Prompt preferences preserve two-way decisions and never save a dismissal", "[prompt]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    const auto previous = KConfig::mainConfigName();
    const auto restore = qScopeGuard([&] { KConfig::setMainConfigName(previous); });
    KConfig::setMainConfigName(folder.filePath(u"promptrc"_s));
    const auto config = KSharedConfig::openConfig();
    REQUIRE(config->name() == KConfig::mainConfigName());
    KConfigGroup legacy(config, u"Notification Messages"_s);
    const QString key = u"allow_browser_help"_s;
    CHECK_FALSE(Prompt::rememberedChoice(key));
    Prompt::rememberChoice(key, Prompt::Cancel);
    CHECK_FALSE(legacy.hasKey(key));
    legacy.writeEntry(key, false);
    CHECK(Prompt::rememberedChoice(key) == Prompt::Secondary);
    Prompt::rememberChoice(key, Prompt::Primary);
    CHECK(legacy.readEntry(key, false));
    Prompt::forget(key);
    CHECK_FALSE(legacy.hasKey(key));
}
