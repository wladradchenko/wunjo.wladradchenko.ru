// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include <kddockwidgets/Config.h>
#include <kddockwidgets/LayoutSaver.h>
#include <kddockwidgets/qtquick/Platform.h>
#include <QGuiApplication>
#include <kddockwidgets/core/DockRegistry.h>
#include <kddockwidgets/core/DockWidget.h>
#include <QEventLoop>
#include <QTimer>
#include <QQmlApplicationEngine>
#include <QQuickItem>
#include <QSet>
#include <QFile>
#include <QDir>
#include <QJsonObject>
#include <QJsonArray>
#include <QJsonDocument>

static void settle()
{
    QEventLoop loop;
    QTimer::singleShot(60, &loop, &QEventLoop::quit);
    loop.exec();
}
int main(int argc, char **argv)
{
    QGuiApplication app(argc, argv);
    if (qEnvironmentVariableIsSet("WUNJO_TEST_PLUGIN_PATH")) {
        QCoreApplication::setLibraryPaths({qEnvironmentVariable("WUNJO_TEST_PLUGIN_PATH")});
    }
    if (argc != 4) qFatal("Expected workspace QML, layout directory and output directory");
    const QDir folder(app.arguments().at(2));
    const QDir output(app.arguments().at(3));
    const auto layouts = folder.entryList({"*.json"}, QDir::Files);
    if (layouts.isEmpty()) qFatal("No layouts found");
    KDDockWidgets::initFrontend(KDDockWidgets::FrontendType::QtQuick);
    QQmlApplicationEngine engine;
    KDDockWidgets::QtQuick::Platform::instance()->setQmlEngine(&engine);
    QVariantList panels;
    QSet<QString> ids;
    for (const auto &name : layouts) {
        QFile input(folder.filePath(name));
        if (!input.open(QIODevice::ReadOnly)) qFatal("Could not read layout");
        const auto docks = QJsonDocument::fromJson(input.readAll()).object()["allDockWidgets"].toArray();
        for (const auto &entry : docks) {
            const auto id = entry.toObject()["uniqueName"].toString();
            if (!ids.contains(id)) {
                ids.insert(id);
                panels.append(QVariantMap{{"id", id}, {"title", id}});
            }
        }
    }
    engine.setInitialProperties({{"width", 1420}, {"height", 880}, {"visible", true}, {"panels", panels}});
    engine.load(QUrl::fromLocalFile(app.arguments().at(1)));
    if (engine.rootObjects().isEmpty()) return 2;
    for (const auto &id : std::as_const(ids)) {
        QQuickItem *surface = nullptr;
        if (!QMetaObject::invokeMethod(engine.rootObjects().first(), "surfaceFor", Q_RETURN_ARG(QQuickItem *, surface), Q_ARG(QString, id)) || !surface ||
            surface->objectName() != id)
            qFatal("Missing panel surface %s", qPrintable(id));
    }
    QTimer::singleShot(300, &app, [&] {
        KDDockWidgets::LayoutSaver saver(KDDockWidgets::RestoreOption_RelativeToMainWindow);
        int ok = 0;
        for (const auto &name : layouts) {
            QFile file(folder.filePath(name));
            if (!file.open(QIODevice::ReadOnly)) qFatal("missing input");
            QByteArray bytes = file.readAll();
            for (int i = 1; i <= 2; ++i) {
                bool restored = saver.restoreLayout(bytes);
                settle();
                const auto frames =
                    QJsonDocument::fromJson(bytes).object()["mainWindows"].toArray().first().toObject()["multiSplitterLayout"].toObject()["frames"].toObject();
                for (auto frame : frames) {
                    auto tabNames = frame.toObject()["dockWidgets"].toArray();
                    if (tabNames.isEmpty()) continue;
                    int selected = frame.toObject()["currentTabIndex"].toInt();
                    for (int j = 1; j <= tabNames.size(); ++j) {
                        auto id = tabNames[(selected + j) % tabNames.size()].toString();
                        auto dock = KDDockWidgets::DockRegistry::self()->dockByName(id);
                        if (!dock) qFatal("Dock not found");
                        dock->setAsCurrentTab();
                        QCoreApplication::processEvents();
                        if (!dock->isCurrentTab()) qFatal("Failed to switch tab");
                    }
                }
                settle();
                bytes = saver.serializeLayout();
                QFile out(output.filePath(QString::number(i) + "-" + name));
                if (!out.open(QIODevice::WriteOnly)) qFatal("missing output");
                out.write(bytes);
                qWarning() << name << i << restored << bytes.size();
                ok += restored;
            }
            auto dock = KDDockWidgets::DockRegistry::self()->dockByName("timeline");
            auto closed = [&]() {
                auto names = QJsonDocument::fromJson(saver.serializeLayout()).object()["closedDockWidgets"].toArray();
                return names.contains("timeline");
            };
            if (!closed()) {
                if (!dock->setFloating(true)) qFatal("Could not float");
                settle();
                if (!dock->isFloating()) qFatal("Floating state not set");
                auto floating = saver.serializeLayout();
                if (!dock->setFloating(false)) qFatal("Could not dock");
                settle();
                if (dock->isFloating()) qFatal("Docking failed");
                if (!saver.restoreLayout(floating)) qFatal("Could not restore floating state");
                settle();
                if (!dock->isFloating()) qFatal("Floating state lost");
                dock->setFloating(false);
                settle();
                dock->forceClose();
                settle();
                if (!closed()) qFatal("missing closed timeline");
                dock->open();
                settle();
                if (closed()) qFatal("still closed timeline");
                qWarning() << name << "timeline close/reopen OK";
            }
        }
        QFile maps("/proc/self/maps");
        if (maps.open(QIODevice::ReadOnly)) {
            auto libs = maps.readAll();
            qWarning() << "libQt6Widgets mapped" << libs.contains("libQt6Widgets.so");
            if (libs.contains("libQt6Widgets.so")) ok = 0;
        }
        app.exit(ok == 2 * layouts.size() ? 0 : 4);
    });
    return app.exec();
}
