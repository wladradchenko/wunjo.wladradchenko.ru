// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "layouts/editorcommands.h"
#include "widgets/quickmenu.h"
#include "editorshell.h"
#include "core.h"
#include "monitor/editortoolbar.h"
#include <QGuiApplication>
#include "layoutmanagement.h"
#include "mainwindow.h"
#include "wunjosettings.h"

#include <KSharedConfig>
#include <KWindowConfig>
#include <QBackingStore>
#include <QCloseEvent>
#include <QPainter>
#include "widgets/menumodel.h"
#include "widgets/kdemenus.h"
#include <QQmlComponent>
#include <QQmlContext>
#include <QScreen>
#include <QTimer>
#include <QQuickView>
#include <kddockwidgets/qtquick/FloatingWindow.h>
#include <algorithm>
#include <kddockwidgets/Config.h>
#include "dockarea.h"
#include <kddockwidgets/core/MainWindow.h>
#include <kddockwidgets/core/DockWidget.h>
#include <kddockwidgets/core/Group.h>
#include <kddockwidgets/core/TitleBar.h>
#include <kddockwidgets/qtquick/Platform.h>
#include <kddockwidgets/qtquick/ViewFactory.h>

using namespace Qt::StringLiterals;

namespace {
// Let Qt and the window manager relocate floating panels first. Some X11
// setups leave them at the coordinates of the disconnected display.
void recoverFloatingPanel(QQuickView *view)
{
    if (!view->isVisible()) {
        return;
    }
    const QRect title(view->position(), QSize(view->width(), 30));
    for (auto *screen : QGuiApplication::screens()) {
        if (screen->availableGeometry().intersects(title)) {
            return;
        }
    }
    auto *target = view->transientParent() ? view->transientParent()->screen() : QGuiApplication::primaryScreen();
    if (!target || target->availableGeometry().isEmpty()) {
        return;
    }
    const QRect area = target->availableGeometry();
    QRect panel(QPoint(), view->size().boundedTo(area.size()));
    panel.moveCenter(area.center());
    view->setGeometry(panel);
}

// While a floating surface renders its first frame, keep the last complete
// workspace frame on screen. Otherwise the expanding native monitor can
// briefly occupy the space where the dock was.
class DockPresentation final : public QObject
{
public:
    explicit DockPresentation(QQuickView *view)
        : QObject(view)
        , m_view(view)
    {
        view->setOpacity(0);
        connect(view, &QWindow::visibleChanged, this, [this](bool visible) {
            if (!visible) {
                finish();
                return;
            }
            m_workspace = qobject_cast<QQuickWindow *>(m_view->transientParent());
            if (m_workspace && m_workspace->isExposed()) {
                m_workspace->installEventFilter(this);
            }
            // A minimized or occluded window may never present a first frame.
            QTimer::singleShot(500, this, &DockPresentation::finish);
            if (!m_workspace) {
                finish();
            }
        });
        connect(view, &QQuickWindow::frameSwapped, this, &DockPresentation::finish, Qt::QueuedConnection);
    }

private:
    bool eventFilter(QObject *, QEvent *event) override
    {
        return event->type() == QEvent::UpdateRequest && m_view->isVisible();
    }

    void finish()
    {
        m_view->setOpacity(1);
        if (m_workspace) {
            m_workspace->removeEventFilter(this);
            m_workspace->requestUpdate();
            m_workspace = nullptr;
        }
        deleteLater();
    }

    QQuickView *const m_view;
    QPointer<QQuickWindow> m_workspace;
};

class DockStyle final : public KDDockWidgets::QtQuick::ViewFactory
{
public:
    KDDockWidgets::Core::View *createSideBar(KDDockWidgets::Core::SideBar *bar, KDDockWidgets::Core::View *parent) const override
    {
        return DockArea::createRail(bar, parent);
    }
    QUrl floatingWindowFilename() const override { return QUrl(u"qrc:/layouts/DockWindow.qml"_s); }
    QUrl groupFilename() const override { return QUrl(u"qrc:/layouts/DockGroup.qml"_s); }
    QUrl dockwidgetFilename() const override { return QUrl(u"qrc:/layouts/DockSurface.qml"_s); }
    QUrl titleBarFilename() const override { return QUrl(u"qrc:/layouts/DockTitle.qml"_s); }
    QUrl separatorFilename() const override { return QUrl(u"qrc:/layouts/DockSeparator.qml"_s); }
};

QVariantList commands(const QList<QAction *> &actions)
{
    QVariantList result;
    for (auto *action : actions) {
        result.append(QVariant::fromValue(action));
    }
    return result;
}
}

void EditorShell::configureDocks()
{
    KDDockWidgets::QtQuick::FloatingWindow::setQuickWindowCreationCallback([](QQuickView *view, KDDockWidgets::QtQuick::MainWindow *) {
        new DockPresentation(view);
        connect(qGuiApp, &QGuiApplication::screenRemoved, view, [view] { recoverFloatingPanel(view); }, Qt::QueuedConnection);
    });
    auto *style = new DockStyle;
    // The resource prefix depends on how KDDockWidgets was packaged.
    const auto base = style->KDDockWidgets::QtQuick::ViewFactory::titleBarFilename();
    qmlRegisterType(style->KDDockWidgets::QtQuick::ViewFactory::floatingWindowFilename(), "Wunjo.Dock", 1, 0, "DockWindowBase");
    qmlRegisterType(base.resolved(QUrl(u"TitleBarBase.qml"_s)), "Wunjo.Dock", 1, 0, "DockTitleBase");
    qmlRegisterType(base.resolved(QUrl(u"TabBarBase.qml"_s)), "Wunjo.Dock", 1, 0, "DockTabsBase");
    qmlRegisterType(base.resolved(QUrl(u"Separator.qml"_s)), "Wunjo.Dock", 1, 0, "DockSeparatorBase");
    KDDockWidgets::Config::self().setViewFactory(style);
    KDDockWidgets::QtQuick::Platform::instance()->setQmlEngine(Core::sharedQmlEngine());
}

EditorShell::EditorShell(MainWindow *controller)
    : QObject(controller)
    , m_controller(controller)
{
    auto *engine = Core::sharedQmlEngine();
    engine->rootContext()->setContextProperty(u"editorShell"_s, this);
    QQmlComponent component(engine, QUrl(u"qrc:/layouts/QuickWorkspace.qml"_s));
    m_window = qobject_cast<QQuickWindow *>(component.createWithInitialProperties({{u"panels"_s, QVariantList{}}}));
    if (!m_window) {
        qFatal("Unable to create the editor workspace: %s", qPrintable(component.errorString()));
    }
    m_window->QObject::setParent(this);
    m_area = new DockArea(m_window->findChild<QQuickItem *>(u"workspaceArea"_s));
    m_window->setMinimumSize(QSize(800, 520));
    m_window->resize(QSize(1380, 850).boundedTo(m_window->screen()->availableSize()));
    const auto group = KSharedConfig::openConfig()->group(u"QuickWindow"_s);
    if (group.exists()) {
        KWindowConfig::restoreWindowSize(m_window, group);
    }
    m_window->setTitle(QGuiApplication::applicationDisplayName());
    connect(pCore.get(), &Core::hideBars, this, &EditorShell::titlesChanged);
    m_window->installEventFilter(this);
    m_toolbar = new EditorToolBar(m_window->findChild<QQuickItem *>(u"workspaceToolbar"_s));
    m_footer = new QuickPanel(engine, m_window->findChild<QQuickItem *>(u"workspaceFooter"_s));
    m_footer->setInitialProperties({{u"shell"_s, QVariant::fromValue(this)}});
    m_footer->loadFromModule(u"online.wunjo.make"_s, u"EditorFooter"_s);
    m_status = new QuickPanel(engine, m_footer->rootObject()->findChild<QQuickItem *>(u"messagesSlot"_s));
}

void EditorShell::bindActions(LayoutManagement *layouts, const QList<QAction *> &menus, const QList<QAction *> &statusActions)
{
    m_applicationMenu = new MenuModel(this);
    m_applicationMenu->addActions(menus);
    m_header = new QuickPanel(Core::sharedQmlEngine(), m_window->findChild<QQuickItem *>(u"workspaceHeader"_s));
    m_header->setInitialProperties({{u"shell"_s, QVariant::fromValue(this)}, {u"layouts"_s, QVariant::fromValue(layouts)},
                                    {u"renderAction"_s, QVariant::fromValue(pCore->commands().action(u"project_render"_s))}});
    m_header->loadFromModule(u"online.wunjo.make"_s, u"EditorHeader"_s);
    auto &registry = pCore->commands();
    auto *footer = m_footer->rootObject();
    footer->setProperty("commands", commands(statusActions));
    footer->setProperty("waveformIn", QVariant::fromValue(registry.action(u"zoom_audio_in"_s)));
    footer->setProperty("waveformOut", QVariant::fromValue(registry.action(u"zoom_audio_out"_s)));
    footer->setProperty("waveformReset", QVariant::fromValue(registry.action(u"zoom_audio_reset"_s)));
    footer->setProperty("gpuWarning", WunjoSettings::gpu_accel());
    const auto updateScale = [footer]() { footer->setProperty("waveformScale", WunjoSettings::waveformScaler()); };
    connect(WunjoSettings::self(), &WunjoSettings::waveformScalerChanged, footer, updateScale);
    updateScale();
    if (auto *find = registry.action(u"open_kcommand_bar"_s)) {
        connect(find, &QAction::triggered, m_header->rootObject(), [this] { QMetaObject::invokeMethod(m_header->rootObject(), "findAction"); });
    }
    registry.bindShortcuts(m_window);
}

QVariantList EditorShell::searchCommands(const QString &query) const
{
    return pCore->commands().search(query);
}

void EditorShell::runCommand(QAction *action, QPointF position)
{
    if (!action || !action->isEnabled() || !action->isVisible() || pCore->commands().action(action->objectName()) != action) {
        return;
    }
    if (KdeMenus::forAction(action)) {
        menu(action, position);
    } else {
        QMetaObject::invokeMethod(action, &QAction::trigger, Qt::QueuedConnection);
    }
}

void EditorShell::menu(QAction *action, QPointF position)
{
    auto *menu = KdeMenus::forAction(action);
    if (menu) {
        QuickMenu::popup(menu, m_window->contentItem(), position);
    }
}

QString EditorShell::iconName(QAction *action) const
{
    return action ? action->icon().name() : QString();
}

void EditorShell::zoom(int value)
{
    m_controller->slotSetZoom(value);
}

void EditorShell::showZoomHint()
{
    QMetaObject::invokeMethod(m_footer->rootObject(), "showZoomHint");
}

void EditorShell::setToolMode(bool inserting, bool overwriting)
{
    m_footer->rootObject()->setProperty("inserting", inserting);
    m_footer->rootObject()->setProperty("overwriting", overwriting);
}

void EditorShell::setZoom(int value)
{
    m_footer->rootObject()->setProperty("zoomLevel", value);
}

void EditorShell::setToolLabel(const QString &label)
{
    m_footer->rootObject()->setProperty("toolLabel", label);
}

void EditorShell::openMenu()
{
    auto *anchor = m_header->rootObject();
    QuickMenu::popup(m_applicationMenu, anchor, anchor->mapToGlobal({0, anchor->height()}));
}

void EditorShell::setStatusVisible(bool visible)
{
    m_footer->rootObject()->parentItem()->setVisible(visible);
}

void EditorShell::setMenuVisible(bool visible)
{
    if (m_header) {
        m_header->rootObject()->setProperty("menusVisible", visible);
    }
}

bool EditorShell::titlesVisible() const
{
    return WunjoSettings::showtitlebars();
}

void EditorShell::prepareDockReturn(QQuickWindow *floating)
{
    if (!floating || floating->transientParent() != m_window || !floating->isExposed() || !m_window->isExposed()) {
        return;
    }
    const QRect geometry(m_window->mapFromGlobal(floating->mapToGlobal(QPoint())), floating->size());
    if (!geometry.intersects(QRect(QPoint(), m_window->size()))) {
        return;
    }

    // KDDockWidgets releases the floating window before the workspace swaps.
    // A native child keeps its last frame above the monitor's WindowContainer.
    const QImage frame = floating->grabWindow();
    if (frame.isNull()) {
        return;
    }
    auto *cover = new QWindow(m_window);
    cover->setFlag(Qt::WindowTransparentForInput);
    cover->setGeometry(geometry);
    cover->show();
    QBackingStore buffer(cover);
    const QRect bounds(QPoint(), geometry.size());
    buffer.resize(bounds.size());
    buffer.beginPaint(bounds);
    QPainter painter(buffer.paintDevice());
    painter.drawImage(bounds, frame);
    painter.end();
    buffer.endPaint();
    buffer.flush(bounds);

    connect(m_window, &QQuickWindow::afterAnimating, cover, [this, cover] {
        connect(m_window, &QQuickWindow::frameSwapped, cover, &QObject::deleteLater, Qt::QueuedConnection);
    }, Qt::SingleShotConnection);
    QTimer::singleShot(500, cover, &QObject::deleteLater);
    m_window->update();
}

void EditorShell::toggleAutoHide(QObject *bar)
{
    DockArea::toggleAutoHide(bar);
}

QStringList EditorShell::panelNames(QObject *group) const
{
    namespace Dock = KDDockWidgets;
    auto *view = qobject_cast<Dock::QtQuick::View *>(group);
    auto *controller = view ? view->asController<Dock::Core::Group>() : nullptr;
    QStringList names;
    if (controller) {
        for (const auto *dock : controller->dockWidgets()) {
            names << dock->uniqueName();
        }
    }
    return names;
}

bool EditorShell::isOverlay(QObject *bar) const
{
    return DockArea::isOverlay(bar);
}

void EditorShell::restorePanel(const QString &id)
{
    m_area->restoreFromSideBar(id);
}

void EditorShell::togglePanel(const QString &id)
{
    m_area->toggleOverlayOnSideBar(id);
    auto *panel = m_area->mainWindow()->overlayedDockWidget();
    if (!panel) return;
    auto *group = KDDockWidgets::QtQuick::asQQuickItem(panel->titleBar()->group());
    m_window->setProperty("overlayGroup", QVariant::fromValue(group));
    using Edge = KDDockWidgets::SideBarLocation;
    Qt::Edge edge;
    switch (panel->sideBarLocation()) {
    case Edge::North: edge = Qt::TopEdge; break;
    case Edge::East: edge = Qt::RightEdge; break;
    case Edge::West: edge = Qt::LeftEdge; break;
    case Edge::South: edge = Qt::BottomEdge; break;
    default: return;
    }
    m_window->setProperty("overlayEdge", int(edge));
}

void EditorShell::saveGeometry()
{
    auto group = KSharedConfig::openConfig()->group(u"QuickWindow"_s);
    KWindowConfig::saveWindowSize(m_window, group);
}

bool EditorShell::eventFilter(QObject *watched, QEvent *event)
{
    if (watched == m_window && event->type() == QEvent::Close) {
        qInfo() << "Editor window close requested. Spontaneous:" << event->spontaneous();
        if (!m_controller->m_windowClosing && !m_controller->queryClose()) {
            event->ignore();
            return true;
        }
        QCoreApplication::exit(m_controller->m_exitCode);
    }
    return QObject::eventFilter(watched, event);
}
