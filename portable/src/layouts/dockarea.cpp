// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "dockarea.h"
#include "core.h"
#include <QQmlComponent>
#include <kddockwidgets/core/Group.h>
#include <kddockwidgets/core/Layout.h>
#include <kddockwidgets/core/MainWindow.h>
#include <kddockwidgets/core/SideBar.h>
#include <kddockwidgets/core/TitleBar.h>
#include <kddockwidgets/core/views/SideBarViewInterface.h>

using namespace Qt::StringLiterals;
namespace Dock = KDDockWidgets;
using Edge = Dock::SideBarLocation;

namespace {
// Keep KDDockWidgets in charge of ownership, tab positions and layout serialization.
// Its Quick frontend has no sidebar view in 2.4.
class DockRail final : public Dock::QtQuick::View, public Dock::Core::SideBarViewInterface
{
public:
    DockRail(Dock::Core::SideBar *bar, QQuickItem *parent)
        : View(bar, Dock::Core::ViewType::SideBar, parent)
        , SideBarViewInterface(bar)
    {
    }

    void init() override
    {
        QQmlComponent component(Core::sharedQmlEngine(), QUrl(u"qrc:/layouts/DockRail.qml"_s));
        const QVariantMap props{{u"vertical"_s, m_sideBar->isVertical()}, {u"reverse"_s, m_sideBar->location() == Edge::West}};
        m_buttons = qobject_cast<QQuickItem *>(component.createWithInitialProperties(props));
        if (!m_buttons) {
            qFatal("Cannot load dock rail: %s", qPrintable(component.errorString()));
        }
        m_buttons->setParent(this);
        m_buttons->setParentItem(this);
        makeItemFillParent(m_buttons);
        setZ(2);
    }

    void addDockWidget_Impl(Dock::Core::DockWidget *) override { updateButtons(); }
    void removeDockWidget_Impl(Dock::Core::DockWidget *) override { updateButtons(); }

private:
    void updateButtons()
    {
        QVariantList panels;
        const auto docks = m_sideBar->dockWidgets();
        for (auto *dock : docks) {
            panels.append(QVariant::fromValue(Dock::QtQuick::asQQuickItem(dock)));
        }
        m_buttons->setProperty("panels", panels);
    }
    QQuickItem *m_buttons{nullptr};
};

Dock::Core::TitleBar *titleBar(QObject *object)
{
    auto *view = qobject_cast<Dock::QtQuick::View *>(object);
    if (!view) return nullptr;
    if (auto *group = view->asController<Dock::Core::Group>()) return group->titleBar();
    return view->asController<Dock::Core::TitleBar>();
}
}

Dock::Core::View *DockArea::createRail(Dock::Core::SideBar *bar, Dock::Core::View *parent)
{
    return new DockRail(bar, Dock::QtQuick::asQQuickItem(parent));
}

DockArea::DockArea(QQuickItem *parent)
    : EditorDockArea(u"WunjoKDDock"_s, {}, parent)
{
    auto *layout = Dock::QtQuick::asQQuickItem(mainWindow()->layout());
    auto *anchors = layout->property("anchors").value<QObject *>();
    const auto attach = [this, anchors](Edge edge, const char *margin) {
        auto *rail = Dock::QtQuick::asQQuickItem(mainWindow()->sideBar(edge));
        const auto position = [this, edge, rail] {
            const bool vertical = edge == Edge::West || edge == Edge::East;
            rail->setSize(vertical ? QSizeF(30, QQuickItem::height()) : QSizeF(QQuickItem::width(), 30));
            rail->setPosition({edge == Edge::East ? QQuickItem::width() - 30 : 0, edge == Edge::South ? QQuickItem::height() - 30 : 0});
        };
        position();
        connect(this, &QQuickItem::widthChanged, rail, position);
        connect(this, &QQuickItem::heightChanged, rail, position);
        connect(rail, &QQuickItem::visibleChanged, anchors, [rail, anchors, margin] {
            anchors->setProperty(margin, rail->isVisible() ? 30 : 0);
        });
    };
    attach(Edge::North, "topMargin");
    attach(Edge::West, "leftMargin");
    attach(Edge::East, "rightMargin");
    attach(Edge::South, "bottomMargin");
}

QRect DockArea::centralAreaGeometry() const
{
    return boundingRect().toRect();
}

bool DockArea::isOverlay(QObject *bar)
{
    auto *title = titleBar(bar);
    return title && title->group() && title->group()->isOverlayed();
}

void DockArea::toggleAutoHide(QObject *bar)
{
    auto *title = titleBar(bar);
    if (title && title->group() && title->supportsAutoHideButton()) {
        title->onAutoHideClicked();
    }
}
