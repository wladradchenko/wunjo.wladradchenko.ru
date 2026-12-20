// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "quickmenu.h"
#include "core.h"

#include "widgets/menumodel.h"
#include <QMouseEvent>
#include <QPointer>
#include <QGuiApplication>
#include <QScreen>
#include <QQmlComponent>
#include <QQmlEngine>
#include <QQuickItem>
#include <QQuickWindow>

using namespace Qt::StringLiterals;

namespace {
// With a native popup grab Qt can deliver the same press to the menu and
// then its owner. A track under the menu would seek before the action runs.
class PopupPressFilter final : public QObject
{
public:
    explicit PopupPressFilter(QObject *popup)
        : QObject(popup)
    {
    }

private:
    bool eventFilter(QObject *owner, QEvent *event) override
    {
        if (event->type() != QEvent::MouseButtonPress && event->type() != QEvent::MouseButtonDblClick) {
            return false;
        }
        auto *content = parent()->property("contentItem").value<QQuickItem *>();
        auto *popup = content ? content->window() : nullptr;
        if (!popup || popup == owner || !popup->isVisible()) {
            return false;
        }
        const auto point = static_cast<QMouseEvent *>(event)->globalPosition().toPoint();
        if (popup->geometry().contains(point)) {
            return true;
        }
        // Cascading submenus have separate windows outside the first menu.
        for (auto *window : QGuiApplication::allWindows()) {
            if (window->type() == Qt::Popup && window->isVisible() && window->geometry().contains(point)
                && popup->isAncestorOf(window, QWindow::IncludeTransients)) {
                return true;
            }
        }
        return false;
    }
};

QObject *createPopup(const QString &componentName, QQuickItem *anchor, const QVariantMap &properties)
{
    auto *engine = qmlEngine(anchor);
    QQmlComponent component(engine ? engine : Core::sharedQmlEngine());
    component.loadFromModule(u"online.wunjo.make"_s, componentName);
    auto *popup = component.createWithInitialProperties(properties);
    if (!popup) {
        qWarning().noquote() << component.errorString();
        return nullptr;
    }
    popup->setParent(anchor);
    popup->setProperty("parent", QVariant::fromValue(anchor));
    anchor->window()->installEventFilter(new PopupPressFilter(popup));
    QObject::connect(popup, SIGNAL(closed()), popup, SLOT(deleteLater()));
    return popup;
}

void openPopup(QObject *popup, QQuickItem *anchor, const QPointF &globalPosition)
{
    QMetaObject::invokeMethod(popup, "showAt", Q_ARG(QPointF, anchor->mapFromGlobal(globalPosition)));
}
}

QuickMenu::QuickMenu(MenuModel *menu, Header header)
    : QObject(menu)
    , m_header(std::move(header))
{
}

QObject *QuickMenu::popup(MenuModel *menu, QQuickItem *anchor, const QPointF &globalPosition)
{
    if (!menu) {
        return nullptr;
    }
    auto *presenter = menu->findChild<QuickMenu *>(Qt::FindDirectChildrenOnly);
    if (!anchor || !anchor->window()) {
        qWarning() << "Cannot open menu without a window";
        return nullptr;
    }
    if (!presenter) {
        presenter = new QuickMenu(menu);
    }
    auto *screen = QGuiApplication::screenAt(globalPosition.toPoint());
    if (!screen) {
        screen = anchor->window()->screen();
    }
    auto *view = createPopup(u"CommandMenu"_s, anchor, {{u"presenter"_s, QVariant::fromValue(presenter)},
                                                       {u"availableArea"_s, screen->availableGeometry()},
                                                       {u"source"_s, QVariant::fromValue<QObject *>(menu)}});
    if (!view) {
        return nullptr;
    }
    connect(menu, &QObject::destroyed, view, &QObject::deleteLater);
    if (presenter->m_header) {
        auto *slot = new QQuickItem;
        slot->setParent(view);
        slot->setImplicitHeight(38);
        presenter->m_header(slot);
        view->setProperty("accessory", QVariant::fromValue(slot));
    }
    openPopup(view, anchor, globalPosition);
    return view;
}

void QuickMenu::popupTemporary(MenuModel *menu, QQuickItem *anchor, const QPointF &globalPosition)
{
    if (auto *view = popup(menu, anchor, globalPosition)) {
        connect(view, &QObject::destroyed, menu, &QObject::deleteLater);
    } else {
        menu->deleteLater();
    }
}

void QuickMenu::showFavorites(QQuickItem *anchor, QObject *controller, const QPointF &globalPosition)
{
    if (!anchor || !anchor->window()) {
        return;
    }
    auto *view = createPopup(u"FavoriteEffectsPopup"_s, anchor, {{u"controller"_s, QVariant::fromValue(controller)}});
    if (view) {
        openPopup(view, anchor, globalPosition);
    }
}

QVariantList QuickMenu::prepare(QObject *source)
{
    QPointer<MenuModel> menu = qobject_cast<MenuModel *>(source);
    if (!menu) {
        return {};
    }
    Q_EMIT menu->aboutToShow();
    if (!menu) {
        return {};
    }
    QVariantList rows;
    const auto actions = menu->actions();
    rows.reserve(actions.size());
    bool separator = false;
    for (auto *action : actions) {
        if (!action->isVisible()) {
            continue;
        }
        if (action->isSeparator() && action->text().isEmpty()) {
            separator = !rows.isEmpty();
            continue;
        }
        if (separator) {
            rows.append(QVariantMap{});
            separator = false;
        }
        rows.append(QVariantMap{{u"command"_s, QVariant::fromValue(action)}, {u"section"_s, action->isSeparator()},
                                {u"swatch"_s, action->property("swatch")},
                                {u"submenu"_s, QVariant::fromValue<QObject *>(MenuModel::submenu(action))}});
    }
    return rows;
}

void QuickMenu::dismissed(QObject *source)
{
    if (auto *menu = qobject_cast<MenuModel *>(source)) {
        Q_EMIT menu->aboutToHide();
    }
}

QString QuickMenu::shortcut(QAction *command) const
{
    return command ? command->shortcut().toString(QKeySequence::NativeText) : QString();
}

QString QuickMenu::iconName(QAction *command) const
{
    return command && command->isIconVisibleInMenu() ? command->icon().name() : QString();
}
