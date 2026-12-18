// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "kdemenus.h"
#include "menumodel.h"

#include <QActionEvent>
#include <QMenu>

namespace {
// XMLGUI inserts and removes action lists after startup. Mirror these changes
// as they happen, including user-defined ordering and plugin contributions.
class MenuImport final : public QObject
{
public:
    MenuImport(QMenu *source, MenuModel *model)
        : QObject(model)
        , m_model(model)
    {
        const auto actions = source->actions();
        for (auto *action : actions) {
            insert(nullptr, action);
        }
        source->installEventFilter(this);
        connect(model, &MenuModel::aboutToShow, source, &QMenu::aboutToShow);
        connect(model, &MenuModel::aboutToHide, source, &QMenu::aboutToHide);
    }

    bool eventFilter(QObject *, QEvent *event) override
    {
        if (event->type() == QEvent::ActionAdded) {
            auto *change = static_cast<QActionEvent *>(event);
            insert(change->before(), change->action());
        } else if (event->type() == QEvent::ActionRemoved) {
            m_model->removeAction(static_cast<QActionEvent *>(event)->action());
        }
        return false;
    }

private:
    void insert(QAction *before, QAction *action)
    {
        // Resolve the entire branch here. The presenter only sees Qt Gui actions.
        KdeMenus::forAction(action);
        m_model->insertAction(before, action);
    }

    MenuModel *const m_model;
};
}

MenuModel *KdeMenus::fromNative(QMenu *menu)
{
    if (!menu) {
        return nullptr;
    }
    auto *heading = menu->menuAction();
    auto *model = MenuModel::submenu(heading);
    if (!model) {
        model = new MenuModel(*heading);
        QObject::connect(menu, &QObject::destroyed, model, [model] { delete model; });
        new MenuImport(menu, model);
    }
    return model;
}

MenuModel *KdeMenus::forAction(QAction *action)
{
    if (auto *model = MenuModel::submenu(action)) {
        return model;
    }
    return action ? fromNative(action->menu()) : nullptr;
}
