// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "menumodel.h"

#include <utility>

MenuModel::MenuModel(QObject *parent)
    : MenuModel(QString(), parent)
{
}

MenuModel::MenuModel(const QString &title, QObject *parent)
    : QObject(parent)
    , m_heading(new QAction(title, this))
{
}

MenuModel::MenuModel(QAction &heading)
    : QObject(&heading)
    , m_heading(&heading)
{
}

MenuModel *MenuModel::submenu(QAction *action)
{
    if (!action) {
        return nullptr;
    }
    // Editor groups own their heading. Imported headings already have an
    // owner, so their model follows the lifetime of the existing action.
    if (auto *owner = qobject_cast<MenuModel *>(action->parent()); owner && owner->menuAction() == action) {
        return owner;
    }
    auto *attached = action->findChild<MenuModel *>(Qt::FindDirectChildrenOnly);
    return attached && attached->menuAction() == action ? attached : nullptr;
}

void MenuModel::addAction(QAction *action)
{
    if (action && !m_connections.contains(action)) {
        insertAction(nullptr, action);
    }
}

void MenuModel::addActions(const QList<QAction *> &actions)
{
    for (auto *action : actions) {
        addAction(action);
    }
}

QAction *MenuModel::addAction(const QString &text)
{
    return addAction(QIcon(), text);
}

QAction *MenuModel::addAction(const QIcon &icon, const QString &text)
{
    auto *action = new QAction(icon, text, this);
    addAction(action);
    return action;
}

void MenuModel::insertAction(QAction *before, QAction *action)
{
    if (!action || action == before || action == m_heading) {
        return;
    }
    if (m_connections.contains(action)) {
        m_actions.removeOne(action);
    } else {
        auto &links = m_connections[action];
        links.destroyed = connect(action, &QObject::destroyed, this, [this, action] { removeAction(action); });
        if (auto *child = submenu(action)) {
            links.activated = connect(child, &MenuModel::triggered, this, &MenuModel::triggered);
        } else if (!action->isSeparator()) {
            links.activated = connect(action, &QAction::triggered, this, [this, action] { Q_EMIT triggered(action); });
        }
    }
    const auto index = before ? m_actions.indexOf(before) : -1;
    m_actions.insert(index < 0 ? m_actions.size() : index, action);
}

QAction *MenuModel::addMenu(MenuModel *menu)
{
    if (!menu) {
        return nullptr;
    }
    addAction(menu->menuAction());
    return menu->menuAction();
}

MenuModel *MenuModel::addMenu(const QString &title)
{
    auto *child = new MenuModel(title, this);
    addMenu(child);
    return child;
}

QAction *MenuModel::insertSeparator(QAction *before)
{
    auto *separator = new QAction(this);
    separator->setSeparator(true);
    insertAction(before, separator);
    return separator;
}

void MenuModel::removeAction(QAction *action)
{
    const auto links = m_connections.take(action);
    disconnect(links.activated);
    disconnect(links.destroyed);
    m_actions.removeOne(action);
}

void MenuModel::clear()
{
    QList<QAction *> old;
    m_actions.swap(old);
    for (auto *action : std::as_const(old)) {
        const auto links = m_connections.take(action);
        disconnect(links.activated);
        disconnect(links.destroyed);
        if (auto *branch = submenu(action); branch && branch->parent() == this) {
            delete branch;
        } else if (action->parent() == this) {
            delete action;
        }
    }
}
