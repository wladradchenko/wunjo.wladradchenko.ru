// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>
#include <QVariant>
#include <functional>

class QAction;
class MenuModel;
class QQuickItem;

// Keep KDE's existing actions, including dynamically populated submenus.
// A popup and its controls belong to the item that opened it.
class QuickMenu final : public QObject
{
    Q_OBJECT

public:
    using Header = std::function<void(QQuickItem *)>;
    explicit QuickMenu(MenuModel *menu, Header header = {});
    static QObject *popup(MenuModel *menu, QQuickItem *anchor, const QPointF &globalPosition);
    static void popupTemporary(MenuModel *menu, QQuickItem *anchor, const QPointF &globalPosition);
    static void showFavorites(QQuickItem *anchor, QObject *controller, const QPointF &globalPosition);

    Q_INVOKABLE QVariantList prepare(QObject *source);
    Q_INVOKABLE void dismissed(QObject *source);
    Q_INVOKABLE QString shortcut(QAction *command) const;
    Q_INVOKABLE QString iconName(QAction *command) const;

private:
    Header m_header;
};
