// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QAction>
#include <QHash>

// An ordered group of commands. Registered actions may be shared between
// panels. Only entries created by the group belong to its lifetime.
class MenuModel final : public QObject
{
    Q_OBJECT
public:
    explicit MenuModel(QObject *parent = nullptr);
    MenuModel(const QString &title, QObject *parent);
    explicit MenuModel(QAction &heading);
    static MenuModel *submenu(QAction *action);

    QAction *menuAction() const { return m_heading; }
    QList<QAction *> actions() const { return m_actions; }
    bool isEmpty() const { return m_actions.isEmpty(); }
    void setEnabled(bool enabled) { m_heading->setEnabled(enabled); }

    void addAction(QAction *action);
    void addActions(const QList<QAction *> &actions);
    QAction *addAction(const QString &text);
    QAction *addAction(const QIcon &icon, const QString &text);
    template<typename Receiver, typename Handler>
    QAction *addAction(const QIcon &icon, const QString &text, Receiver *receiver, Handler handler)
    {
        auto *action = addAction(icon, text);
        connect(action, &QAction::triggered, receiver, handler);
        return action;
    }

    void insertAction(QAction *before, QAction *action);
    QAction *addMenu(MenuModel *menu);
    MenuModel *addMenu(const QString &title);
    QAction *addSeparator() { return insertSeparator(nullptr); }
    QAction *insertSeparator(QAction *before);
    void removeAction(QAction *action);
    void clear();

Q_SIGNALS:
    void aboutToShow();
    void aboutToHide();
    void triggered(QAction *action);

private:
    struct Connections {
        QMetaObject::Connection activated;
        QMetaObject::Connection destroyed;
    };
    QAction *const m_heading;
    QList<QAction *> m_actions;
    QHash<QAction *, Connections> m_connections;
};
