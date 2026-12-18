// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>
#include <QPointer>
#include <QHash>
#include <QStringList>

class QAction;
class EditorCommands;
class EditorToolBar;
class MenuModel;
class QDomElement;

class CommandLayout final : public QObject
{
    Q_OBJECT
public:
    explicit CommandLayout(EditorCommands &commands, QObject *parent);
    MenuModel *menu(const QString &name) const;
    QList<QAction *> headings() const;
    void setList(const QString &name, const QList<QAction *> &actions);
    void bindTimeline(EditorToolBar *bar);
    int iconSize() const;
    int defaultIconSize() const;
    void setIconSize(int size);
    EditorCommands &commands() const { return m_commands; }
    QStringList toolbar(const QString &name, bool defaults = false) const;
    bool saveToolbars(const QHash<QString, QStringList> &bars, const QVariantMap &overrides);
    void showMainBar(bool show);
    void bindMain(EditorToolBar *bar);
private:
    struct ActionList {
        MenuModel *parent;
        QAction *anchor;
        QList<QPointer<QAction>> items;
    };
    void populate(MenuModel *menu, const QDomElement &element);
    void updateBar(const QString &name);
    EditorCommands &m_commands;
    MenuModel *m_root;
    QHash<QString, MenuModel *> m_menus;
    QHash<QString, ActionList> m_lists;
    QHash<QString, QStringList> m_toolbars;
    QHash<QString, EditorToolBar *> m_views;
    QAction *m_separator;
};
