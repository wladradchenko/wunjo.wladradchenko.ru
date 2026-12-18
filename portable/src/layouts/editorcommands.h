// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <KXMLGUIClient>
#include <QHash>
#include <QIcon>
#include <QKeySequence>
#include <QMap>
#include <QPointer>
#include <QSet>
#include <QVariantList>

class KActionCategory;
class QKeyEvent;
class QWindow;

// The XML client keeps KDE's shortcut schemes and the user's ui.rc independent
// of which window presents the commands.
class EditorCommands final : public KXMLGUIClient
{
public:
    using Shortcuts = QHash<QString, QList<QKeySequence>>;

    EditorCommands();
    void loadLayout();
    ~EditorCommands() override;
    void add(const QString &id, QAction *action, const QKeySequence &shortcut = {}, KActionCategory *category = nullptr);
    void add(const QString &id, QAction *action, const QKeySequence &shortcut, const QString &category);
    QAction *add(const QString &id, const QString &text, const QObject *receiver, const char *member, const QIcon &icon = {},
                 const QKeySequence &shortcut = {}, KActionCategory *category = nullptr);
    QAction *add(const QString &id, const QString &text, const QObject *receiver, const char *member, const QIcon &icon,
                 const QKeySequence &shortcut, const QString &category);

    KActionCategory *category(const QString &id, const QString &label);
    QList<QAction *> categoryActions(const QString &id) const;
    QMap<QString, QString> mappableActions() const;
    QVariantList search(const QString &query) const;
    Shortcuts shortcuts() const;
    void restoreShortcuts(const Shortcuts &saved);
    void bindShortcuts(QWindow *window);
    bool triggerMonitorShortcut(const QKeyEvent &event) const;

private:
    QHash<QString, KActionCategory *> m_categories;
    QSet<QString> m_mappable;
    class WindowShortcuts;
    QPointer<WindowShortcuts> m_shortcuts;
};
