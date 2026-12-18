// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "editordock.h"
#include <QQuickWindow>

class MainWindow;
class EditorToolBar;
class MenuModel;
class LayoutManagement;

class EditorShell final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(bool titlesVisible READ titlesVisible NOTIFY titlesChanged)
public:
    static void configureDocks();
    explicit EditorShell(MainWindow *controller);
    QQuickWindow *window() const { return m_window; }
    EditorDockArea *area() const { return m_area; }
    QuickPanel *statusPanel() const { return m_status; }
    void bindActions(LayoutManagement *layouts, const QList<QAction *> &menus, const QList<QAction *> &statusActions);
    Q_INVOKABLE void openMenu();
    void setStatusVisible(bool visible);
    EditorToolBar *mainToolbar() const { return m_toolbar; }
    void setMenuVisible(bool visible);
    void setToolLabel(const QString &label);
    void setZoom(int value);
    void showZoomHint();
    void setToolMode(bool inserting, bool overwriting);
    void saveGeometry();
    bool titlesVisible() const;
    Q_INVOKABLE QVariantList searchCommands(const QString &query) const;
    Q_INVOKABLE void runCommand(QAction *action, QPointF position);
    Q_INVOKABLE void menu(QAction *action, QPointF position);
    Q_INVOKABLE QString iconName(QAction *action) const;
    Q_INVOKABLE void zoom(int value);
    Q_INVOKABLE void prepareDockReturn(QQuickWindow *floating);
    Q_INVOKABLE void toggleAutoHide(QObject *bar);
    Q_INVOKABLE QStringList panelNames(QObject *group) const;
    Q_INVOKABLE bool isOverlay(QObject *bar) const;
    Q_INVOKABLE void togglePanel(const QString &id);
    Q_INVOKABLE void restorePanel(const QString &id);

Q_SIGNALS:
    void titlesChanged();

private:
    bool eventFilter(QObject *watched, QEvent *event) override;
    MainWindow *const m_controller;
    QQuickWindow *m_window;
    EditorDockArea *m_area;
    QuickPanel *m_status;
    QuickPanel *m_header{nullptr};
    QuickPanel *m_footer;
    EditorToolBar *m_toolbar;
    MenuModel *m_applicationMenu;
};
