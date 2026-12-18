// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "widgets/quickpanel.h"
#include <QQuickItem>
#include <QQuickWindow>
#include <kddockwidgets/qtquick/DockWidget.h>
#include <kddockwidgets/qtquick/MainWindow.h>

using EditorDock = KDDockWidgets::QtQuick::DockWidget;
using EditorDockArea = KDDockWidgets::QtQuick::MainWindow;
using EditorSurface = QQuickItem;

namespace EditorWorkspace {
// The dock takes ownership of the surface in MainWindow::addDock.
inline QObject *panelParent(QObject *owner)
{
    auto *surface = new QQuickItem;
    surface->setParent(owner);
    surface->setFlag(QQuickItem::ItemIsFocusScope);
    return surface;
}

inline EditorSurface *surface(const QuickPanel *panel)
{
    return qobject_cast<QQuickItem *>(panel->parent());
}

inline EditorDock *dock(const QuickPanel *panel)
{
    return qobject_cast<EditorDock *>(surface(panel)->parent());
}

inline bool hasFocus(const QuickPanel *panel)
{
    auto *root = panel->rootObject();
    auto *focus = root && root->window() ? root->window()->activeFocusItem() : nullptr;
    return focus && (root == focus || root->isAncestorOf(focus));
}

inline bool hasFocus(EditorDock *dock)
{
    return dock && dock->guestItem() && dock->guestItem()->hasActiveFocus();
}
}
