// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "editordock.h"

class DockArea final : public EditorDockArea
{
public:
    explicit DockArea(QQuickItem *parent);
    static KDDockWidgets::Core::View *createRail(KDDockWidgets::Core::SideBar *bar, KDDockWidgets::Core::View *parent);
    static void toggleAutoHide(QObject *bar);
    static bool isOverlay(QObject *bar);

private:
    QRect centralAreaGeometry() const override;
    QMargins centerWidgetMargins() const override { return {}; }
};
