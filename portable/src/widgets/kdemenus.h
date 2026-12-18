// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

class QAction;
class MenuModel;
class QMenu;

// Import native KDE action menus into the Qt Quick menu model.
namespace KdeMenus {
MenuModel *fromNative(QMenu *menu);
MenuModel *forAction(QAction *action);
}
