// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import Wunjo.Dock 1.0

DockSeparatorBase {
    objectName: "dockSeparator"
    SystemPalette { id: colors }
    HoverHandler { id: hover }
    color: hover.hovered ? colors.highlight : Qt.tint(colors.window, Qt.alpha(colors.windowText, 0.14))
}
