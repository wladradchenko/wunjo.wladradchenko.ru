// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import online.wunjo.make as Wunjo

Wunjo.SettingsIconButton {
    id: button
    background: Rectangle {
        radius: 4
        color: button.checked ? Qt.alpha(button.palette.highlight, 0.24)
                              : button.hovered ? Qt.alpha(button.palette.text, 0.09) : "transparent"
        border.color: button.checked ? button.palette.highlight : "transparent"
    }
}
