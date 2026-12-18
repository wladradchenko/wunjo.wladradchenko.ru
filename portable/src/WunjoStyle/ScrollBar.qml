// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.ScrollBar {
    id: control
    padding: 2
    background: Item {}
    contentItem: Rectangle {
        implicitWidth: 6
        implicitHeight: 6
        radius: 3
        color: Qt.alpha(control.palette.windowText, control.pressed ? 0.56 : control.hovered ? 0.42 : 0.22)
        visible: control.size < 1 && control.policy !== Basic.ScrollBar.AlwaysOff
    }
}
