// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.GroupBox {
    id: control
    background: Rectangle {
        y: control.topPadding - control.padding
        height: control.height - y
        radius: 8
        color: Qt.alpha(control.palette.windowText, 0.025)
        border.color: Qt.alpha(control.palette.windowText, 0.09)
    }
}
