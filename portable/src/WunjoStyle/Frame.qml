// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.Frame {
    id: control
    background: Rectangle {
        radius: 8
        color: Qt.alpha(control.palette.windowText, 0.025)
        border.color: Qt.alpha(control.palette.windowText, 0.09)
    }
}
