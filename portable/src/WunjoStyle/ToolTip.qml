// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.ToolTip {
    id: control
    padding: 7
    horizontalPadding: 10
    contentItem: Text {
        text: control.text
        font: control.font
        color: control.palette.toolTipText
        wrapMode: Text.Wrap
    }
    background: Rectangle {
        radius: 6
        color: control.palette.toolTipBase
        border.color: Qt.alpha(control.palette.toolTipText, 0.16)
    }
}
