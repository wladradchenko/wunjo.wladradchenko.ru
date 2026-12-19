// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.ToolTip {
    id: control
    // Native monitor surfaces can cover popups painted inside a Quick scene.
    popupType: Basic.Popup.Window
    implicitWidth: Math.min(360, Math.ceil(implicitContentWidth) + leftPadding + rightPadding + 1)
    // Qt shares the attached ToolTip across windows, including modal dialogs.
    onOpened: {
        const host = parent?.Window.window
        const popup = contentItem.Window.window
        if (host && popup && popup !== host && popup.transientParent !== host)
            popup.raise()
    }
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
