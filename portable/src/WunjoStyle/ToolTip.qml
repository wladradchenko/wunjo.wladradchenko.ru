// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.ToolTip {
    id: control
    // A native child cannot own a popup window. In the monitor itself the
    // Quick overlay already paints above the video, including in fullscreen.
    readonly property bool onVideo: parent?.Window.window?.objectName === "monitorVideoWindow"
    popupType: onVideo ? Basic.Popup.Item : Basic.Popup.Window
    implicitWidth: Math.min(onVideo ? Math.max(1, parent.Window.window.width - 12) : 360,
                            360, Math.ceil(implicitContentWidth) + leftPadding + rightPadding + 1)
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
