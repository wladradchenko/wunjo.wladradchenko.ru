// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.Menu {
    id: control
    background: Rectangle {
        // Basic.Menu relies on its background for width. The ListView only
        // supplies a height, so an unsized window menu can collapse to 1 px.
        implicitWidth: {
            let width = 200
            for (let i = 0; i < control.count; ++i) {
                const entry = control.itemAt(i)
                if (entry)
                    width = Math.max(width, entry.implicitWidth + control.leftPadding + control.rightPadding)
            }
            return Math.min(640, Math.ceil(width))
        }
        radius: 8
        color: control.palette.window
        border.color: Qt.alpha(control.palette.windowText, 0.18)
    }
}
