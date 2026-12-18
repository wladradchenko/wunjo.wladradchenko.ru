// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.MenuItem {
    id: entry
    horizontalPadding: 9
    verticalPadding: 5
    icon.width: 16
    icon.height: 16
    background: Rectangle {
        implicitWidth: 176
        implicitHeight: 32
        radius: 5
        color: entry.highlighted || entry.down ? Qt.alpha(entry.palette.link, entry.down ? 0.23 : 0.14) : "transparent"
    }
}
