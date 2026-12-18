// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.ItemDelegate {
    id: entry
    icon.color: highlighted ? palette.highlightedText : palette.text
    background: Rectangle {
        implicitWidth: 100
        implicitHeight: 34
        radius: 5
        color: entry.highlighted ? entry.palette.highlight
             : entry.down || entry.hovered ? Qt.alpha(entry.palette.link, entry.down ? 0.21 : 0.12) : "transparent"
        border.color: entry.visualFocus ? entry.palette.link : "transparent"
    }
}
