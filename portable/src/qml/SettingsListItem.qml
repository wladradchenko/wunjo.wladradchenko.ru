// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.ItemDelegate {
    id: row
    horizontalPadding: 9
    verticalPadding: 4
    icon.color: highlighted ? palette.highlightedText : palette.text
    background: Rectangle {
        radius: 5
        color: row.highlighted ? row.palette.highlight
                               : row.down || row.hovered ? Qt.alpha(row.palette.text, 0.08) : "transparent"
        border.width: row.visualFocus ? 1 : 0
        border.color: row.palette.highlight
    }
}
