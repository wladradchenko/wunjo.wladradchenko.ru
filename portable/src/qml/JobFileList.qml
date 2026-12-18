// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: root
    required property var files
    property int current: -1
    Layout.fillWidth: true
    Layout.fillHeight: true
    Layout.minimumHeight: 78
    implicitHeight: 130
    color: palette.base
    border.color: palette.mid
    radius: 4
    onCurrentChanged: list.currentIndex = current
    ListView {
        id: list
        anchors.fill: parent
        anchors.margins: 5
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        model: root.files
        currentIndex: -1
        onCountChanged: if (root.current >= 0) currentIndex = root.current
        ScrollBar.vertical: ScrollBar { id: bar }
        delegate: ItemDelegate {
            id: row
            required property int index
            required property string modelData
            width: list.width - (bar.visible ? bar.width + 5 : 0)
            horizontalPadding: 8
            verticalPadding: 7
            highlighted: ListView.isCurrentItem
            Accessible.name: modelData
            ToolTip.visible: hovered && caption.truncated
            ToolTip.text: modelData
            onClicked: list.currentIndex = index
            background: Rectangle {
                radius: 3
                color: row.highlighted ? palette.highlight : row.index % 2 ? palette.alternateBase : palette.base
            }
            contentItem: Label {
                id: caption
                color: row.highlighted ? palette.highlightedText : palette.text
                text: row.modelData
                textFormat: Text.PlainText
                elide: Text.ElideMiddle
                verticalAlignment: Text.AlignVCenter
            }
        }
    }
}
