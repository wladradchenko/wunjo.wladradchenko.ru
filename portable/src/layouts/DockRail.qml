// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls

Rectangle {
    id: rail
    required property bool vertical
    required property bool reverse
    property var panels: []
    color: palette.window
    ListView {
        id: tabs
        anchors.fill: parent
        anchors.leftMargin: rail.vertical ? 0 : rail.height
        anchors.rightMargin: anchors.leftMargin
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        orientation: rail.vertical ? ListView.Vertical : ListView.Horizontal
        model: rail.panels
        spacing: 2
        delegate: Item {
            id: tab
            required property var modelData
            readonly property int length: Math.min(200, caption.implicitWidth + 24)
            width: rail.vertical ? rail.width : length
            height: rail.vertical ? length : rail.height
            ItemDelegate {
                objectName: "reveal_" + tab.modelData.uniqueName
                anchors.centerIn: parent
                rotation: rail.vertical ? (rail.reverse ? -90 : 90) : 0
                width: tab.length
                height: 30
                horizontalPadding: 10
                verticalPadding: 3
                Accessible.name: caption.text
                background: Rectangle {
                    radius: 3
                    color: parent.hovered || tab.modelData.isOpen ? Qt.alpha(palette.highlight, 0.18) : palette.alternateBase
                }
                contentItem: Label {
                    id: caption
                    text: tab.modelData.title
                    textFormat: Text.PlainText
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                }
                onClicked: editorShell.togglePanel(tab.modelData.uniqueName)
            }
        }
    }
}
