// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import online.wunjo.make
import org.kde.ki18n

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
            readonly property int length: Math.min(200, caption.implicitWidth + 24) + pin.width
            width: rail.vertical ? rail.width : length
            height: rail.vertical ? length : rail.height
            ItemDelegate {
                objectName: "reveal_" + tab.modelData.uniqueName
                x: (parent.width - width - (rail.vertical ? 0 : pin.width)) / 2
                y: (parent.height - height - (rail.vertical ? pin.height : 0)) / 2
                rotation: rail.vertical ? (rail.reverse ? -90 : 90) : 0
                width: tab.length - pin.width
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
                ToolTip.visible: hovered
                ToolTip.text: KI18n.i18n("Show %1", caption.text)
                ToolTip.delay: 500
                onClicked: editorShell.togglePanel(tab.modelData.uniqueName)
            }
            SettingsIconButton {
                id: pin
                objectName: "pin_" + tab.modelData.uniqueName
                width: 26
                height: 26
                x: rail.vertical ? (parent.width - width) / 2 : parent.width - width
                y: rail.vertical ? parent.height - height : (parent.height - height) / 2
                symbol: "sidebar-expand-right"
                rotation: rail.vertical ? (rail.reverse ? 180 : 0) : (rail.reverse ? -90 : 90)
                symbolSize: 16
                label: KI18n.i18n("Pin %1 back in the layout", caption.text)
                onClicked: Qt.callLater(editorShell.restorePanel, tab.modelData.uniqueName)
            }
        }
    }
}
