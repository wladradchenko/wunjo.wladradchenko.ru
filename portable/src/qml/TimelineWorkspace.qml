// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Item {
    id: root
    required property var backend
    implicitWidth: 800
    implicitHeight: 360

    signal toolbarMenuRequested(point position)
    Item {
        id: tools
        objectName: "timelineToolbar"
        anchors.left: parent.left
        anchors.right: parent.right
        height: children.length ? Math.max(38, children[0].iconSize + 12) : 0
        TapHandler {
            acceptedButtons: Qt.RightButton
            onTapped: eventPoint => root.toolbarMenuRequested(tools.mapToGlobal(eventPoint.position))
        }
    }
    RowLayout {
        id: bar
        anchors.top: tools.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        visible: tabs.count > 1
        height: visible ? 34 : 0
        spacing: 4
        ListView {
            id: tabs
            objectName: "sequenceTabs"
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            orientation: ListView.Horizontal
            model: root.backend.sequences
            currentIndex: root.backend.selected
            highlightMoveDuration: 0
            boundsBehavior: Flickable.StopAtBounds
            WheelHandler {
                onWheel: event => {
                    tabs.contentX = Math.max(0, Math.min(tabs.contentWidth - tabs.width,
                        tabs.contentX - (event.angleDelta.x || event.angleDelta.y)))
                }
            }
            delegate: Row {
                id: tab
                required property int index
                required property var modelData
                height: 34
                UnderlineTabButton {
                    id: label
                    text: tab.modelData.name
                    width: Math.min(204, implicitWidth)
                    checked: tab.index === tabs.currentIndex
                    checkable: false
                    icon.name: tab.modelData.modified ? "document-save" : ""
                    ToolTip.visible: hovered && implicitWidth > width
                    ToolTip.text: text
                    onClicked: root.backend.setCurrentIndex(tab.index)
                    onDoubleClicked: root.backend.onTabBarDoubleClicked(tab.index)
                    TapHandler { acceptedButtons: Qt.MiddleButton; onTapped: root.backend.closeTimelineByIndex(tab.index) }
                    DragHandler {
                        id: drag
                        target: null
                        yAxis.enabled: false
                        onActiveChanged: if (!active) {
                            const point = label.mapToItem(tabs.contentItem, centroid.position)
                            const to = tabs.indexAt(point.x, point.y)
                            if (to >= 0 && to !== tab.index) root.backend.moveSequence(tab.index, to)
                        }
                    }
                }
                SettingsIconButton {
                    symbol: "window-close"
                    symbolSize: 13
                    implicitWidth: 26
                    label: KI18n.i18n("Close %1", tab.modelData.name)
                    onClicked: root.backend.closeTimelineByIndex(tab.index)
                }
            }
        }
        SettingsIconButton {
            symbol: "list-add"
            label: KI18n.i18n("Add Timeline Sequence")
            Accessible.description: KI18n.i18n("Add Timeline Sequence. This will create a new timeline for editing. Each timeline corresponds to a Sequence Clip in the Project Bin")
            onClicked: root.backend.addSequence()
        }
    }
    Item {
        objectName: "sequenceViewport"
        anchors.top: bar.bottom
        anchors.bottom: parent.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        clip: true
    }
}
