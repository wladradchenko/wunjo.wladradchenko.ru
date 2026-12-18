// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

ColumnLayout {
    id: root
    required property var host
    required property var groups
    required property var sameOnly
    required property var split
    required property var stack
    required property var mask
    required property var save
    required property var help
    required property var timeline
    required property var transitions
    property bool stackActive
    property bool splitActive
    property bool timelineActive
    property string compositionId
    property bool switchVisible
    property string title
    property string warning
    property string logText
    spacing: 3

    component Tool: Wunjo.SettingsIconButton {
        required property var sourceAction
        implicitHeight: 27
        implicitWidth: root.width < 330 ? 22 : 26
        padding: 2
        visible: sourceAction.visible
        enabled: sourceAction.enabled
        label: sourceAction.toolTip
        onClicked: Qt.callLater(sourceAction.trigger)
    }

    GridLayout {
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        Layout.margins: 5
        columns: root.width < 415 ? 1 : 2
        rowSpacing: 4
        columnSpacing: 4
        Label {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            leftPadding: 6
            visible: !root.switchVisible
            text: root.title
            textFormat: Text.PlainText
            font.weight: Font.DemiBold
            wrapMode: Text.Wrap
            maximumLineCount: 3
            elide: Text.ElideRight
            ToolTip.visible: truncated && hover.hovered
            ToolTip.text: text
            HoverHandler { id: hover }
        }
        EditorComboBox {
            visible: root.switchVisible
            Layout.fillWidth: true
            Layout.minimumWidth: 50
            implicitHeight: 28
            model: root.transitions
            textRole: "label"
            valueRole: "id"
            currentIndex: root.transitions.findIndex(item => item.id === root.compositionId)
            popup.popupType: Popup.Window
            popup.height: Math.min(340, popup.implicitHeight)
            ToolTip.visible: hovered
            ToolTip.text: KI18n.i18n("Change composition type")
            onActivated: index => root.host.command("transition", valueAt(index))
        }
        Flow {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            Layout.preferredWidth: 206
            spacing: 1
            Tool { sourceAction: root.groups; symbol: "link"; checked: sourceAction.checked }
            Wunjo.SettingsIconButton {
                implicitWidth: 17
                implicitHeight: 27
                visible: root.groups.visible
                symbol: "go-down"
                label: root.groups.toolTip
                onClicked: groupMenu.popup(this, 0, height)
                EditorMenu {
                    id: groupMenu
                    popupType: Popup.Window
                    MenuItem {
                        text: root.sameOnly.text
                        checkable: true
                        checked: root.sameOnly.checked
                        onTriggered: Qt.callLater(root.sameOnly.trigger)
                    }
                }
            }
            Tool { sourceAction: root.mask; symbol: "path-mask-edit"; checked: sourceAction.checked }
            Tool { sourceAction: root.save; symbol: "document-save-all" }
            Tool { sourceAction: root.split; symbol: root.splitActive ? "view-right-close" : "view-split-left-right" }
            Tool { sourceAction: root.stack; symbol: root.stackActive ? "visibility" : "hint" }
            Tool { sourceAction: root.help; symbol: "help-about" }
            Tool { sourceAction: root.timeline; symbol: root.timelineActive ? "keyframe" : "keyframe-disable" }
        }
    }
    Frame {
        visible: root.warning.length > 0
        Layout.fillWidth: true
        padding: 6
        background: Rectangle {
            radius: 4
            color: Qt.tint(root.palette.window, "#20e9ad4a")
            border.color: "#99e9ad4a"
        }
        contentItem: RowLayout {
            Label { Layout.fillWidth: true; wrapMode: Text.Wrap; text: root.warning }
            Button {
                visible: root.logText.length > 0
                text: KI18n.i18n("Show log")
                onClicked: root.host.command("log", root.logText)
            }
            Wunjo.SettingsIconButton {
                symbol: "dialog-close"
                label: KI18n.i18n("Close")
                onClicked: root.warning = ""
            }
        }
    }
}
