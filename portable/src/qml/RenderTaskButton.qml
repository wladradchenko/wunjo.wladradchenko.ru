// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Row {
    id: root
    required property var task
    property int iconSize: 16
    property int buttonWidth: 31
    readonly property var command: task?.activeCommand
    readonly property string name: task?.command?.objectName ?? ""
    readonly property string caption: command?.toolTip || command?.text || ""
    readonly property string remaining: task?.remaining ?? ""
    readonly property bool busy: task?.busy ?? false
    readonly property real progress: task?.progress ?? 0
    height: implicitHeight
    width: implicitWidth

    SettingsIconButton {
        id: primary
        objectName: root.name
        implicitWidth: root.buttonWidth
        implicitHeight: Math.max(30, root.iconSize + 6)
        enabled: root.command?.enabled ?? false
        symbol: root.task?.symbol(root.task.command) ?? ""
        symbolSize: root.iconSize
        label: !root.busy ? root.caption : root.caption + " " + Math.round(root.progress * 100) + "%"
               + (root.remaining ? " (" + root.remaining + ")" : "")
        onClicked: Qt.callLater(root.command.trigger)
        Rectangle {
            visible: root.busy || root.progress < 0
            anchors.bottom: parent.bottom
            anchors.horizontalCenter: parent.horizontalCenter
            width: parent.width - 4
            height: 3
            radius: 1.5
            color: root.busy ? Qt.alpha(primary.palette.windowText, 0.24) : "#db5353"
            Rectangle {
                width: parent.width * Math.max(0, root.progress)
                height: parent.height
                radius: parent.radius
                color: primary.palette.link
            }
        }
    }
    SettingsIconButton {
        id: more
        objectName: root.name + "Options"
        implicitWidth: 17
        implicitHeight: primary.implicitHeight
        symbol: "go-down"
        label: KI18n.i18n("More Options…")
        onClicked: menu.popup(root, 0, root.height + 4)
    }

    EditorMenu {
        id: menu
        objectName: root.name + "Menu"
        popupType: Popup.Window
        padding: 5
        implicitWidth: Math.max(206, contentWidth + leftPadding + rightPadding)
        background: Rectangle {
            color: menu.palette.window
            radius: 7
            border.color: Qt.alpha(menu.palette.windowText, 0.22)
        }

        Repeater {
            model: root.task?.options ?? []
            delegate: MenuItem {
                id: entry
                required property var modelData
                readonly property var actionRef: modelData.action ?? null
                readonly property bool divider: !actionRef
                property string symbol: root.task?.symbol(actionRef) ?? ""
                property string shortcutText: root.task?.shortcut(actionRef) ?? ""
                Connections {
                    target: entry.actionRef
                    function onChanged() {
                        if (!root.task) return
                        entry.symbol = root.task.symbol(entry.actionRef)
                        entry.shortcutText = root.task.shortcut(entry.actionRef)
                    }
                }
                objectName: actionRef?.objectName ?? ""
                text: (actionRef?.text ?? "").replace(/&(?=[^&])/g, "")
                enabled: actionRef?.enabled ?? false
                visible: actionRef?.visible ?? true
                implicitHeight: divider ? 9 : Math.max(30, implicitContentHeight + 10)
                implicitWidth: implicitContentWidth + 24
                horizontalPadding: 10
                verticalPadding: 0
                Accessible.checkable: actionRef?.checkable ?? false
                Accessible.checked: actionRef?.checked ?? false
                indicator: null
                onTriggered: Qt.callLater(actionRef.trigger)
                background: Rectangle {
                    radius: 4
                    color: entry.highlighted && entry.enabled ? Qt.alpha(menu.palette.link, 0.18) : "transparent"
                    Rectangle {
                        visible: entry.divider
                        anchors.centerIn: parent
                        height: 1
                        width: parent.width - 14
                        color: Qt.alpha(menu.palette.windowText, 0.18)
                    }
                }
                contentItem: RowLayout {
                    spacing: 8
                    opacity: entry.enabled ? 1 : 0.55
                    Kirigami.Icon {
                        Layout.preferredWidth: 16
                        Layout.preferredHeight: 16
                        source: entry.actionRef?.checked ? "dialog-ok" : entry.symbol
                        isMask: true
                        color: menu.palette.active.windowText
                    }
                    Label {
                        Layout.fillWidth: true
                        text: entry.text
                        textFormat: Text.PlainText
                        color: menu.palette.active.windowText
                    }
                    Label {
                        visible: text.length > 0
                        text: entry.shortcutText
                        color: menu.palette.active.windowText
                        opacity: 0.7
                    }
                }
            }
        }
    }
}
