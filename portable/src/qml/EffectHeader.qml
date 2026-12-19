// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import org.kde.ki18n
import online.wunjo.make as Wunjo

Rectangle {
    id: root
    required property var host
    required property string label
    required property bool builtIn
    required property bool movable
    required property bool collapsible
    required property bool collapsed
    required property bool disabled
    required property bool hiddenKeys
    required property var zone
    required property var parameters
    property bool canMoveUp
    property bool canMoveDown
    property int instances
    property bool active
    property int zoneStart
    property int zoneEnd
    property bool choosingRegion
    property url regionFolder
    property var regionFilters: []
    implicitHeight: heading.height + (zoneFields.visible ? zoneFields.implicitHeight + 4 : 0)
    radius: 6
    property real addedHighlight: 0
    color: active || hover.hovered ? Qt.tint(palette.window, Qt.alpha(palette.link, active ? 0.13 + addedHighlight : 0.06)) : palette.alternateBase
    border.color: Qt.alpha(palette.link, addedHighlight * 3)
    function highlightAdded() { highlightFade.restart() }
    NumberAnimation on addedHighlight {
        id: highlightFade
        running: false
        from: 0.22
        to: 0
        duration: 1100
        easing.type: Easing.InOutQuad
    }
    HoverHandler { id: hover }

    component Tool: Wunjo.SettingsIconButton {
        implicitHeight: 26
        implicitWidth: root.width < 340 ? 21 : 25
        padding: 2
    }

    GridLayout {
        id: heading
        readonly property bool compact: width < 345
        columns: compact ? 1 : 2
        columnSpacing: 0
        rowSpacing: 0
        anchors.left: parent.left
        anchors.right: parent.right
        height: implicitHeight
        anchors.leftMargin: 2
        anchors.rightMargin: 2
        RowLayout {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            Layout.minimumHeight: 32
            spacing: 0
            Tool {
                enabled: root.collapsible
                symbol: !enabled ? "show-all-effects" : root.collapsed ? "go-next" : "go-down"
                label: root.collapsed ? KI18n.i18n("Expand Effect") : KI18n.i18n("Collapse Effect")
                onClicked: root.host.command("collapse", true)
                MouseArea {
                    anchors.fill: parent
                    onPressed: mouse => {
                        if (mouse.modifiers & Qt.ShiftModifier)
                            root.host.command("all", true)
                        else
                            mouse.accepted = false
                    }
                }
            }
            Label {
                visible: root.instances > 1
                text: root.instances
                rightPadding: 5
                ToolTip.visible: counter.hovered
                ToolTip.text: KI18n.i18n("%1 instances of this effect in the group", root.instances)
                HoverHandler { id: counter }
            }
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                Layout.fillHeight: true
                font.bold: true
                text: root.label
                opacity: root.disabled ? 0.52 : 1
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
                maximumLineCount: 3
                elide: Text.ElideRight
                verticalAlignment: Text.AlignVCenter
                ToolTip.visible: pointer.containsMouse && truncated && !pointer.pressed
                ToolTip.text: text
                MouseArea {
                    id: pointer
                    property point start
                    property bool dragging: false
                    anchors.fill: parent
                    hoverEnabled: true
                    onPressed: mouse => {
                        root.forceActiveFocus(Qt.MouseFocusReason)
                        start = Qt.point(mouse.x, mouse.y)
                        dragging = false
                        if (!root.active)
                            root.host.command("active", true)
                    }
                    onPositionChanged: mouse => {
                        if (pressed && root.movable && !dragging && Math.abs(start.x - mouse.x) + Math.abs(start.y - mouse.y) >= drag.threshold) {
                            dragging = true
                            root.host.command("drag", !!(mouse.modifiers & Qt.AltModifier))
                        }
                    }
                    onDoubleClicked: if (root.collapsible) root.host.command("collapse", true)
                }
            }
        }
        GridLayout {
            readonly property int capacity: Math.max(1, Math.floor(heading.width / 21))
            Layout.alignment: capacity < 8 ? Qt.AlignHCenter : Qt.AlignRight
            Layout.minimumWidth: 0
            columns: capacity >= 8 ? 8 : Math.min(4, capacity)
            columnSpacing: 0
            rowSpacing: 0
            Tool {
                visible: !root.collapsed
                symbol: root.hiddenKeys ? "keyframe-disable" : "keyframe"
                label: root.hiddenKeys ? KI18n.i18n("Show Keyframes") : KI18n.i18n("Hide Keyframes")
                onClicked: root.host.command("keys", true)
            }
            Tool {
                visible: !root.collapsed && !root.builtIn
                symbol: "zoom-fit-width"
                label: root.zone.text
                checked: root.zone.checked
                onClicked: Qt.callLater(root.zone.trigger)
            }
            Tool {
                symbol: root.disabled ? "hint" : "visibility"
                label: root.disabled ? KI18n.i18n("Enable Effect") : KI18n.i18n("Disable Effect")
                onClicked: root.host.command("toggle", true)
            }
            Wunjo.EffectPresetButton {
                backend: root.parameters
                enabled: !root.builtIn || !root.disabled
                implicitHeight: 26
                implicitWidth: root.width < 340 ? 21 : 25
                padding: 2
            }
            Tool {
                symbol: "help-about"
                label: KI18n.i18n("Open effect documentation in browser")
                onClicked: root.host.command("info", true)
            }
            Tool {
                visible: root.movable
                enabled: root.canMoveUp
                symbol: "selection-raise"
                label: KI18n.i18n("Move effect up")
                onClicked: root.host.command("up", true)
            }
            Tool {
                visible: root.movable
                enabled: root.canMoveDown
                symbol: "selection-lower"
                label: KI18n.i18n("Move effect down")
                onClicked: root.host.command("down", true)
            }
            Tool {
                symbol: root.builtIn ? "edit-reset" : "edit-delete"
                label: root.builtIn ? KI18n.i18n("Reset Effect") : KI18n.i18n("Delete effect")
                onClicked: root.host.command("delete", true)
            }
        }
    }

    GridLayout {
        id: zoneFields
        visible: !root.collapsed && !!root.zone?.checked
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.margins: 5
        y: heading.height + 2
        columns: width < 350 ? 1 : 2
        rowSpacing: 2
        Repeater {
            model: 2
            RowLayout {
                id: row
                required property int index
                readonly property string command: index === 0 ? "zoneIn" : "zoneOut"
                Layout.fillWidth: true
                spacing: 2
                Label { text: row.index === 0 ? KI18n.i18n("In:") : KI18n.i18n("Out:") }
                Tool {
                    symbol: row.index === 0 ? "zone-in" : "zone-out"
                    label: row.index === 0 ? KI18n.i18n("Set zone in") : KI18n.i18n("Set zone out")
                    onClicked: root.host.command(row.command, -1)
                }
                Wunjo.MarkerTimecodeField {
                    backend: root.host
                    frame: row.index === 0 ? root.zoneStart : root.zoneEnd
                    Layout.fillWidth: true
                    Layout.minimumWidth: 105
                    Layout.preferredHeight: 27
                    onFrameEdited: value => root.host.command(row.command, value)
                }
            }
        }
    }

    Dialogs.FileDialog {
        visible: root.choosingRegion
        currentFolder: root.regionFolder
        nameFilters: root.regionFilters
        onAccepted: {
            root.choosingRegion = false
            root.host.command("region", selectedFile)
        }
        onRejected: root.choosingRegion = false
    }
}
