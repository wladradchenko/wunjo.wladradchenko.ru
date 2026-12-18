// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Pane {
    id: root
    required property var backend
    required property var curve
    property int sourceLimit: lastFrame
    property bool canRemove: false
    required property var points
    required property int lastFrame
    property int selected: -1
    property int sourceCursor: 0
    property int outputCursor: 0
    property bool pitch: true
    property bool blending: false
    property bool preserve: true
    property bool needsTranscode: false
    readonly property var current: points[selected]
    readonly property int atCursor: points.findIndex(p => p.output === outputCursor)
    signal seek(bool source, int frame)
    signal selectPoint(int index)
    function movePoint(index, source, frame) {
        curve.movePoint(index, source, frame, graph.selection)
    }
    signal changeSpeed(bool before, real speed)
    signal stepPoint(bool next)
    signal togglePoint()
    signal optionsEdited(bool pitch, bool blending, bool preserve)
    signal removeEffect()
    signal transcode()
    padding: 8
    implicitWidth: 400
    implicitHeight: 370
    background: Rectangle { color: root.palette.window }

    function speed(index) {
        if (index <= 0 || index >= points.length) return 0
        const a = points[index - 1]
        const b = points[index]
        return 100 * (b.source - a.source) / (b.output - a.output)
    }

    component CenterButton: SettingsIconButton {
        required property bool source
        symbol: "align-horizontal-center"
        label: KI18n.i18n("Move selected keyframe to cursor")
        enabled: !!root.current
        implicitHeight: 26
        onClicked: root.movePoint(root.selected, source, source ? root.sourceCursor : root.outputCursor)
    }
    SettingsNotice {
        anchors.left: parent.left
        anchors.right: parent.right
        visible: root.needsTranscode
        warning: true
        showIcon: false
        text: KI18n.i18n("Time remap does not work on clip with B frames.")
        actionText: KI18n.i18n("Transcode")
        onActionTriggered: root.transcode()
    }
    ColumnLayout {
        anchors.fill: parent
        visible: !root.needsTranscode
        enabled: root.points.length > 0
        spacing: 4
        RowLayout {
            spacing: 1
            Label { text: KI18n.i18n("Source clip") }
            CenterButton { source: true }
            Item { Layout.fillWidth: true }
            SettingsIconButton {
                symbol: "keyframe-previous"
                label: KI18n.i18n("Go to previous keyframe")
                onClicked: root.stepPoint(false)
            }
            SettingsIconButton {
                objectName: "togglePoint"
                symbol: root.atCursor < 0 ? "keyframe-add" : "keyframe-remove"
                label: root.atCursor < 0 ? KI18n.i18n("Add keyframe") : KI18n.i18n("Delete keyframe")
                enabled: root.outputCursor >= 0 && root.atCursor !== 0 && root.atCursor !== root.points.length - 1
                onClicked: root.togglePoint()
            }
            SettingsIconButton {
                symbol: "keyframe-next"
                label: KI18n.i18n("Go to next keyframe")
                onClicked: root.stepPoint(true)
            }
            SettingsIconButton {
                symbol: "edit-delete"
                label: KI18n.i18n("Remove Time Remap")
                enabled: root.canRemove
                onClicked: root.removeEffect()
            }
        }
        RemapGraph {
            id: graph
            onStep: next => root.stepPoint(next)
            Layout.fillHeight: true
            Layout.fillWidth: true
            points: root.points
            selected: root.selected
            sourceCursor: root.sourceCursor
            outputCursor: root.outputCursor
            lastFrame: root.lastFrame
            onSeek: (source, frame) => root.seek(source, frame)
            onSelect: index => root.selectPoint(index)
            onMovePoint: (index, source, frame) => root.movePoint(index, source, frame)
        }
        RowLayout {
            spacing: 1
            Label { text: KI18n.i18n("Output") }
            CenterButton { source: false }
        }
        GridLayout {
            enabled: !!root.current
            columns: 2
            columnSpacing: 10
            rowSpacing: 3
            Layout.fillWidth: true
            Label { text: KI18n.i18n("Source time") }
            Label { text: KI18n.i18n("Output time") }
            ClipTimeField {
                relativeEditing: true
                Layout.fillWidth: true
                Layout.minimumWidth: 130
                backend: root.backend
                onBackendChanged: refresh()
                frame: root.current?.source ?? 0
                maximumFrame: root.sourceLimit
                onFrameEdited: n => root.movePoint(root.selected, true, n)
            }
            ClipTimeField {
                relativeEditing: true
                Layout.fillWidth: true
                Layout.minimumWidth: 130
                backend: root.backend
                onBackendChanged: refresh()
                frame: root.current?.output ?? 0
                onFrameEdited: n => root.movePoint(root.selected, false, n)
            }
            Label { text: KI18n.i18n("Speed before") }
            Label { text: KI18n.i18n("After") }
            SpeedField {
                enabled: root.selected > 0
                speed: root.speed(root.selected)
                onEdited: n => root.changeSpeed(true, Math.max(-100000, Math.min(100000, n)))
            }
            SpeedField {
                enabled: root.selected < root.points.length - 1
                speed: root.speed(root.selected + 1)
                onEdited: n => root.changeSpeed(false, Math.max(-100000, Math.min(100000, n)))
            }
        }
        GridLayout {
            Layout.fillWidth: true
            columns: 2
            uniformCellWidths: true
            CheckBox {
                Layout.fillWidth: true
                text: KI18n.i18n("Pitch compensation")
                checked: root.pitch
                onToggled: root.optionsEdited(checked, root.blending, root.preserve)
            }
            CheckBox {
                Layout.fillWidth: true
                text: KI18n.i18n("Frame blending")
                checked: root.blending
                onToggled: root.optionsEdited(root.pitch, checked, root.preserve)
            }
        }
        CheckBox {
            text: KI18n.i18n("Preserve speed of next keyframes")
            checked: root.preserve
            onToggled: root.optionsEdited(root.pitch, root.blending, checked)
        }
    }
}
