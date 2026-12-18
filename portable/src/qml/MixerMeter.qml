// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import org.kde.ki18n

Item {
    id: root
    required property var controls
    required property var levels
    required property int channels
    property bool horizontal: false
    signal resetPeaks()
    readonly property int axisWidth: horizontal ? 12 : width < 50 ? 21 : 28
    readonly property int meterHeight: Math.max(1, horizontal ? width - 10 : height - 18)
    readonly property real laneWidth: ((horizontal ? height : width) - axisWidth) / Math.max(1, channels)
    readonly property color ink: paletteColors.windowText
    SystemPalette { id: paletteColors }

    function meterPosition(level: real): real {
        return controls?.meterPosition(level) ?? 0
    }
    // Keep the last gradient while the toolbar releases its controller.
    property var stops
    Binding on stops {
        when: !!root.controls
        value: root.controls?.stops
        restoreMode: Binding.RestoreNone
    }
    Gradient {
        id: meterGradient
        GradientStop { position: root.stops[0].position; color: root.stops[0].color }
        GradientStop { position: root.stops[1].position; color: root.stops[1].color }
        GradientStop { position: root.stops[2].position; color: root.stops[2].color }
        GradientStop { position: root.stops[3].position; color: root.stops[3].color }
        GradientStop { position: root.stops[4].position; color: root.stops[4].color }
        GradientStop { position: root.stops[5].position; color: root.stops[5].color }
    }
    Repeater {
        model: root.horizontal ? (root.width > 260 ? [-48,-36,-24,-18,-12,-6,0] : root.width > 130 ? [-36,-18,-6,0] : [-24,0])
                               : root.meterHeight > 265 ? [0, -6, -12, -18, -24, -30, -36, -42, -48]
                               : root.meterHeight > 128 ? [0, -6, -12, -18, -24, -30, -42]
                               : root.meterHeight > 78 ? [0, -12, -24, -42] : root.meterHeight > 40 ? [0, -18, -42] : [0, -42]
        delegate: Label {
            required property int modelData
            width: root.horizontal ? implicitWidth : root.axisWidth - 4
            horizontalAlignment: Text.AlignRight
            text: modelData
            font.pixelSize: 10
            opacity: 0.68
            x: root.horizontal ? Math.max(0, root.meterHeight * root.meterPosition(modelData) - width / 2) : 0
            y: root.horizontal ? root.height - root.axisWidth : Math.round(11 + root.meterHeight * (1 - root.meterPosition(modelData)) - height / 2)
        }
    }
    Repeater {
        model: root.channels
        delegate: Item {
            id: lane
            required property int index
            property real peak: -100
            property real level: -100
            width: Math.max(1, root.laneWidth - 1)
            height: root.meterHeight
            transformOrigin: Item.TopLeft
            rotation: root.horizontal ? 90 : 0
            x: root.horizontal ? root.meterHeight : root.axisWidth + index * root.laneWidth
            y: root.horizontal ? index * root.laneWidth : 11
            function reset() {
                clipping.stop()
                peak = level
            }
            function sample() {
                level = Math.min(0, Math.max(-100, root.levels[index] ?? -100))
                peak = Math.max(level, peak - 0.2)
                if (level >= 0)
                    clipping.restart()
            }
            Component.onCompleted: sample()
            Connections {
                target: root
                function onResetPeaks() { lane.reset() }
                function onLevelsChanged() { lane.sample() }
                function onEnabledChanged() { if (!root.enabled) lane.reset() }
            }
            Timer { id: clipping; interval: 4000 }
            Rectangle {
                y: -9
                width: parent.width
                height: 5
                color: clipping.running ? "#e8463a" : Qt.alpha(root.ink, 0.16)
            }
            Rectangle {
                anchors.fill: parent
                color: Qt.alpha(root.ink, 0.1)
            }
            Item {
                anchors.bottom: parent.bottom
                width: parent.width
                height: parent.height * root.meterPosition(lane.level)
                clip: true
                Rectangle {
                    width: parent.width
                    height: lane.height
                    anchors.bottom: parent.bottom
                    gradient: meterGradient
                }
            }
            Repeater {
                model: root.controls?.blocks ? Math.floor(lane.height / 4) : 0
                delegate: Rectangle {
                    required property int index
                    y: index * 4
                    height: 1
                    width: lane.width
                    color: paletteColors.window
                }
            }
            Rectangle {
                visible: lane.peak > -70
                y: Math.max(0, Math.round(lane.height * (1 - root.meterPosition(lane.peak))) - 1)
                width: lane.width
                height: 2
                color: root.controls?.colorful ? root.controls.peakColor(lane.peak) : root.ink
            }
        }
    }
    HoverHandler { id: hover }
    ToolTip.visible: hover.hovered
    ToolTip.delay: 350
    ToolTip.text: Array.from(root.levels, (level, i) =>
        (root.channels === 2 ? (i === 0 ? "L " : "R ") : "CH " + (i + 1) + " ") +
        (level <= -100 ? KI18n.i18n("No audio") : level.toFixed(2) + " dB")).join("\n")
    TapHandler { onTapped: root.resetPeaks() }
    TapHandler { acceptedButtons: Qt.RightButton; onTapped: menu.popup() }
    EditorMenu {
        id: menu
        popupType: Popup.Window
        MenuItem { text: KI18n.i18n("Solid Fill"); checkable: true; checked: !root.controls?.gradient; onTriggered: root.controls.gradient = false }
        MenuItem { text: KI18n.i18n("Gradient Fill"); checkable: true; checked: !!root.controls?.gradient; onTriggered: root.controls.gradient = true }
        MenuSeparator {}
        MenuItem { text: KI18n.i18n("Show Block Lines"); checkable: true; checked: !!root.controls?.blocks; onTriggered: root.controls.blocks = checked }
        MenuSeparator {}
        MenuItem { text: KI18n.i18n("Colorful Peak Indicator"); checkable: true; checked: !!root.controls?.colorful; onTriggered: root.controls.colorful = true }
        MenuItem { text: KI18n.i18n("Monochrome Peak Indicator"); checkable: true; checked: !root.controls?.colorful; onTriggered: root.controls.colorful = false }
    }
}
