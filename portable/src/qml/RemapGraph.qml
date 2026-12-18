// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ColumnLayout {
    id: root
    required property var points
    required property int selected
    required property int sourceCursor
    required property int outputCursor
    required property int lastFrame
    property var selection: []
    signal step(bool next)
    onLastFrameChanged: zoom.setValues(0, Math.max(1, lastFrame))
    onSelectedChanged: if (!selection.includes(selected)) selection = []
    function choose(index, toggle) {
        if (toggle) {
            const current = selection.length ? selection : (selected >= 0 ? [selected] : [])
            selection = current.includes(index) ? current.filter(i => i !== index) : current.concat(index)
        } else if (!selection.includes(index)) {
            selection = []
        }
        select(index)
    }
    signal seek(bool source, int frame)
    signal select(int index)
    signal movePoint(int index, bool source, int frame)
    spacing: 2

    Rectangle {
        id: plot
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumHeight: 60
        SystemPalette { id: colors }
        readonly property color accent: Qt.tint(colors.highlight, Qt.alpha(colors.text, 0.35))
        color: colors.base
        border.color: colors.mid
        radius: 4
        clip: true
        readonly property real scaleX: (width - 24) / Math.max(1, zoom.second.value - zoom.first.value)
        function xFor(frame) { return 12 + (frame - zoom.first.value) * scaleX }
        function frameAt(x) {
            return Math.max(0, Math.min(root.lastFrame, Math.round(zoom.first.value + (x - 12) / scaleX)))
        }
        MouseArea {
            anchors.fill: parent
            property int startFrame: -1
            property bool source
            onPressed: mouse => {
                source = mouse.y < height / 2
                if (mouse.modifiers & Qt.ShiftModifier)
                    startFrame = plot.frameAt(mouse.x)
                else {
                    root.selection = []
                    root.seek(source, plot.frameAt(mouse.x))
                }
            }
            onReleased: startFrame = -1
            onCanceled: startFrame = -1
            onPositionChanged: mouse => {
                const frame = plot.frameAt(mouse.x)
                if (startFrame < 0) {
                    root.seek(source, frame)
                    return
                }
                const selected = []
                root.points.forEach((p, i) => {
                    const pos = source ? p.source : p.output
                    if (pos >= Math.min(startFrame, frame) && pos <= Math.max(startFrame, frame))
                        selected.push(i)
                })
                root.selection = selected
            }
            onWheel: event => {
                const delta = event.angleDelta.y || event.angleDelta.x
                if (event.modifiers & Qt.AltModifier) {
                    root.step(delta < 0)
                } else if (event.modifiers & Qt.ControlModifier) {
                    const span = Math.min(zoom.to, Math.max(1, (zoom.second.value - zoom.first.value) * (delta > 0 ? 2/3 : 1.5)))
                    const left = Math.max(0, Math.min(zoom.to - span, root.sourceCursor - span / 2))
                    zoom.setValues(left, left + span)
                } else {
                    root.seek(true, Math.max(0, root.sourceCursor - Math.sign(delta)))
                }
            }
        }
        Repeater {
            model: 2
            delegate: Item {
                id: axis
                required property int index
                width: plot.width
                y: index ? plot.height - 16 : 16
                Rectangle { width: axis.width; height: 1; color: colors.mid }
                Repeater {
                    model: Math.max(2, Math.floor(axis.width / 32))
                    Rectangle {
                        required property int index
                        x: 12 + (axis.width - 24) * index / Math.max(1, Math.floor(axis.width / 32) - 1)
                        y: axis.index ? 0 : -5
                        width: 1
                        height: 6
                        color: colors.mid
                    }
                }
                Rectangle {
                    x: plot.xFor(axis.index ? root.outputCursor : root.sourceCursor)
                    y: axis.index ? 16 - plot.height / 2 : -16
                    height: plot.height / 2
                    width: 1
                    color: plot.accent
                }
            }
        }
        Repeater {
            model: root.points
            delegate: Item {
                id: pair
                required property var modelData
                required property int index
                readonly property bool active: root.selected === index || root.selection.includes(index)
                readonly property real topX: plot.xFor(modelData.source)
                readonly property real bottomX: plot.xFor(modelData.output)
                readonly property color tint: active ? plot.accent : colors.text
                anchors.fill: parent
                z: active ? 1 : 0
                Rectangle {
                    x: pair.topX
                    y: 16
                    width: Math.hypot(pair.bottomX - pair.topX, pair.height - 32)
                    height: pair.active ? 2 : 1
                    transformOrigin: Item.Left
                    rotation: Math.atan2(pair.height - 32, pair.bottomX - pair.topX) * 180 / Math.PI
                    color: pair.tint
                    opacity: pair.active ? 1 : 0.5
                }
                Repeater {
                    model: 2
                    MouseArea {
                        id: handle
                        required property int index
                        readonly property bool source: index === 0
                        x: (source ? pair.topX : pair.bottomX) - 10
                        y: source ? 6 : pair.height - 26
                        width: 20
                        height: 20
                        cursorShape: Qt.SizeHorCursor
                        property real delta: 0
                        property real start: 0
                        onPressed: mouse => {
                            start = mouse.x
                            root.choose(pair.index, mouse.modifiers & Qt.ControlModifier)
                        }
                        onPositionChanged: mouse => delta = mouse.x - start
                        onCanceled: delta = 0
                        onReleased: {
                            const frame = plot.frameAt(x + 10 + delta)
                            const moved = Math.abs(delta) > 1
                            delta = 0
                            if (moved) root.movePoint(pair.index, source, frame)
                        }
                        Rectangle {
                            x: 6 + handle.delta
                            y: 6
                            width: 8
                            height: 8
                            rotation: 45
                            color: pair.active ? pair.tint : colors.base
                            border.color: pair.tint
                            border.width: 2
                        }
                    }
                }
            }
        }
    }
    RangeSlider {
        id: zoom
        Layout.fillWidth: true
        implicitHeight: 18
        from: 0
        to: Math.max(1, root.lastFrame)
        first.value: 0
        second.value: to
        stepSize: 1
        first.onMoved: if (first.value >= second.value) first.value = second.value - 1
        second.onMoved: if (second.value <= first.value) second.value = first.value + 1
        Accessible.name: KI18n.i18n("Zoom")
        TapHandler {
            acceptedButtons: Qt.RightButton
            onTapped: zoom.setValues(0, zoom.to)
        }
        WheelHandler {
            onWheel: event => {
                const span = zoom.second.value - zoom.first.value
                const left = Math.max(0, Math.min(zoom.to - span, zoom.first.value + Math.sign(event.angleDelta.y) * span / 10))
                zoom.setValues(left, left + span)
            }
        }
    }
}
