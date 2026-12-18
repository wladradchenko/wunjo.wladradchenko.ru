// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

GridLayout {
    id: root
    required property var host
    property var colors: [[0, 0, 0], [1, 1, 1], [1, 1, 1]]
    columns: width >= 453 ? 3 : width >= 300 ? 2 : 1
    columnSpacing: 6
    rowSpacing: 8
    uniformCellWidths: true

    Repeater {
        model: [KI18n.i18n("Lift"), KI18n.i18n("Gamma"), KI18n.i18n("Gain")]
        ColumnLayout {
            id: wheel
            required property int index
            required property string modelData
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            spacing: 3
            readonly property real scaleFactor: [1, 2, 4][index]
            readonly property real neutral: index === 0 ? 0.5 : 1
            readonly property var values: root.colors[index]
            // Lift is signed in MLT. The neutral position of its wheel is 0.5.
            readonly property var channels: index === 0 ? values.map(v => (v + 1) / 2) : values
            readonly property color tint: Qt.rgba(channels[0] / scaleFactor, channels[1] / scaleFactor, channels[2] / scaleFactor, 1)
            readonly property real angle: (tint.hsvHue + 105 / 360) * 2 * Math.PI

            function send(source: var, next: var, undo: bool) {
                root.host.command("rgb", {wheel: index, source: source, next: next, undo: undo})
            }
            function applyColor(color: color, source: var, undo: bool) {
                const rgb = [color.r, color.g, color.b].map(v => index === 0 ? v * 2 - 1 : v * scaleFactor)
                send(source, rgb, undo)
            }
            function withValue(value: real): color {
                return Qt.hsva(Math.max(0, tint.hsvHue), tint.hsvSaturation, Math.min(1, Math.max(0.001, value)), 1)
            }

            Label {
                text: wheel.modelData
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignHCenter
                elide: Text.ElideRight
            }
            Item {
                id: control
                Layout.alignment: Qt.AlignHCenter
                Layout.preferredWidth: Math.min(180, wheel.width)
                Layout.preferredHeight: Math.max(1, width - 28)
                Canvas {
                    id: disc
                    x: 3
                    width: height
                    height: parent.height
                    onPaint: {
                        const ctx = getContext("2d")
                        const r = width / 2
                        if (r <= 0) return
                        ctx.reset()
                        ctx.translate(r, r)
                        const spectrum = ctx.createConicalGradient(0, 0, 105 * Math.PI / 180)
                        for (let i = 0; i <= 6; ++i)
                            spectrum.addColorStop(i / 6, Qt.hsva(i / 6, 1, 1, 1))
                        ctx.beginPath()
                        ctx.arc(0, 0, r, 0, Math.PI * 2)
                        ctx.fillStyle = spectrum
                        ctx.fill()
                        const fade = ctx.createRadialGradient(0, 0, 0, 0, 0, r)
                        fade.addColorStop(0, "#ffffff")
                        fade.addColorStop(1, "transparent")
                        ctx.fillStyle = fade
                        ctx.fill()
                    }
                }
                Rectangle {
                    width: 9
                    height: width
                    radius: width / 2
                    color: "black"
                    border.color: "white"
                    border.width: 2
                    x: disc.x + disc.width / 2 * (1 + Math.cos(wheel.angle) * wheel.tint.hsvSaturation) - radius
                    y: disc.height / 2 * (1 - Math.sin(wheel.angle) * wheel.tint.hsvSaturation) - radius
                }
                Rectangle {
                    id: track
                    x: parent.width - 16
                    width: 10
                    height: parent.height
                    radius: 4
                    border.color: "#66000000"
                    gradient: Gradient {
                        GradientStop {
                            position: 0
                            color: wheel.withValue(1)
                        }
                        GradientStop { position: 1; color: "black" }
                    }
                    Rectangle {
                        anchors.horizontalCenter: parent.horizontalCenter
                        width: 18
                        height: 5
                        y: (parent.height - height) * (1 - wheel.tint.hsvValue)
                        color: "black"
                        border.color: "white"
                        radius: 1
                    }
                }
                MouseArea {
                    id: drag
                    anchors.fill: parent
                    acceptedButtons: Qt.LeftButton | Qt.RightButton | Qt.MiddleButton
                    preventStealing: true
                    property bool brightness
                    property var original
                    property point previous
                    property point location
                    property color pending
                    function adjust(x: real, y: real, modifiers: int) {
                        const factor = modifiers & Qt.ShiftModifier ? 0.1 : 1
                        location = Qt.point(location.x + (x - previous.x) * factor, location.y + (y - previous.y) * factor)
                        previous = Qt.point(x, y)
                        if (brightness) {
                            pending = wheel.withValue(1 - location.y / track.height)
                        } else {
                            const dx = (location.x - disc.x) * 2 / disc.width - 1
                            const dy = 1 - location.y * 2 / disc.height
                            const hue = (Math.atan2(dy, dx) / (2 * Math.PI) - 105 / 360 + 1) % 1
                            pending = Qt.hsva(hue, Math.min(1, Math.hypot(dx, dy)), wheel.tint.hsvValue, 1)
                        }
                        wheel.applyColor(pending, original, false)
                    }
                    onPressed: mouse => {
                        forceActiveFocus()
                        brightness = mouse.x >= track.x - 6
                        original = wheel.values.slice()
                        previous = location = Qt.point(mouse.x, mouse.y)
                        if (mouse.button === Qt.LeftButton)
                            adjust(mouse.x, mouse.y, mouse.modifiers)
                        else
                            pending = brightness ? wheel.withValue(wheel.neutral / wheel.scaleFactor)
                                                 : Qt.hsva(0, 0, wheel.tint.hsvValue, 1)
                    }
                    onPositionChanged: mouse => {
                        if (mouse.buttons & Qt.LeftButton)
                            adjust(mouse.x, mouse.y, mouse.modifiers)
                    }
                    onReleased: wheel.applyColor(pending, original, true)
                    onCanceled: wheel.send(wheel.values, original, false)
                    onWheel: event => {
                        event.accepted = activeFocus && event.x >= track.x - 6
                        if (!event.accepted) return
                        const step = event.modifiers & Qt.ShiftModifier ? 0.002 : 0.01
                        wheel.applyColor(wheel.withValue(wheel.tint.hsvValue + Math.sign(event.angleDelta.y) * step), wheel.values, true)
                    }
                }
            }
            RowLayout {
                Layout.fillWidth: true
                Layout.maximumWidth: 210
                Layout.alignment: Qt.AlignHCenter
                spacing: 2
                Repeater {
                    model: [KI18n.i18n("Red"), KI18n.i18n("Green"), KI18n.i18n("Blue")]
                    Wunjo.EffectNumber {
                        id: channelField
                        required property int index
                        required property string modelData
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        host: root.host
                        channel: true
                        compact: true
                        decimals: 3
                        label: wheel.modelData + " " + modelData
                        minimum: wheel.index === 0 ? -1 : 0
                        maximum: wheel.scaleFactor
                        reset: wheel.neutral
                        number: wheel.channels[index]
                        onEdited: (value, undo) => {
                            const next = wheel.values.slice()
                            next[index] = wheel.index === 0 ? value * 2 - 1 : value
                            wheel.send(wheel.values, next, undo)
                        }
                        channelColor: ["#e65a59", "#44bb78", "#5497e7"][index]
                    }
                }
            }
        }
    }
}
