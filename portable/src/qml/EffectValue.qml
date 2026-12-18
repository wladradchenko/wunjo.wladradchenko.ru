// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo
import QtQuick.Dialogs as Dialogs

ColumnLayout {
    id: root
    required property var host
    required property string label
    required property string comment
    property bool showComment
    property var ranges: []
    property var numbers: [0, 0]
    property int decimals
    property string suffix
    property bool odd
    property bool compact
    property bool alpha
    property color swatch
    property color preview: swatch
    property bool sampling
    property bool canSample
    property rect area
    spacing: 3

    Loader {
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        sourceComponent: root.ranges.length ? numbersEditor : colorEditor
    }
    Label {
        Layout.fillWidth: true
        visible: root.showComment && text.length > 0
        text: root.comment
        wrapMode: Text.Wrap
    }
    Component {
        id: numbersEditor
        RowLayout {
            spacing: 4
            Repeater {
                model: root.ranges
                Wunjo.EffectNumber {
                    required property int index
                    required property var modelData
                    Layout.fillWidth: !root.compact
                    Layout.minimumWidth: 0
                    Layout.maximumWidth: root.compact ? Math.max(0, (root.width - (root.suffix === "°" ? 31 : 0)) / root.ranges.length - 3) : Infinity
                    host: root.host
                    number: root.numbers[index]
                    minimum: modelData.minimum
                    maximum: modelData.maximum
                    reset: modelData.reset
                    decimals: root.decimals
                    odd: root.odd
                    suffix: root.suffix
                    compact: root.compact
                    label: root.ranges.length === 1 ? root.label : root.label + (index ? " Y" : " X")
                    onEdited: (value, undo) => root.host.command("edit", {axis: index, number: value, undo: undo})
                }
            }
            Wunjo.SettingsIconButton {
                visible: root.suffix === "°" && root.ranges.length === 1
                implicitWidth: 27
                implicitHeight: 27
                symbol: "object-rotate-right"
                label: KI18n.i18n("Rotate by 90 ° steps")
                onClicked: {
                    const angle = (Math.trunc(root.numbers[0] / 90) + 1) * 90
                    const bounds = root.ranges[0]
                    root.host.command("edit", {axis: 0, number: angle > bounds.maximum ? bounds.minimum : angle, undo: true})
                }
            }
            Item { visible: root.compact; Layout.fillWidth: true }
        }
    }
    Component {
        id: colorEditor
        RowLayout {
            spacing: 4
            Button {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                implicitHeight: 27
                padding: 4
                Accessible.name: root.label
                contentItem: Item {
                    Canvas {
                        anchors.fill: parent
                        visible: root.swatch.a < 1
                        onPaint: {
                            const ctx = getContext("2d")
                            ctx.fillStyle = "#777777"
                            ctx.fillRect(0, 0, width, height)
                            ctx.fillStyle = "#aaaaaa"
                            for (let y = 0; y < height; y += 6)
                                for (let x = y % 12; x < width; x += 12)
                                    ctx.fillRect(x, y, 6, 6)
                        }
                    }
                    Rectangle {
                        anchors.fill: parent
                        color: root.sampling ? root.preview : root.swatch
                    }
                }
                Window {
                    flags: Qt.FramelessWindowHint | Qt.Tool | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus
                    visible: root.sampling && (root.area.width > 1 || root.area.height > 1)
                    x: root.area.x
                    y: root.area.y
                    width: Math.max(1, root.area.width)
                    height: Math.max(1, root.area.height)
                    color: "transparent"
                    Rectangle {
                        anchors.fill: parent
                        color: "transparent"
                        border.color: "white"
                        Rectangle {
                            anchors.fill: parent
                            anchors.margins: 1
                            color: "transparent"
                            border.color: "black"
                        }
                    }
                }
                onClicked: {
                    dialog.selectedColor = root.swatch
                    dialog.open()
                }
            }
            Wunjo.SettingsIconButton {
                implicitWidth: 27
                implicitHeight: 27
                symbol: "color-picker"
                label: root.canSample ? KI18n.i18n("Click to pick a color or drag to average an area. Press Esc to cancel.")
                                      : KI18n.i18n("Picking a color from the screen is not available on this display server.")
                opacity: root.canSample ? 1 : 0.45
                onClicked: if (root.canSample) root.host.command("sample", true)
            }
            Dialogs.ColorDialog {
                id: dialog
                onVisibleChanged: if (visible) Qt.callLater(center)
                function center() {
                    if (visible) root.host.command("centerDialog", true)
                }
                title: root.label
                options: Dialogs.ColorDialog.DontUseNativeDialog | (root.alpha ? Dialogs.ColorDialog.ShowAlphaChannel : 0)
                onAccepted: root.host.command("color", selectedColor)
            }
        }
    }
}
