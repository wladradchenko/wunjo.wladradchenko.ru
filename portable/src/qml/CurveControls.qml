// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami
import online.wunjo.make as Wunjo

ColumnLayout {
    id: root
    required property var host
    required property Item graph
    required property bool bezier
    required property bool showAll
    required property bool backgroundOn
    property var channels: []
    property int channel
    property bool selected
    property bool endpoint
    property bool linked
    property point point
    property point leftHandle
    property point rightHandle
    spacing: 2

    RowLayout {
        visible: root.channels.length > 0
        spacing: 1
        Repeater {
            model: root.channels
            ToolButton {
                id: tab
                required property int index
                required property string modelData
                implicitHeight: 26
                implicitWidth: Math.max(36, caption.implicitWidth + 16)
                contentItem: Label {
                    id: caption
                    text: tab.text
                    verticalAlignment: Text.AlignVCenter
                    horizontalAlignment: Text.AlignHCenter
                }
                text: modelData
                background: Item {
                    Rectangle {
                        visible: tab.index === root.channel
                        width: parent.width
                        height: 2
                        anchors.bottom: parent.bottom
                        color: root.palette.link
                    }
                }
                onClicked: {
                    root.channel = index
                    root.host.command("channel", index)
                }
            }
        }
    }
    component ActionButton: Wunjo.SettingsIconButton {
        implicitHeight: 26
        implicitWidth: 26
        padding: 3
    }
    Flow {
        Layout.fillWidth: true
        Layout.preferredHeight: childrenRect.height
        spacing: 2
        ActionButton {
            symbol: "edit-delete"
            label: KI18n.i18n("Delete current point.")
            enabled: root.selected && !root.endpoint
            onClicked: root.host.command("delete", true)
        }
        ActionButton {
            symbol: "link"
            label: KI18n.i18n("Link the handles' position for current point.")
            visible: root.bezier
            enabled: root.selected && !root.endpoint
            checked: root.linked
            onClicked: {
                root.linked = !root.linked
                root.host.command("linked", root.linked)
            }
        }
        ActionButton {
            symbol: "view-refresh"
            label: KI18n.i18n("Reset curve")
            onClicked: root.host.command("reset", true)
        }
        ActionButton {
            symbol: "insert-image"
            label: KI18n.i18n("Show background indicating changes caused by modifying the curve.")
            checked: root.backgroundOn
            onClicked: {
                root.backgroundOn = !root.backgroundOn
                root.host.command("background", root.backgroundOn)
            }
        }
        ActionButton {
            symbol: "view-grid"
            label: KI18n.i18n("Increases the number of lines in the grid.")
            onClicked: root.host.command("grid", true)
        }
        ActionButton {
            symbol: "zoom-in"
            label: KI18n.i18n("Zoom in")
            onClicked: root.host.command("in", true)
        }
        ActionButton {
            symbol: "zoom-out"
            label: KI18n.i18n("Zoom out")
            onClicked: root.host.command("out", true)
        }
        ActionButton {
            symbol: "visibility"
            visible: root.bezier
            checked: root.showAll
            label: KI18n.i18n("Show handles for all points or only for the selected one.")
            onClicked: {
                root.showAll = !root.showAll
                root.host.command("all", root.showAll)
            }
        }
    }

    component Coordinate: SpinBox {
        id: coordinate
        required property real number
        required property bool handle
        signal edited(real newValue)
        Layout.fillWidth: true
        Layout.maximumWidth: 114
        Layout.minimumWidth: 72
        implicitHeight: 27
        editable: true
        leftPadding: 6
        rightPadding: 23
        up.indicator: Kirigami.Icon {
            x: coordinate.width - 18
            y: 2
            width: 11
            height: 11
            color: coordinate.palette.text
            source: "go-up"
            isMask: true
        }
        down.indicator: Kirigami.Icon {
            x: coordinate.width - 18
            y: coordinate.height - 13
            width: 11
            height: 11
            color: coordinate.palette.text
            source: "go-down"
            isMask: true
        }
        background: Rectangle {
            radius: 5
            color: coordinate.palette.base
            border.color: coordinate.activeFocus ? coordinate.palette.highlight : Qt.alpha(coordinate.palette.text, 0.18)
        }
        from: handle ? -2000 : 0
        to: handle ? 2000 : 1000
        stepSize: 1
        value: Math.round(number * 1000)
        contentItem: TextInput {
            text: coordinate.displayText
            font: coordinate.font
            color: coordinate.palette.text
            selectionColor: coordinate.palette.highlight
            selectedTextColor: coordinate.palette.highlightedText
            verticalAlignment: Text.AlignVCenter
            validator: coordinate.validator
            selectByMouse: true
            inputMethodHints: Qt.ImhFormattedNumbersOnly
        }
        validator: DoubleValidator {
            bottom: coordinate.from / 1000
            top: coordinate.to / 1000
            decimals: 3
            notation: DoubleValidator.StandardNotation
        }
        textFromValue: (n, locale) => Number(n / 1000).toLocaleString(locale, "f", 3)
        valueFromText: (text, locale) => Math.round(Number.fromLocaleString(locale, text) * 1000)
        onValueModified: edited(value / 1000)
    }

    component Pair: RowLayout {
        id: pair
        required property string role
        required property string caption
        required property point values
        readonly property bool handle: role !== "point"
        Label { text: pair.caption; Layout.preferredWidth: root.bezier ? 75 : implicitWidth }
        Coordinate {
            handle: pair.handle
            enabled: pair.handle || !root.endpoint
            number: pair.values.x
            onEdited: n => root.host.command(pair.role, Qt.point(n, pair.values.y))
        }
        Label { text: root.channels.length && !pair.handle ? KI18n.i18n("Out:") : "Y" }
        Coordinate {
            handle: pair.handle
            number: pair.values.y
            onEdited: n => root.host.command(pair.role, Qt.point(pair.values.x, n))
        }
        Item { Layout.fillWidth: true }
    }
    Pair {
        enabled: root.selected
        role: "point"
        values: root.point
        caption: root.channels.length ? KI18n.i18n("In:") : "X"
    }
    Pair {
        visible: root.bezier && root.selected
        enabled: (!root.endpoint || root.point.x > 0.01)
        role: "left"
        values: root.leftHandle
        caption: KI18n.i18n("Handle 1:")
    }
    Pair {
        visible: root.bezier && root.selected
        enabled: (!root.endpoint || root.point.x < 0.9999)
        role: "right"
        values: root.rightHandle
        caption: KI18n.i18n("Handle 2:")
    }
    Wunjo.GraphViewport {
        Layout.fillWidth: true
        Layout.preferredHeight: 148
        graph: root.graph
    }
}
