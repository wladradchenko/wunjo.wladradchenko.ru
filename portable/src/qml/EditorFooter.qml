// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

RowLayout {
    id: bar
    required property var shell
    property var commands: []
    property int zoomLevel
    property string toolLabel
    property bool inserting
    property bool overwriting
    property bool gpuWarning
    property var waveformIn
    property var waveformOut
    property var waveformReset
    property int waveformScale: 1
    signal showZoomHint()

    EditorPopup {
        id: waveform
        popupType: Popup.Item
        focus: true
        margins: 6
        padding: 6
        contentItem: RowLayout {
            spacing: 4
            SettingsIconButton {
                objectName: "waveformOut"
                symbol: "zoom-out"
                ToolTip.delay: 700
                label: bar.waveformOut?.text ?? ""
                enabled: bar.waveformScale > 1
                onClicked: Qt.callLater(bar.waveformOut.trigger)
            }
            Button {
                objectName: "waveformReset"
                text: KI18n.i18n("%1×", bar.waveformScale)
                Accessible.name: bar.waveformReset?.text ?? ""
                enabled: bar.waveformScale > 1
                ToolTip.text: enabled ? KI18n.i18n("Click to reset Audio Waveform Zoom") : KI18n.i18n("Current Audio Waveform Zoom Level")
                ToolTip.visible: hovered
                onClicked: {
                    Qt.callLater(bar.waveformReset.trigger)
                    waveform.close()
                }
            }
            SettingsIconButton {
                objectName: "waveformIn"
                symbol: "zoom-in"
                ToolTip.delay: 700
                label: bar.waveformIn?.text ?? ""
                enabled: bar.waveformScale < 8
                onClicked: Qt.callLater(bar.waveformIn.trigger)
            }
        }
    }
    // Inset the surface only, keeping the full button as a pointer target.
    component FooterButton: SettingsIconButton {
        implicitHeight: 30
        topInset: 3
        bottomInset: 3
        leftInset: 2
        rightInset: 2
        symbolSize: 15
    }
    implicitHeight: 32
    spacing: 2
    Item {
        objectName: "messagesSlot"
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumWidth: 0
        clip: true
    }
    Label {
        visible: bar.gpuWarning
        Layout.maximumWidth: bar.width * 0.21
        elide: Text.ElideRight
        text: KI18n.i18n("Experimental GPU processing enabled - not for production")
        color: Kirigami.Theme.negativeTextColor
        ToolTip.text: text
        ToolTip.visible: gpuHover.hovered
        HoverHandler { id: gpuHover }
    }
    Label {
        visible: text.length > 0
        Layout.maximumWidth: bar.width * 0.18
        elide: Text.ElideRight
        color: bar.inserting ? Kirigami.Theme.negativeTextColor : bar.overwriting ? Kirigami.Theme.positiveTextColor : palette.windowText
        text: bar.toolLabel
        leftPadding: 8
        rightPadding: 8
        ToolTip.text: truncated ? text : KI18n.i18n("Active tool and editing mode")
        ToolTip.visible: hover.hovered
        HoverHandler { id: hover }
    }
    Repeater {
        model: bar.commands
        delegate: Row {
            id: entry
            required property var modelData
            required property int index
            readonly property var command: modelData
            height: 30
            Slider {
                id: zoom
                visible: entry.index === bar.commands.length - 1
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(150, bar.width * 0.14)
                height: 28
                from: 20
                to: 0
                stepSize: 1
                snapMode: Slider.SnapAlways
                value: bar.zoomLevel
                onMoved: bar.shell.zoom(Math.round(value))
                Accessible.name: KI18n.i18n("Zoom")
                Connections {
                    target: bar
                    enabled: zoom.visible
                    function onShowZoomHint() { zoom.ToolTip.show(zoom.ToolTip.text, 1200) }
                }
                ToolTip.visible: hovered || pressed
                ToolTip.text: KI18n.i18n("Zoom Level: %1/%2", 21 - bar.zoomLevel, 21)
            }
            FooterButton {
                id: button
                implicitWidth: 30
                focusPolicy: Qt.NoFocus
                symbol: entry.index === 3 ? "waveform" : bar.shell.iconName(entry.command)
                label: entry.command?.toolTip || entry.command?.text || ""
                checked: !!entry.command?.checked
                enabled: !!entry.command?.enabled
                onClicked: Qt.callLater(entry.command.trigger)
                Connections {
                    target: entry.command
                    function onChanged() { if (entry.index !== 3) button.symbol = bar.shell.iconName(entry.command) }
                }
            }
            FooterButton {
                objectName: "waveformOptions"
                ToolTip.visible: hovered && !waveform.visible
                visible: entry.index === 3
                implicitWidth: 18
                symbol: "go-down"
                symbolSize: 12
                label: KI18n.i18n("Audio Thumbnails")
                onClicked: {
                    const edge = mapToItem(bar, width / 2, 0)
                    waveform.x = edge.x - waveform.width / 2
                    waveform.y = edge.y - waveform.height - 6
                    waveform.open()
                }
            }
        }
    }
}
