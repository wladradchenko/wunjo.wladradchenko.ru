// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Pane {
    id: root
    required property var controls
    required property var tracks
    required property var master
    property bool collapsed: false
    property int captureVolume: 100
    property int captureNeutral: 100
    readonly property int minimumStripWidth: Math.max(84, 74 + (master?.channels ?? 2) * 5)
    readonly property int stripCount: collapsed ? 1 : tracks.length + 1
    // Keep the master beside the last visible channel. A wider dock reveals
    // more tracks, without stretching the meters or separating the master.
    readonly property int visibleStrips: Math.min(stripCount, Math.max(2, Math.floor(width / minimumStripWidth)))
    readonly property int stripWidth: Math.max(minimumStripWidth, Math.min(132, Math.floor(width / visibleStrips)))
    readonly property int bankWidth: stripWidth * visibleStrips
    readonly property bool compact: stripWidth < 116
    readonly property bool inlineBalance: stripWidth >= 122 && height < 240
    readonly property bool tight: compact && height < 194
    signal muteRequested(int tid, bool mute)
    signal soloRequested(int tid, bool solo, bool additive)
    signal monitorRequested(int tid, bool monitor)
    signal effectsRequested(int tid)
    signal collapseRequested(bool collapse)
    signal volumeEdited(int tid, real gain)
    signal balanceEdited(int tid, int balance)
    signal captureEdited(int percent)
    implicitWidth: collapsed ? 122 : 366
    implicitHeight: 440
    padding: 0
    background: Rectangle { color: root.palette.window }

    component NumberField: SettingsField {
        id: field
        required property real number
        required property real lower
        required property real upper
        property int decimals: 0
        property real neutral: 0
        signal edited(real next)
        property string unit: ""
        implicitHeight: root.compact || root.height < 240 ? 25 : 28
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: TextInput.AlignVCenter
        topPadding: 2
        bottomPadding: 2
        font.pixelSize: 13
        rightPadding: unit ? suffix.implicitWidth + 10 : 8
        Label {
            id: suffix
            anchors.right: parent.right
            anchors.rightMargin: 7
            anchors.verticalCenter: parent.verticalCenter
            font.pixelSize: 11
            text: field.unit
            opacity: 0.7
        }
        validator: DoubleValidator {
            bottom: field.lower
            top: field.upper
            decimals: field.decimals
            notation: DoubleValidator.StandardNotation
        }
        function formatted() {
            return number.toLocaleString(root.locale, "f", decimals)
        }
        text: formatted()
        onEditingFinished: {
            if (acceptableInput)
                edited(Number.fromLocaleString(root.locale, text))
            text = Qt.binding(formatted)
        }
        onActiveFocusChanged: if (!activeFocus) text = Qt.binding(formatted)
        TapHandler { acceptedButtons: Qt.RightButton | Qt.MiddleButton; onTapped: field.edited(field.neutral) }
        Keys.onUpPressed: edited(Math.min(upper, number + 1))
        Keys.onDownPressed: edited(Math.max(lower, number - 1))
    }

    component ActionIcon: SettingsIconButton {
        implicitWidth: Math.min(28, Math.floor((root.stripWidth - 8) / 4))
        implicitHeight: root.compact ? 24 : 28
        symbolSize: root.compact ? 15 : 16
    }

    component Strip: Pane {
        id: strip
        required property var track
        readonly property bool masterTrack: track.tid === -1
        readonly property bool monitoring: !!track.monitoring
        readonly property real gain: monitoring ? root.captureVolume : track.gain
        readonly property real neutral: monitoring ? root.captureNeutral : 0
        objectName: "mixerStrip" + track.tid
        readonly property bool shortStrip: height < 270
        readonly property color statusColor: track.recording ? "#e45353" : monitoring ? palette.link
            : track.muted ? "#df802a" : track.solo ? "#389653" : "transparent"
        horizontalPadding: width < 116 ? 3 : Math.min(16, Math.floor(width * 0.055))
        verticalPadding: root.tight ? 1 : shortStrip ? 3 : 7
        function setGain(next) {
            if (monitoring)
                root.captureEdited(Math.round(next))
            else
                root.volumeEdited(track.tid, next)
        }
        background: Rectangle {
            color: Qt.alpha(strip.palette.windowText, 0.022)
            Rectangle {
                visible: !strip.masterTrack
                anchors.right: parent.right
                height: parent.height
                width: 1
                color: Qt.alpha(strip.palette.windowText, 0.09)
            }
        }
        contentItem: ColumnLayout {
            spacing: root.tight ? 1 : strip.shortStrip ? 2 : root.compact ? 4 : 6
            ColumnLayout {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                spacing: 0
                Label {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    Layout.preferredHeight: root.compact ? 21 : 26
                    font.weight: Font.DemiBold
                    font.pixelSize: root.compact ? 13 : 14
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                    elide: Text.ElideRight
                    text: strip.track.name
                    color: strip.masterTrack ? strip.palette.link : strip.palette.windowText
                    textFormat: Text.PlainText
                    ToolTip.visible: truncated && nameHover.hovered
                    ToolTip.text: text
                    HoverHandler { id: nameHover }
                }
                RowLayout {
                    Layout.alignment: Qt.AlignHCenter
                    spacing: 0
                    ActionIcon {
                        visible: strip.masterTrack
                        symbol: root.collapsed ? "arrow-left" : "arrow-right"
                        label: KI18n.i18n("Show channels")
                        onClicked: root.collapseRequested(!root.collapsed)
                    }
                    ActionIcon {
                        objectName: "mute" + strip.track.tid
                        symbol: strip.track.muted ? "audio-off" : "audio-volume-high"
                        label: strip.track.muted ? KI18n.i18n("Unmute track") : KI18n.i18n("Mute track")
                        checked: strip.track.muted
                        onClicked: root.muteRequested(strip.track.tid, !strip.track.muted)
                    }
                    ActionIcon {
                        visible: !strip.masterTrack
                        objectName: "solo" + strip.track.tid
                        symbol: "headphones"
                        label: KI18n.i18n("Solo mode") + "\n" + KI18n.i18n("Use Shift+Click to select multiple tracks to play at the same time.")
                        checked: !!strip.track.solo
                        onClicked: root.soloRequested(strip.track.tid, !strip.track.solo, root.controls.shiftPressed())
                    }
                    ActionIcon {
                        visible: !strip.masterTrack
                        symbol: "audio-input-microphone"
                        label: KI18n.i18n("Monitor audio")
                        checked: strip.monitoring
                        onClicked: root.monitorRequested(strip.track.tid, !strip.monitoring)
                    }
                    ActionIcon {
                        symbol: "autocorrection"
                        label: KI18n.i18n("Open Effect Stack")
                        onClicked: root.effectsRequested(strip.track.tid)
                    }
                }
            }
            Rectangle {
                Layout.fillWidth: true
                implicitHeight: 1
                color: strip.statusColor.a > 0 ? strip.statusColor : Qt.alpha(strip.palette.text, 0.09)
            }
            GridLayout {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                visible: strip.track.channels === 2
                enabled: !strip.monitoring && !strip.track.muted
                columns: root.inlineBalance ? 2 : 1
                rowSpacing: 0
                columnSpacing: 5
                RowLayout {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    spacing: 4
                    Label { text: KI18n.i18nc("Left", "L"); opacity: 0.72; font.pixelSize: 11 }
                    ScopeSlider {
                        id: balance
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        Layout.preferredHeight: strip.shortStrip ? 18 : 20
                        Accessible.name: KI18n.i18n("Balance")
                        from: -50
                        to: 50
                        stepSize: 1
                        wheelEnabled: true
                        value: strip.track.balance
                        onMoved: root.balanceEdited(strip.track.tid, value)
                        resettable: true
                        onResetRequested: root.balanceEdited(strip.track.tid, 0)
                        background: Rectangle {
                            x: balance.handle.width / 2
                            y: Math.round((balance.height - height) / 2)
                            width: Math.max(0, balance.width - balance.handle.width)
                            height: 3
                            radius: 1.5
                            color: Qt.alpha(balance.palette.windowText, 0.19)
                            Rectangle {
                                x: parent.width * Math.min(0.5, balance.visualPosition)
                                width: parent.width * Math.abs(balance.visualPosition - 0.5)
                                height: parent.height
                                color: balance.palette.link
                            }
                            Rectangle {
                                anchors.centerIn: parent
                                width: 1
                                height: 9
                                color: balance.palette.link
                            }
                        }
                        handle: Rectangle {
                            implicitWidth: 11
                            implicitHeight: 11
                            radius: 6
                            x: Math.round(balance.visualPosition * (balance.width - width))
                            y: Math.round((balance.height - height) / 2)
                            color: balance.pressed || balance.visualFocus || balance.hovered ? balance.palette.link : balance.palette.windowText
                        }
                    }
                    Label { text: KI18n.i18nc("Right", "R"); opacity: 0.72; font.pixelSize: 11 }
                }
                NumberField {
                    Layout.alignment: Qt.AlignHCenter
                    Layout.preferredHeight: root.tight ? 22 : implicitHeight
                    Layout.preferredWidth: root.inlineBalance ? 44 : 82
                    Layout.maximumWidth: root.inlineBalance ? 44 : 86
                    Layout.minimumWidth: 42
                    Accessible.name: KI18n.i18n("Balance")
                    number: strip.track.balance
                    lower: -50
                    upper: 50
                    onEdited: next => root.balanceEdited(strip.track.tid, next)
                }
            }
            RowLayout {
                Layout.alignment: Qt.AlignHCenter
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumHeight: 48
                enabled: !strip.track.muted
                opacity: enabled ? 1 : 0.48
                spacing: root.compact ? 4 : 8
                MixerMeter {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumWidth: 0
                    Layout.maximumWidth: 28 + strip.track.channels * 19
                    controls: root.controls
                    levels: strip.track.levels
                    channels: strip.track.channels
                }
                Item {
                    Layout.preferredWidth: root.compact ? 44 : 60
                    Layout.fillHeight: true
                    Repeater {
                        model: strip.monitoring ? (volume.height > 148 ? [10, 20, 40, 60, 80, 90] : [20, 60, 90])
                             : volume.height > 135 ? [-24, -10, -4, 0, 4, 10, 24] : [-24, 0, 24]
                        delegate: Item {
                            id: tick
                            required property int modelData
                            readonly property real pos: strip.monitoring ? modelData : root.controls.faderPosition(modelData)
                            readonly property bool unity: !strip.monitoring && modelData === 0
                            width: volume.x
                            y: Math.round((volume.height - volume.handle.height) * (1 - pos / 100) + volume.handle.height / 2)
                            Label {
                                anchors.verticalCenter: parent.verticalCenter
                                anchors.right: parent.right
                                anchors.rightMargin: root.compact ? 3 : 8
                                font.pixelSize: root.compact ? 10 : 11
                                text: tick.modelData
                                opacity: tick.unity ? 1 : 0.68
                            }
                            Rectangle {
                                visible: !root.compact
                                anchors.right: parent.right
                                width: tick.unity ? 6 : 3
                                height: 1
                                color: Qt.alpha(strip.palette.windowText, tick.unity ? 0.75 : 0.32)
                            }
                        }
                    }
                    ScopeSlider {
                        id: volume
                        objectName: "volume" + strip.track.tid
                        anchors.right: parent.right
                        height: parent.height
                        width: root.compact ? 22 : 30
                        orientation: Qt.Vertical
                        Accessible.name: KI18n.i18n("Volume")
                        to: 100
                        stepSize: strip.monitoring ? 1 : 0.5
                        wheelEnabled: true
                        value: strip.monitoring ? strip.gain : root.controls.faderPosition(strip.gain)
                        onMoved: strip.setGain(strip.monitoring ? value : root.controls.faderGain(value))
                        resettable: true
                        onResetRequested: strip.setGain(strip.neutral)
                        background: Rectangle {
                            anchors.centerIn: parent
                            width: 4
                            height: Math.max(0, volume.height - volume.handle.height)
                            color: Qt.alpha(volume.palette.windowText, 0.16)
                            radius: 2
                            Rectangle {
                                anchors.bottom: parent.bottom
                                width: parent.width
                                height: parent.height * (1 - volume.visualPosition)
                                radius: 2
                                color: volume.palette.link
                            }
                        }
                        handle: Rectangle {
                            implicitWidth: root.compact ? 20 : 26
                            implicitHeight: root.compact ? 14 : 18
                            x: (volume.width - width) / 2
                            y: Math.round(volume.visualPosition * (volume.height - height))
                            radius: 4
                            color: volume.pressed || volume.hovered || volume.visualFocus ? volume.palette.link : volume.palette.windowText
                            Rectangle {
                                anchors.centerIn: parent
                                width: parent.width - 6
                                height: 2
                                radius: 1
                                color: volume.palette.window
                            }
                        }
                    }
                }
            }
            NumberField {
                objectName: "gain" + strip.track.tid
                Layout.maximumWidth: 100
                Layout.alignment: Qt.AlignHCenter
                enabled: !strip.track.muted
                Accessible.name: KI18n.i18n("Volume")
                number: strip.gain
                neutral: strip.neutral
                decimals: strip.monitoring ? 0 : 2
                lower: strip.monitoring ? 0 : -50
                upper: strip.monitoring ? 100 : 24
                unit: strip.monitoring ? "%" : KI18n.i18n("dB")
                onEdited: next => strip.setGain(next)
            }
        }
    }

    // Very small splitters still need room for a channel, master and both faders.
    contentItem: Flickable {
        id: viewport
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        contentWidth: Math.max(width, root.bankWidth)
        readonly property int scrollSpace: root.stripCount > root.visibleStrips ? 12 : 0
        readonly property int stripHeight: root.tight ? 165 : root.inlineBalance ? 168 : root.compact ? 177 : 190
        contentHeight: Math.max(height, stripHeight + scrollSpace)
        ScrollBar.vertical: ScrollBar {}
        ScrollBar.horizontal: ScrollBar {}
        Item {
            width: root.bankWidth
            x: Math.round((viewport.contentWidth - width) / 2)
            height: viewport.contentHeight
            Flickable {
                id: channelView
                visible: !root.collapsed
                anchors.fill: parent
                anchors.rightMargin: masterStrip.width
                anchors.bottomMargin: viewport.scrollSpace
                contentWidth: channels.width
                contentHeight: height
                boundsBehavior: Flickable.StopAtBounds
                flickableDirection: Flickable.HorizontalFlick
                clip: true
                Row {
                    id: channels
                    height: parent.height
                    Repeater {
                        model: root.tracks
                        delegate: Strip {
                            required property var modelData
                            track: modelData
                            width: root.stripWidth
                            height: channels.height
                        }
                    }
                }
                ScrollBar.horizontal: ScrollBar {
                    parent: channelView.parent
                    visible: viewport.scrollSpace > 0
                    anchors.bottom: parent.bottom
                    width: channelView.width
                    height: 12
                }
            }
            Strip {
                id: masterStrip
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                anchors.bottomMargin: channelView.visible ? channelView.anchors.bottomMargin : 0
                track: root.master
                width: root.stripWidth
            }
        }
    }
}
