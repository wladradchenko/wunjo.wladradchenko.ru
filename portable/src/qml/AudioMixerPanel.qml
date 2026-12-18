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
    readonly property int minimumStripWidth: Math.max(100, 86 + (master?.channels ?? 2) * 5)
    readonly property int visibleStrips: Math.max(1, Math.min(tracks.length + 1, Math.floor(width / minimumStripWidth)))
    readonly property real stripWidth: Math.max(minimumStripWidth, Math.min(142, width / visibleStrips))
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
        implicitHeight: 28
        horizontalAlignment: Text.AlignHCenter
        rightPadding: 8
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
        implicitWidth: Math.min(27, Math.floor((root.stripWidth - 8) / 4))
        implicitHeight: 28
    }

    component Strip: Pane {
        id: strip
        required property var track
        readonly property bool masterTrack: track.tid === -1
        readonly property bool monitoring: !!track.monitoring
        readonly property real gain: monitoring ? root.captureVolume : track.gain
        readonly property real neutral: monitoring ? root.captureNeutral : 0
        padding: root.stripWidth < 116 ? 4 : 7
        function setGain(next) {
            if (monitoring)
                root.captureEdited(Math.round(next))
            else
                root.volumeEdited(track.tid, next)
        }
        background: Rectangle {
            color: strip.masterTrack ? strip.palette.base : strip.palette.window
            Rectangle { width: 1; height: parent.height; color: strip.palette.mid }
        }
        contentItem: ColumnLayout {
            spacing: 3
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                Layout.preferredHeight: 24
                font.weight: Font.DemiBold
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                text: strip.track.name
                textFormat: Text.PlainText
                ToolTip.visible: truncated && nameHover.hovered
                ToolTip.text: text
                HoverHandler { id: nameHover }
                Rectangle {
                    width: parent.width
                    height: 2
                    anchors.bottom: parent.bottom
                    color: strip.track.recording ? "#d44141" : strip.monitoring ? "#438ccb" :
                           strip.track.muted ? "#df802a" : strip.track.solo ? "#389653" : strip.palette.mid
                }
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
            ScopeSlider {
                id: balance
                visible: strip.track.channels === 2
                enabled: !strip.monitoring && !strip.track.muted
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                Layout.preferredHeight: 20
                Accessible.name: KI18n.i18n("Balance")
                from: -50
                to: 50
                stepSize: 1
                wheelEnabled: true
                value: strip.track.balance
                onMoved: root.balanceEdited(strip.track.tid, value)
                resettable: true
                onResetRequested: root.balanceEdited(strip.track.tid, 0)
            }
            RowLayout {
                visible: balance.visible
                enabled: balance.enabled
                spacing: 7
                Label { text: KI18n.i18nc("Left", "L") }
                NumberField {
                    Accessible.name: KI18n.i18n("Balance")
                    number: strip.track.balance
                    lower: -50
                    upper: 50
                    onEdited: next => root.balanceEdited(strip.track.tid, next)
                }
                Label { text: KI18n.i18nc("Right", "R") }
            }
            RowLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumHeight: 154
                enabled: !strip.track.muted
                opacity: enabled ? 1 : 0.5
                spacing: 5
                MixerMeter {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    controls: root.controls
                    levels: strip.track.levels
                    channels: strip.track.channels
                }
                Item {
                    Layout.preferredWidth: root.stripWidth < 116 ? 41 : 51
                    Layout.fillHeight: true
                    Repeater {
                        model: strip.monitoring ? [10, 20, 40, 60, 80, 90] : [-24, -10, -4, 0, 4, 10, 24]
                        delegate: Label {
                            required property int modelData
                            readonly property real pos: strip.monitoring ? modelData : root.controls.faderPosition(modelData)
                            x: volume.x - width - 2
                            y: Math.round(volume.topPadding + (volume.availableHeight - volume.handle.height) * (1 - pos / 100)
                                          + (volume.handle.height - height) / 2)
                            font.pixelSize: 10
                            text: modelData
                            opacity: 0.8
                        }
                    }
                    ScopeSlider {
                        id: volume
                        objectName: "volume" + strip.track.tid
                        anchors.right: parent.right
                        height: parent.height
                        width: 21
                        orientation: Qt.Vertical
                        Accessible.name: KI18n.i18n("Volume")
                        to: 100
                        stepSize: strip.monitoring ? 1 : 0.5
                        wheelEnabled: true
                        value: strip.monitoring ? strip.gain : root.controls.faderPosition(strip.gain)
                        onMoved: strip.setGain(strip.monitoring ? value : root.controls.faderGain(value))
                        resettable: true
                        onResetRequested: strip.setGain(strip.neutral)
                    }
                }
            }
            RowLayout {
                Layout.fillWidth: true
                enabled: !strip.track.muted
                NumberField {
                    objectName: "gain" + strip.track.tid
                    Accessible.name: KI18n.i18n("Volume")
                    number: strip.gain
                    neutral: strip.neutral
                    decimals: strip.monitoring ? 0 : 2
                    lower: strip.monitoring ? 0 : -50
                    upper: strip.monitoring ? 100 : 24
                    onEdited: next => strip.setGain(next)
                }
                Label { text: strip.monitoring ? "%" : KI18n.i18n("dB") }
            }
        }
    }

    contentItem: Item {
        Flickable {
            id: channelView
            visible: !root.collapsed
            anchors.fill: parent
            anchors.rightMargin: masterStrip.width
            anchors.bottomMargin: contentWidth > width ? 14 : 0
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
                parent: root.contentItem
                visible: channelView.visible && channelView.contentWidth > channelView.width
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
