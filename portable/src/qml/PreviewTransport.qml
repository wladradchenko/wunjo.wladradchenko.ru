// SPDX-License-Identifier: GPL-3.0-only
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

FloatingMonitorBar {
    id: controls
    required property string buttonPrefix
    required property int currentFrame
    required property int frameCount
    required property real fps
    required property bool playing
    property bool scrubbing: false
    readonly property bool compact: parent.width < 290
    signal seek(int index)
    signal togglePlay()

    objectName: buttonPrefix + "Transport"
    pinned: scrubbing || previous.down || play.down || next.down || previous.visualFocus || play.visualFocus || next.visualFocus
    Component.onCompleted: reveal(3000)
    onSuppressedChanged: if (!suppressed) reveal(3000)

    function clock(n: int): string {
        const rate = Math.max(1, Math.round(fps))
        const seconds = Math.floor(n / rate)
        const fields = [Math.floor(seconds / 60) % 60, seconds % 60, n % rate]
        if (!compact || frameCount >= 3600 * rate) fields.unshift(Math.floor(seconds / 3600))
        return fields.map(x => String(x).padStart(2, "0")).join(":")
    }

    component Tool: SettingsIconButton {
        implicitWidth: controls.compact ? 23 : 31
        implicitHeight: 30
    }
    component Time: Label {
        font.pixelSize: controls.compact ? 12 : 13
        font.features: {"tnum": 1}
        horizontalAlignment: Text.AlignHCenter
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        elide: Text.ElideLeft
    }

    MonitorToolBarSurface {
        anchors.fill: parent
        implicitWidth: buttons.implicitWidth + (controls.compact ? 12 : 24)
        RowLayout {
            id: buttons
            anchors.centerIn: parent
            width: Math.max(0, parent.width - (controls.compact ? 8 : 16))
            spacing: 2
            Time {
                objectName: controls.buttonPrefix + "Time"
                text: controls.clock(controls.currentFrame)
                Layout.rightMargin: 4
            }
            Tool {
                id: previous
                objectName: controls.buttonPrefix + "Previous"
                symbol: "media-skip-backward"
                label: KI18n.i18n("Previous frame")
                enabled: controls.currentFrame > 0
                onClicked: controls.seek(controls.currentFrame - 1)
            }
            Tool {
                id: play
                objectName: controls.buttonPrefix + "Play"
                symbol: controls.playing ? "media-playback-pause" : "media-playback-start"
                label: controls.playing ? KI18n.i18n("Pause") : KI18n.i18n("Play")
                enabled: controls.frameCount > 1
                onClicked: controls.togglePlay()
            }
            Tool {
                id: next
                objectName: controls.buttonPrefix + "Next"
                symbol: "media-skip-forward"
                label: KI18n.i18n("Next frame")
                enabled: controls.currentFrame < controls.frameCount - 1
                onClicked: controls.seek(controls.currentFrame + 1)
            }
            Time {
                objectName: controls.buttonPrefix + "DurationTime"
                text: controls.clock(controls.frameCount)
                Layout.leftMargin: 4
                opacity: 0.65
            }
        }
    }
}
