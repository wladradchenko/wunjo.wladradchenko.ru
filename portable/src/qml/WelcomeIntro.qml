// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtMultimedia
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Item {
    id: intro
    objectName: "welcomeIntro"
    required property bool inView
    property bool paused: Kirigami.Units.longDuration === 0
    property bool finished: false
    property bool failed: false
    readonly property bool playing: inView && !paused && !finished && !failed

    // Keep the frame at 1.84 s after playback without keeping a decoder open.
    Image {
        anchors.fill: parent
        source: "qrc:/pics/welcome-intro.webp"
        fillMode: Image.PreserveAspectCrop
    }
    Loader {
        anchors.fill: parent
        asynchronous: true
        active: !intro.finished && !intro.failed
        sourceComponent: VideoOutput {
            id: video
            fillMode: VideoOutput.PreserveAspectCrop
            MediaPlayer {
                id: player
                videoOutput: video
                onErrorOccurred: intro.failed = true
                onMediaStatusChanged: if (mediaStatus === MediaPlayer.EndOfMedia) intro.finished = true
            }
            function sync() {
                if (intro.playing) {
                    if (player.mediaStatus === MediaPlayer.NoMedia)
                        player.source = "qrc:/pics/welcome-intro.webm"
                    player.play()
                } else if (player.playing) {
                    player.pause()
                }
            }
            Component.onCompleted: sync()
            Connections {
                target: intro
                function onPlayingChanged() { video.sync() }
            }
        }
    }
    Rectangle {
        anchors.fill: parent
        color: "#29000000"
    }
    SettingsIconButton {
        id: toggle
        objectName: "welcomeIntroToggle"
        anchors.top: parent.top
        anchors.right: parent.right
        anchors.margins: 14
        visible: !intro.failed
        palette.windowText: "white"
        symbol: intro.finished ? "view-refresh" : intro.paused ? "media-playback-start" : "media-playback-pause"
        label: intro.finished ? KI18n.i18n("Replay") : intro.paused ? KI18n.i18n("Play") : KI18n.i18n("Pause")
        background: Rectangle {
            radius: width / 2
            color: toggle.hovered ? "#cc101118" : "#77101118"
            border.color: toggle.visualFocus ? "white" : "#44ffffff"
        }
        onClicked: {
            intro.paused = !intro.finished && !intro.paused
            intro.finished = false
        }
    }
}
