// SPDX-License-Identifier: GPL-3.0-only
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ColumnLayout {
    id: player
    required property var motion
    required property var scene
    required property var monitor
    readonly property string sceneId: scene?.scene_id ?? ""
    readonly property int lastFrame: Math.max(0, (scene?.frame_count ?? 1) - 1)
    property int frame: 0
    property bool playing: false
    property bool seeking: false
    property bool buffering: false
    property string error: ""
    spacing: 0

    function stop() {
        pendingSeek.stop()
        if (playing || seeking) motion?.stopPlayback()
        playing = false
        seeking = false
        buffering = false
    }
    function reset() {
        stop()
        frame = 0
        movie.source = ""
        error = ""
    }
    function start(at, stillOnly) {
        if (!visible || !motion || !sceneId) return
        stop()
        frame = Math.max(0, Math.min(lastFrame, Math.round(at)))
        error = motion.startPlayback(sceneId, frame, stillOnly)
        if (error) return
        seeking = stillOnly
        playing = !stillOnly
        buffering = true
    }
    // Coalesce held step buttons and keyboard repeats before starting a worker.
    function seek(at) {
        stop()
        frame = Math.max(0, Math.min(lastFrame, Math.round(at)))
        pendingSeek.restart()
    }
    Timer {
        id: pendingSeek
        interval: 100
        onTriggered: player.start(player.frame, true)
    }
    onSceneIdChanged: reset()
    onLastFrameChanged: if (frame > lastFrame) reset()
    onVisibleChanged: if (!visible) reset()
    onMotionChanged: reset()
    Connections {
        target: player.motion ?? null
        function onFilesChanged(id) { if (id === player.sceneId) player.reset() }
        function onPlaybackInterrupted() { player.stop() }
        function onPlaybackFrame(index, url) {
            if (!player.playing && !player.seeking) return
            movie.source = url
            player.frame = index
            player.buffering = false
            if (player.seeking) player.stop()
        }
        function onPlaybackEnded(error) {
            if (!player.playing && !player.seeking) return
            player.stop()
            player.error = error
        }
    }
    Rectangle {
        color: "#19191d"
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumHeight: 0
        Rectangle {
            anchors.centerIn: parent
            width: movie.visible ? movie.paintedWidth : poster.paintedWidth
            height: movie.visible ? movie.paintedHeight : poster.paintedHeight
            color: "#55585e"
        }
        Image {
            id: poster
            objectName: "motionBinPreview"
            anchors.fill: parent
            visible: !movie.visible
            source: player.scene?.thumbnail || ""
            fillMode: Image.PreserveAspectFit
        }
        Image {
            id: movie
            objectName: "motionBinFrame"
            anchors.fill: parent
            visible: status === Image.Ready
            fillMode: Image.PreserveAspectFit
            cache: false
        }
        BusyIndicator {
            anchors.centerIn: parent
            running: player.buffering
            width: 32
            height: 32
        }
        TapHandler { onDoubleTapped: player.motion.show(player.sceneId) }
    }
    Label {
        Layout.fillWidth: true
        visible: !!player.error
        text: player.error
        textFormat: Text.PlainText
        elide: Text.ElideRight
        HoverHandler { id: errorHover }
        ToolTip.visible: errorHover.hovered
        ToolTip.text: text
    }
    MotionRuler {
        id: scrub
        objectName: "motionBinSeek"
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        Layout.preferredHeight: 24
        fps: player.scene?.fps || 25
        seconds: (player.lastFrame + 1) / fps
        showProgress: true
        to: player.lastFrame
        value: player.frame
        enabled: to > 0
        property bool resume: false
        ToolTip.visible: pressed
        ToolTip.text: controls.timecode?.formatFrame(Math.round(value), 0) ?? ""
        onPressedChanged: {
            if (pressed) {
                resume = player.playing
                player.stop()
            } else if (player.visible) player.start(value, !resume)
        }
        onMoved: if (!pressed) player.seek(value)
    }

    // Share the clip monitor's timecode format and layout, but keep playback
    // independent of its producer and the project playhead.
    EditorToolBar {
        id: controls
        objectName: "motionBinControls"
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        monitor: true
        workspace: player.monitor
        backend: null
        timecode: player.monitor?.clipToolbar?.timecode
        frame: scrub.pressed ? Math.round(scrub.value) : player.frame
        maximum: player.lastFrame
        duration: player.lastFrame + 1
        onSeek: value => player.seek(value)
        entries: [{kind: "time", action: null}, {kind: "custom", component: transport, action: null}, {kind: "duration", action: null}]
    }
    Component {
        id: transport
        Row {
            SettingsIconButton {
                objectName: "motionBinPrevious"
                symbol: "media-skip-backward"
                label: KI18n.i18n("Previous frame")
                enabled: player.frame > 0
                autoRepeat: true
                onClicked: player.seek(player.frame - 1)
            }
            SettingsIconButton {
                objectName: "motionBinPlay"
                symbol: player.playing ? "media-playback-pause" : "media-playback-start"
                label: player.playing ? KI18n.i18n("Pause") : KI18n.i18n("Play")
                onClicked: player.playing ? player.stop() : player.start(player.frame >= player.lastFrame ? 0 : player.frame, false)
            }
            SettingsIconButton {
                objectName: "motionBinNext"
                symbol: "media-skip-forward"
                label: KI18n.i18n("Next frame")
                enabled: player.frame < player.lastFrame
                autoRepeat: true
                onClicked: player.seek(player.frame + 1)
            }
        }
    }
}
