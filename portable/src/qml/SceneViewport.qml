// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick3D
import QtQuick3D.AssetUtils
import QtQuick.Timeline

View3D {
    id: root
    objectName: "sceneViewport"
    required property var workspace
    required property var scene
    property var timelines: []
    property var cameras: []
    property var models: []
    signal selected(string name, point position)
    function selectAt(x: real, y: real) {
        if (!models.length) return
        const hit = root.pick(x, y)
        const index = models.indexOf(hit.objectHit)
        if (index < 0) return
        const id = scene.owners[index]
        const object = scene.objects[id]
        if (object) {
            playing = false
            selected(object.name, Qt.point(x,y))
            workspace.mention(id)
        }
    }
    property bool useCamera: cameras.length > 0
    property bool playing: false
    property int frame: 0
    property int track: 0
    readonly property bool ready: asset.status === RuntimeLoader.Success
    readonly property string error: asset.status === RuntimeLoader.Error ? asset.errorString : ""
    readonly property real fps: Math.max(1, scene.fps || 25)
    readonly property Timeline timeline: timelines[track] ?? null
    readonly property int count: scene.builtin && scene.frames > 0 ? scene.frames : scene.verticalFov?.length > 1 ? scene.verticalFov.length : timeline ? Math.max(1, scene.frames || Math.round((timeline.endFrame - timeline.startFrame) * fps / 1000) + 1) : 1
    property real radius: 1
    property bool fitted: false
    readonly property real aspect: useCamera && scene.aspect > 0 ? scene.aspect : 0
    camera: useCamera && cameras.length ? cameras[0] : orbitCamera
    environment: SceneEnvironment {
        backgroundMode: SceneEnvironment.Color
        clearColor: "#293443"
        antialiasingMode: SceneEnvironment.MSAA
        antialiasingQuality: SceneEnvironment.Medium
    }
    function seek(index: int) {
        frame = Math.max(0, Math.min(count - 1, index))
        // glTF stores a fixed perspective lens. Providers can supply sampled
        // vertical angles for a camera zoom synchronized with the motion.
        const fov = scene.verticalFov?.[frame]
        if (fov > 0 && fov < 180 && cameras[0] instanceof PerspectiveCamera) {
            cameras[0].fieldOfViewOrientation = PerspectiveCamera.Vertical
            cameras[0].fieldOfView = fov
        }
        if (timeline)
            timeline.currentFrame = Math.min(timeline.endFrame, timeline.startFrame + frame * 1000 / fps)
    }
    function step(delta: int) {
        playing = false
        seek(frame + delta)
    }
    function togglePlay() {
        if (count > 1) {
            if (!playing && frame === count - 1)
                seek(0)
            playing = !playing
        }
    }
    function fit() {
        const min = asset.bounds.minimum
        const max = asset.bounds.maximum
        const span = max.minus(min).length()
        if (!isFinite(span) || span <= 0)
            return
        radius = span / 2
        pivot.position = min.plus(max).times(0.5)
        pivot.eulerRotation = Qt.vector3d(-13, 26, 0)
        orbitCamera.z = radius * 2.65 * Math.max(1, height / Math.max(width, 1))
        fitted = true
    }
    onPlayingChanged: clock.position = frame
    onTrackChanged: {
        playing = false
        for (let i = 0; i < timelines.length; ++i)
            timelines[i].enabled = i === track
        seek(0)
    }
    FrameAnimation {
        id: clock
        property real position: 0
        running: root.playing && root.visible
        onTriggered: {
            position = (position + frameTime * root.fps) % root.count
            const next = Math.floor(position)
            if (root.frame !== next)
                root.seek(next)
        }
    }
    Node {
        id: pivot
        PerspectiveCamera {
            id: orbitCamera
            z: 5
            fieldOfView: 48
            clipNear: Math.max(0.00001, root.radius * 0.0005)
            clipFar: root.radius * 250
        }
    }
    DirectionalLight {
        eulerRotation: Qt.vector3d(-42, -32, 0)
        brightness: 1.1
        ambientColor: "#666666"
    }
    DirectionalLight {
        eulerRotation: Qt.vector3d(20, 145, 0)
        brightness: 0.55
    }
    RuntimeLoader {
        id: asset
        source: root.scene.preview
        onStatusChanged: {
            if (status !== RuntimeLoader.Success)
                return
            const objects = root.workspace.playbackObjects(asset)
            if (objects.models?.length && objects.models.length === root.scene.owners?.length) {
                root.models = objects.models
                for (const model of root.models) model.pickable = true
            }
            root.cameras = objects.cameras
            root.timelines = objects.timelines
            for (let i = 0; i < root.timelines.length; ++i)
                root.timelines[i].enabled = i === 0
            root.seek(0)
            Qt.callLater(root.fit)
        }
        onBoundsChanged: if (!root.fitted) root.fit()
    }
    MouseArea {
        anchors.fill: parent
        acceptedButtons: Qt.LeftButton | Qt.MiddleButton | Qt.RightButton
        property point previous
        property point origin
        property bool dragged: false
        onPressed: mouse => {
            previous = origin = Qt.point(mouse.x, mouse.y)
            dragged = false
        }
        onClicked: mouse => {
            if (!dragged && mouse.button === Qt.LeftButton)
                root.selectAt(mouse.x, mouse.y)
        }
        onPositionChanged: mouse => {
            if (!pressed) return
            if (!dragged && Math.hypot(mouse.x-origin.x,mouse.y-origin.y) < drag.threshold) return
            dragged = true
            root.useCamera = false
            const dx = mouse.x - previous.x
            const dy = mouse.y - previous.y
            if (pressedButtons & Qt.LeftButton) {
                const angles = pivot.eulerRotation
                pivot.eulerRotation = Qt.vector3d(Math.min(89, Math.max(-89, angles.x - dy * 0.4)), angles.y - dx * 0.4, 0)
            } else {
                pivot.position = pivot.position.plus(pivot.right.times(-dx * orbitCamera.z / height))
                                               .plus(pivot.up.times(dy * orbitCamera.z / height))
            }
            previous = Qt.point(mouse.x, mouse.y)
        }
        onDoubleClicked: { root.useCamera = false; root.fit() }
        onWheel: wheel => {
            root.useCamera = false
            orbitCamera.z = Math.max(root.radius * 0.01, Math.min(root.radius * 100, orbitCamera.z * Math.pow(0.998, wheel.angleDelta.y)))
        }
    }
}
