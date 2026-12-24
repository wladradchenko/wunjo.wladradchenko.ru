// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import org.kde.ki18n
import online.wunjo.make as Wunjo
import org.kde.kirigami as Kirigami

Control {
    id: root
    objectName: "scenePanel"
    property var workspace
    readonly property var scene: workspace?.scene ?? ({})
    readonly property bool busy: workspace?.busy ?? false
    readonly property var view: viewport.item
    readonly property bool ready: !!view?.ready
    readonly property bool compact: width < 520
    readonly property string previewUrl: scene.preview?.toString() ?? ""
    padding: 0
    clip: true
    component Tool: SettingsIconButton {
        implicitWidth: 29
        implicitHeight: 30
    }
    focus: true
    onSceneChanged: reload()
    onVisibleChanged: reload()
    function reload() {
        // Unload the graphics resources when changing projects or leaving the workspace.
        viewport.active = false
        if (visible)
            Qt.callLater(loadPreview)
    }
    function loadPreview() {
        if (visible && scene.builtin && !previewUrl && !busy && !workspace.message) {
            workspace.refresh()
            return
        }
        if (visible && previewUrl.length) {
            viewport.setSource(Qt.resolvedUrl("SceneViewport.qml"), {workspace: workspace, scene: scene})
            viewport.active = true
        }
    }
    function pause() { if (view) view.playing = false }
    function handleKey(event) {
        if (event.modifiers || !ready) return
        if (event.key === Qt.Key_Space) view.togglePlay()
        else if (event.key === Qt.Key_Left) view.step(-1)
        else if (event.key === Qt.Key_Right) view.step(1)
        else return
        event.accepted = true
    }
    Keys.onShortcutOverride: event => {
        if (root.ready && !event.modifiers && [Qt.Key_Left, Qt.Key_Right, Qt.Key_Space].includes(event.key))
            event.accepted = true
    }
    Keys.onPressed: event => root.handleKey(event)
    Dialogs.FileDialog {
        id: picker
        title: KI18n.i18n("Import 3D scenes")
        nameFilters: root.workspace?.filters ?? []
        fileMode: Dialogs.FileDialog.OpenFiles
        onAccepted: root.workspace.importFiles(selectedFiles)
    }
    Dialogs.FileDialog {
        id: exportGlb
        property string sceneId
        fileMode: Dialogs.FileDialog.SaveFile
        defaultSuffix: "glb"
        nameFilters: ["GLB (*.glb)"]
        title: KI18n.i18n("Export GLB")
        onAccepted: root.workspace.exportScene(sceneId, selectedFile, false)
    }
    background: Rectangle { color: root.palette.window }
    contentItem: ColumnLayout {
        spacing: 0
        RowLayout {
            Layout.fillWidth: true
            Layout.bottomMargin: 4
            Layout.leftMargin: 12
            Layout.rightMargin: 8
            spacing: 2
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: root.scene.name || KI18n.i18n("3D Scene")
                textFormat: Text.PlainText
                font.weight: Font.DemiBold
                elide: Text.ElideMiddle
                HoverHandler { id: fileHover }
                ToolTip.visible: fileHover.hovered && !!root.scene.path
                ToolTip.text: root.scene.path ?? ""
            }
            Label {
                visible: root.ready && root.width >= 370
                text: (root.view?.fps ?? 0).toFixed(2) + " fps"
                font.pixelSize: 11
                opacity: 0.68
            }
            Tool {
                visible: !!root.scene.builtin
                symbol: "edit-undo"
                enabled: !root.busy && !!root.scene.canUndo
                label: KI18n.i18n("Undo")
                onClicked: root.workspace.history(false)
            }
            Tool {
                visible: !!root.scene.builtin
                symbol: "edit-redo"
                enabled: !root.busy && !!root.scene.canRedo
                label: KI18n.i18n("Redo")
                onClicked: root.workspace.history(true)
            }
            Tool {
                symbol: "folder-open"
                label: KI18n.i18n("Import 3D scenes")
                enabled: !root.busy
                onClicked: picker.open()
            }
            Tool {
                objectName: "sceneCamera"
                symbol: "video"
                label: KI18n.i18n("Scene camera")
                enabled: !!root.view?.cameras.length
                checked: !!root.view?.useCamera
                onClicked: root.view.useCamera = !root.view.useCamera
            }
            Tool {
                symbol: "zoom-fit-best"
                label: KI18n.i18n("Fit scene in view")
                enabled: root.ready
                onClicked: { root.view.useCamera = false; root.view.fit() }
            }
            Tool {
                symbol: "view-refresh"
                label: KI18n.i18n("Reload preview from source")
                enabled: !root.busy && !!root.scene.available && (!root.scene.plugin || !!root.scene.installed)
                onClicked: root.workspace.refresh()
            }
        }
        Rectangle {
            id: stage
            color: root.ready ? Wunjo.WunjoSettings.window_background : "transparent"
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 0
            clip: true
            Rectangle {
                anchors.fill: parent
                visible: !root.ready
                radius: 6
                color: root.previewUrl ? "#171c23" : Qt.alpha(root.palette.windowText, 0.05)
            }
            Loader {
                id: viewport
                objectName: "sceneLoader"
                active: false
                anchors.centerIn: parent
                readonly property real ratio: root.view?.aspect ?? 0
                width: ratio > 0 ? Math.min(parent.width, parent.height * ratio) : parent.width
                height: ratio > 0 ? width / ratio : parent.height
            }
            Connections {
                target: root.view ?? null
                function onSelected(name, position) {
                    picked.text = name
                    picked.x = Math.max(0, Math.min(stage.width-picked.width, viewport.x + position.x - picked.width/2))
                    picked.y = Math.max(0, viewport.y + position.y - picked.height - 12)
                    dismissPick.restart()
                }
            }
            Label {
                id: picked
                visible: dismissPick.running && root.ready
                textFormat: Text.PlainText
                elide: Text.ElideRight
                width: Math.min(implicitWidth, stage.width)
                padding: 6
                color: root.palette.link
                background: Rectangle { color: root.palette.window; radius: 5; border.color: root.palette.link }
                Timer { id: dismissPick; interval: 1400 }
            }
            TapHandler { onPressedChanged: if (pressed) root.forceActiveFocus() }
            ColumnLayout {
                anchors.centerIn: parent
                width: Math.max(0, Math.min(380, parent.width - 20))
                visible: !root.ready
                spacing: 12
                Kirigami.Icon {
                    Layout.alignment: Qt.AlignHCenter
                    Layout.preferredWidth: 46
                    Layout.preferredHeight: 46
                    visible: stage.height > 174
                    isMask: true
                    source: "scene-3d"
                    color: root.previewUrl ? "white" : root.palette.link
                }
                Label {
                    Layout.fillWidth: true
                    horizontalAlignment: Text.AlignHCenter
                    color: root.previewUrl ? "white" : root.palette.windowText
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                    text: {
                        if (viewport.status === Loader.Error) return KI18n.i18n("Qt Quick 3D could not be loaded.")
                        if (root.view?.error) return root.view.error
                        if (root.previewUrl) return KI18n.i18n("Loading preview…")
                        if (!root.scene.id) return KI18n.i18n("Describe a scene in chat, open it from the 3D tab or drop a file here.")
                        if (!root.scene.available) return KI18n.i18n("Source file missing.")
                        if (!root.scene.installed) return KI18n.i18n("Install %1 to prepare a preview.", root.scene.provider)
                        return root.busy ? KI18n.i18n("Preparing 3D preview…") : KI18n.i18n("Prepare a preview to explore this scene.")
                    }
                }
                SettingsActionButton {
                    Layout.alignment: Qt.AlignHCenter
                    visible: !root.busy && (!root.scene.id || ((root.scene.builtin || !!root.scene.canRender) && !root.previewUrl))
                    icon.name: "folder-open"
                    text: root.scene.id ? KI18n.i18n("Prepare preview") : KI18n.i18n("Import 3D scenes…")
                    onClicked: root.scene.id ? root.workspace.refresh() : picker.open()
                }
            }
            DropArea {
                anchors.fill: parent
                enabled: !root.busy
                onEntered: drag => { drag.accepted = drag.hasUrls }
                onDropped: drop => {
                    root.workspace.importFiles(drop.urls)
                    drop.acceptProposedAction()
                }
            }
            PreviewTransport {
                id: transport
                buttonPrefix: "scene"
                scrubbing: ruler.pressed
                suppressed: !root.ready || frameCount < 2
                currentFrame: root.view?.frame ?? 0
                frameCount: root.view?.count ?? 1
                fps: root.view?.fps ?? 25
                playing: !!root.view?.playing
                onSeek: index => { root.pause(); root.view.seek(index) }
                onTogglePlay: { root.forceActiveFocus(); root.view.togglePlay() }
            }
        }
        MotionRuler {
            id: ruler
            objectName: "scenePosition"
            visible: !transport.suppressed
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            Layout.preferredHeight: 24
            fps: transport.fps
            seconds: transport.frameCount / fps
            to: transport.frameCount - 1
            value: transport.currentFrame
            onPressedChanged: if (pressed) {
                root.pause()
                transport.reveal(1800)
            }
            onMoved: if (root.ready) {
                root.pause()
                root.view.seek(Math.round(value))
            }
        }
        Rectangle {
            visible: !!root.scene.id
            Layout.fillWidth: true
            Layout.preferredHeight: 1
            color: Qt.alpha(root.palette.windowText, 0.13)
        }
        RowLayout {
            visible: !!root.scene.id
            Layout.fillWidth: true
            Layout.leftMargin: 10
            Layout.rightMargin: 8
            Layout.topMargin: 4
            Layout.bottomMargin: 4
            spacing: 4
            ComboBox {
                visible: (root.view?.timelines.length ?? 0) > 1
                Layout.preferredWidth: root.compact ? 75 : 132
                Layout.minimumWidth: 50
                model: root.view?.timelines.length ?? 0
                displayText: KI18n.i18n("Animation %1", currentIndex + 1)
                onActivated: index => root.view.track = index
            }
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: root.scene.provider || "GLB"
                elide: Text.ElideRight
                textFormat: Text.PlainText
            }
            SettingsActionButton {
                objectName: "sceneExport"
                visible: !!root.scene.builtin
                enabled: !root.busy && root.ready
                icon.name: "document-export"
                text: KI18n.i18n("Export GLB")
                display: root.compact ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
                ToolTip.visible: hovered
                ToolTip.text: text
                onClicked: {
                    exportGlb.sceneId = root.scene.id
                    exportGlb.open()
                }
            }
            Tool {
                visible: !!root.scene.receivers?.length
                enabled: !root.busy && root.ready
                symbol: "document-open"
                label: KI18n.i18n("Open in another application")
                onClicked: receivers.open()
                Menu {
                    id: receivers
                    Instantiator {
                        model: root.scene.receivers ?? []
                        delegate: MenuItem {
                            required property var modelData
                            text: KI18n.i18n("Open in %1", modelData.name)
                            onTriggered: { root.pause(); root.workspace.openWith(modelData.id) }
                        }
                        onObjectAdded: (index, item) => receivers.insertItem(index, item)
                        onObjectRemoved: (index, item) => receivers.removeItem(item)
                    }
                }
            }
            SettingsActionButton {
                visible: !!root.scene.canOpen
                enabled: !root.busy
                icon.name: "document-open"
                text: KI18n.i18n("Open source")
                display: root.compact ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
                implicitWidth: root.compact ? 34 : implicitContentWidth + 24
                ToolTip.visible: hovered
                ToolTip.text: text
                onClicked: { root.pause(); root.workspace.openExternal() }
            }
            SettingsActionButton {
                objectName: "sceneSnapshot"
                icon.name: "camera-photo"
                text: KI18n.i18n("Snapshot")
                enabled: root.ready && !root.busy
                display: root.compact ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
                implicitWidth: root.compact ? 34 : implicitContentWidth + 24
                ToolTip.visible: hovered
                ToolTip.text: KI18n.i18n("Save this view as a PNG in the Project Bin")
                onClicked: { root.pause(); root.workspace.snapshot(root.view) }
            }
            SettingsActionButton {
                objectName: "sceneRender"
                display: root.width < 275 ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
                highlighted: true
                text: KI18n.i18n("Render")
                enabled: !root.busy && !!root.scene.canRender
                icon.name: "video"
                ToolTip.visible: hovered
                ToolTip.text: KI18n.i18n("Create a new video using the source scene camera")
                onClicked: { root.pause(); root.workspace.render() }
            }
        }
        RowLayout {
            Layout.fillWidth: true
            Layout.leftMargin: 10
            Layout.rightMargin: 8
            Layout.bottomMargin: 4
            visible: status.text.length > 0 || root.busy
            Label {
                id: status
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
                maximumLineCount: 3
                elide: Text.ElideRight
                ToolTip.visible: truncated && statusHover.hovered
                ToolTip.text: text
                HoverHandler { id: statusHover }
                text: {
                    if (root.workspace?.message) return root.workspace.message
                    if (!root.scene.id) return ""
                    if (!root.scene.available && root.previewUrl) return KI18n.i18n("The source is missing. Showing the saved preview.")
                    if (root.scene.stale) return KI18n.i18n("The source has changed. Reload the preview to see the latest version.")
                    if (!root.scene.builtin && !root.scene.plugin) return KI18n.i18n("GLB preview only. Import the source project to render a video.")
                    if (!root.scene.installed && root.previewUrl) return KI18n.i18n("Install %1 to render this scene.", root.scene.provider)
                    if (root.ready && !root.view.useCamera) return KI18n.i18n("Drag to orbit, right-drag to pan, scroll to zoom. Render uses the scene camera.")
                    return ""
                }
            }
            SettingsActionButton {
                visible: root.busy
                text: KI18n.i18n("Cancel")
                onClicked: root.workspace.cancel()
            }
        }
        ProgressBar {
            Layout.fillWidth: true
            visible: root.busy
            indeterminate: (root.workspace?.progress ?? -1) < 0
            value: (root.workspace?.progress ?? 0) / 100
        }
    }
}
