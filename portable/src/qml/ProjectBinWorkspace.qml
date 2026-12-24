// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import org.kde.ki18n
import online.wunjo.make as Wunjo

ColumnLayout {
    id: root
    signal noticeDismissed()
    required property var controls
    required property var tagPanel
    property bool tagsVisible: false
    property var notice: ({})
    property var motion
    property var scenes
    property bool sceneMode: false
    property bool viewingScenes: false
    onSceneModeChanged: viewingScenes = sceneMode
    onScenesChanged: viewingScenes = sceneMode
    Connections {
        target: root.scenes ?? null
        function onShowRequested() { root.viewingScenes = true }
        function onFileReady(path) { root.viewingScenes = false }
    }
    property Wunjo.ProjectBinViewModel entries
    readonly property var pending: motion?.pendingScenes ?? []
    readonly property var composition: entries?.currentMotion
    readonly property bool motionSelected: !!composition?.scene_id
    onEntriesChanged: entries?.setMotionSources(pending)
    onPendingChanged: entries?.setMotionSources(pending)
    property var monitor
    property var expandCommand
    readonly property var frame: Window.window
    readonly property bool combined: !viewingScenes && !!monitor && !!frame?.binGroup?.binActive && visible
    readonly property bool hasSource: !motionSelected && (monitor?.sourceProxy?.clipId ?? -1) >= 0
    property bool hasMedia: false
    property bool collapsed: false
    property real previewHeight: 0
    spacing: 0
    function focusSearch() { viewingScenes = false; toolbar.focusSearch() }

    Connections {
        target: root.entries
        function onMotionActivated(sceneId) { root.motion?.show(sceneId) }
        function onMotionPreviewRequested(sceneId) { root.motion?.previewFromBin(sceneId) }
    }
    Connections {
        target: root.motion ?? null
        function onSceneSelected(sceneId, binId) { root.entries?.selectScene(sceneId, binId) }
    }

    RowLayout {
        id: tabs
        readonly property bool compact: width < 210
        visible: !!root.scenes
        Layout.fillWidth: true
        spacing: 0
        UnderlineTabButton {
            objectName: "binMediaTab"
            leftPadding: tabs.compact ? 4 : 14
            rightPadding: leftPadding
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            text: KI18n.i18n("Media")
            checkable: false
            autoExclusive: false
            checked: !root.viewingScenes
            onClicked: root.viewingScenes = false
        }
        UnderlineTabButton {
            objectName: "bin3dTab"
            leftPadding: tabs.compact ? 4 : 14
            rightPadding: leftPadding
            Layout.fillWidth: !tabs.compact
            Layout.preferredWidth: tabs.compact ? 56 : implicitWidth
            Layout.minimumWidth: 54
            icon.name: "scene-3d"
            text: !tabs.compact && root.scenes?.sources.length ? "3D (" + root.scenes.sources.length + ")" : "3D"
            checkable: false
            autoExclusive: false
            checked: root.viewingScenes
            onClicked: root.viewingScenes = true
        }
    }
    SceneBin {
        visible: root.viewingScenes
        workspace: root.scenes
        grid: root.entries?.grid ?? false
        thumbnailHeight: root.entries?.thumbnailSize.height ?? 96
        onToggleView: Wunjo.Core.triggerAction(grid ? "bin_view_mode_tree" : "bin_view_mode_icon")
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumWidth: 0
        Layout.minimumHeight: 0
    }
    ProjectBinToolbar {
        visible: !root.viewingScenes
        id: toolbar
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        controls: root.controls
    }
    ProjectBinTags {
        id: tags
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        visible: !root.viewingScenes && root.tagsVisible
        tagPanel: root.tagPanel
    }
    Item {
        id: viewport
        visible: !root.viewingScenes
        objectName: "binViewport"
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.preferredWidth: 350
        Layout.preferredHeight: 300
        clip: true
    }
    // Only change the visual parent. The monitor, its native video window,
    // transport, zoom and shortcuts stay owned by the original dock.
    Binding {
        target: root.monitor ?? null
        property: "parent"
        when: root.combined && root.hasSource
        value: preview
        restoreMode: Binding.RestoreBindingOrValue
    }
    Binding {
        target: root.monitor ?? null
        property: "embedded"
        when: !!target
        value: root.combined && root.hasSource
    }
    ColumnLayout {
        id: source
        objectName: "binPreview"
        visible: root.combined && (root.hasSource || root.motionSelected)
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        spacing: 0
        readonly property real limit: Math.max(0, root.height - (tabs.visible ? tabs.height : 0) - toolbar.height - (root.tagsVisible ? tags.height : 0) - 142)
        readonly property bool still: !root.motionSelected && !!root.monitor?.stillImage
        readonly property int minimum: still ? 110 : 172
        readonly property bool canPreview: limit >= minimum && width >= 176
        readonly property bool open: !root.collapsed && canPreview
        MouseArea {
            Layout.fillWidth: true
            implicitHeight: 10
            enabled: source.open
            cursorShape: Qt.SizeVerCursor
            hoverEnabled: true
            property real initialY
            property real initialHeight
            onPressed: mouse => {
                initialY = mapToGlobal(0, mouse.y).y
                initialHeight = preview.height
            }
            onPositionChanged: mouse => {
                if (pressed)
                    root.previewHeight = Math.min(source.limit, Math.max(source.minimum, initialHeight + initialY - mapToGlobal(0, mouse.y).y))
            }
            onDoubleClicked: root.previewHeight = 0
            Rectangle {
                anchors.centerIn: parent
                width: parent.containsMouse ? 52 : parent.width
                height: parent.containsMouse ? 3 : 1
                radius: 2
                color: parent.containsMouse ? root.palette.link : root.palette.mid
            }
        }
        RowLayout {
            Layout.fillWidth: true
            spacing: 2
            SettingsIconButton {
                implicitWidth: 26
                implicitHeight: 28
                symbol: source.open ? "go-down" : "go-up"
                label: source.open ? KI18n.i18n("Minimize") : KI18n.i18n("Expand")
                visible: source.canPreview
                onClicked: root.collapsed = !root.collapsed
            }
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: root.composition?.name || root.monitor?.sourceProxy?.clipName || KI18n.i18n("Clip Monitor")
                textFormat: Text.PlainText
                font.weight: Font.DemiBold
                elide: Text.ElideMiddle
                HoverHandler { id: nameHover }
                ToolTip.visible: nameHover.hovered && truncated
                ToolTip.text: text
            }
            SettingsIconButton {
                objectName: "expandBinPreview"
                implicitHeight: 28
                symbol: root.motionSelected ? "motion_path_animations" : "zoom-fit-best"
                label: root.motionSelected ? KI18n.i18n("Motion Graphics…") : KI18n.i18n("Clip Monitor")
                onClicked: root.motionSelected ? root.motion.show(root.composition.scene_id) : root.expandCommand?.trigger()
            }
        }
        Item {
            id: preview
            visible: source.open
            Layout.fillWidth: true
            readonly property real naturalHeight: (root.motionSelected || root.monitor?.allowZoom ? width * 9 / 16 : 95)
                + (source.still ? 22 : width < 456 ? 114 : 78)
            Layout.preferredHeight: Math.min(source.limit, root.previewHeight || Math.max(source.minimum, naturalHeight))
            MotionBinPreview {
                anchors.fill: parent
                visible: root.motionSelected
                motion: root.motion
                scene: root.composition
                monitor: root.monitor
            }
        }
    }
    PanelNotice {
        messageData: root.notice
        onDismissed: root.noticeDismissed()
    }
}
