// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import org.kde.ki18n

ColumnLayout {
    id: root
    signal noticeDismissed()
    required property var controls
    required property var tagPanel
    property bool tagsVisible: false
    property var notice: ({})
    property var monitor
    property var expandCommand
    readonly property var frame: Window.window
    readonly property bool combined: !!monitor && !!frame?.binGroup?.binActive && visible
    readonly property bool hasSource: (monitor?.sourceProxy?.clipId ?? -1) >= 0
    property bool hasMedia: false
    property bool collapsed: false
    property real previewHeight: 0
    spacing: 0
    function focusSearch() { toolbar.focusSearch() }

    ProjectBinToolbar {
        id: toolbar
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        controls: root.controls
    }
    ProjectBinTags {
        id: tags
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        visible: root.tagsVisible
        tagPanel: root.tagPanel
    }
    Item {
        id: viewport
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
        visible: root.combined && root.hasSource
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        spacing: 0
        readonly property real limit: Math.max(0, root.height - toolbar.height - (root.tagsVisible ? tags.height : 0) - 142)
        readonly property int minimum: root.monitor?.stillImage ? 110 : 172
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
                text: root.monitor?.sourceProxy?.clipName || KI18n.i18n("Clip Monitor")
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
                symbol: "zoom-fit-best"
                label: KI18n.i18n("Clip Monitor")
                onClicked: root.expandCommand?.trigger()
            }
        }
        Item {
            id: preview
            visible: source.open
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(source.limit, root.previewHeight || Math.max(source.minimum,
                (root.monitor?.allowZoom ? width * 9 / 16 : 95) + (root.monitor?.stillImage ? 22 : width < 456 ? 114 : 78)))
        }
    }
    PanelNotice {
        messageData: root.notice
        onDismissed: root.noticeDismissed()
    }
}
