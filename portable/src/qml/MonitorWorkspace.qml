// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls
import online.wunjo.make as Wunjo
import org.kde.kirigami as Kirigami

Item {
    id: workspace
    anchors.fill: parent
    property var sourceProxy
    property bool stillImage: false
    property bool embedded: false
    readonly property bool stillPreview: embedded && stillImage && !fullscreen
    required property var video
    property var timeline
    property var tabs
    property bool clipMonitor: false
    property bool fixedSize: false
    readonly property bool showShortcuts: height >= 274 && !fullscreen && !fixedSize
    readonly property bool spacious: width >= 480 && height >= 320 && !fullscreen && !fixedSize
    readonly property int inset: spacious && !scrollable ? 10 : 0
    readonly property string caption: tabs?.sequences.length > 1 ? tabs.sequences[tabs.selected]?.name ?? "" : ""
    property bool fullscreen: false
    property bool allowZoom: true
    property real zoom: 1
    property bool scrollable: zoom > 1 && allowZoom
    signal scrolled(real horizontal, real vertical, int gutter)
    function updateOffsets() {
        scrolled(horizontal.position / Math.max(0.001, 1 - horizontal.size),
                 vertical.position / Math.max(0.001, 1 - vertical.size), vertical.width)
    }
    function pan(dx: real, dy: real) {
        if (!scrollable) return
        horizontal.position = Math.max(0, Math.min(1 - horizontal.size, horizontal.position + dx * (1 - horizontal.size) / (width * zoom)))
        vertical.position = Math.max(0, Math.min(1 - vertical.size, vertical.position + dy * (1 - vertical.size) / (surface.height * zoom)))
    }
    function setZoom(value: real) {
        const centered = zoom <= 1 || value <= 1
        changeZoom(value, centered ? 0.5 : horizontal.position / (1 - horizontal.size),
                   centered ? 0.5 : vertical.position / (1 - vertical.size))
    }
    function changeZoom(value: real, x: real, y: real) {
        zoom = value
        horizontal.position = x * (1 - horizontal.size)
        vertical.position = y * (1 - vertical.size)
        updateOffsets()
    }
    // A native video window always stacks above Quick items. Keep its viewport
    // inside the uncovered part of the monitor while a sidebar is open.
    // Only the main workspace supplies overlay geometry. Floating docks have their own windows.
    readonly property var hostWindow: Window.window
    readonly property Item overlay: hostWindow?.overlayGroup ?? null
    readonly property int edge: hostWindow?.overlayEdge ?? 0
    readonly property rect covered: {
        if (!overlay || !overlay.visible) return Qt.rect(0, 0, 0, 0)
        for (let item = workspace; item; item = item.parent) {
            if (item === overlay) return Qt.rect(0, 0, 0, 0)
        }
        const r = mapFromItem(overlay.parent, overlay.x, overlay.y, overlay.width, overlay.height)
        if (r.x >= width || r.y >= controls.y || r.x + r.width <= 0 || r.y + r.height <= 0)
            return Qt.rect(0, 0, 0, 0)
        return r
    }
    readonly property bool moving: !hostWindow || !!hostWindow.presentingLayout
    onMovingChanged: {
        if (moving && !fullscreen && video) video.hide()
    }
    Connections {
        target: workspace.hostWindow && !workspace.hostWindow.transientParent ? workspace.hostWindow : null
        function onLayoutReady() {
            if (workspace.visible && !workspace.fullscreen && workspace.video)
                still.capture(workspace.video)
        }
    }
    Rectangle {
        anchors.fill: surface
        color: workspace.video?.color ?? "black"
        Wunjo.LayoutFrame {
            id: still
            anchors.fill: parent
        }
    }
    Row {
        id: header
        visible: workspace.spacious && workspace.caption.length > 0 && !workspace.scrollable
        x: workspace.inset + 3
        height: visible ? 28 : 0
        spacing: 7
        Kirigami.Icon {
            anchors.verticalCenter: parent.verticalCenter
            width: 15
            height: 15
            source: "video-mlt-playlist"
            isMask: true
            color: caption.color
        }
        Label {
            id: caption
            anchors.verticalCenter: parent.verticalCenter
            text: workspace.caption
            textFormat: Text.PlainText
            opacity: 0.75
            width: Math.max(0, workspace.width - 52)
            elide: Text.ElideMiddle
            HoverHandler { id: hover }
            ToolTip.visible: truncated && hover.hovered
            ToolTip.text: text
        }
    }
    WindowContainer {
        id: surface
        readonly property rect overlap: workspace.covered
        visible: width > 0 && height > 0 && !workspace.moving
        anchors.leftMargin: workspace.inset + (workspace.edge === Qt.LeftEdge ? Math.min(vertical.x, overlap.x + overlap.width) : 0)
        anchors.topMargin: Math.max(header.height, workspace.inset, workspace.edge === Qt.TopEdge ? Math.min(horizontal.y, overlap.y + overlap.height) : 0)
        anchors.rightMargin: workspace.inset + (workspace.edge === Qt.RightEdge && overlap.width ? Math.max(0, vertical.x - Math.max(0, overlap.x)) : 0)
        anchors.bottomMargin: workspace.edge === Qt.BottomEdge && overlap.height ? Math.max(0, horizontal.y - Math.max(0, overlap.y)) : 0
        window: workspace.fullscreen ? null : workspace.video
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: vertical.left
        anchors.bottom: horizontal.top
    }
    ScrollBar {
        id: vertical
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.bottom: horizontal.top
        orientation: Qt.Vertical
        policy: ScrollBar.AlwaysOn
        width: workspace.scrollable ? implicitWidth : 0
        visible: workspace.scrollable
        size: 1 / (1 + workspace.zoom)
        onPositionChanged: workspace.updateOffsets()
    }
    ScrollBar {
        id: horizontal
        anchors.left: parent.left
        anchors.right: vertical.left
        anchors.bottom: controls.top
        orientation: Qt.Horizontal
        policy: ScrollBar.AlwaysOn
        height: workspace.scrollable ? implicitHeight : 0
        visible: workspace.scrollable
        size: 1 / (1 + workspace.zoom)
        onPositionChanged: workspace.updateOffsets()
    }
    Item {
        id: controls
        objectName: "controlsHost"
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        visible: !workspace.stillPreview
        height: !visible ? 0 : children.length ? children[0].implicitHeight : 38
    }
}
