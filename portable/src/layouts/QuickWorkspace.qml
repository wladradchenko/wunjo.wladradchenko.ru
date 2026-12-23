// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import online.wunjo.make as Wunjo
import com.kdab.dockwidgets 2.0 as Dock

// Each panel supplies a stable layout id and its localized caption. Create the
// controllers once, before restoring the user's layout. Moving a dock must
// preserve its content item and any unfinished edits.
ApplicationWindow {
    id: window
    signal escapePressed()
    required property var panels
    property var motion
    readonly property var surfaces: new Map()
    function surfaceFor(panelId: string): Item {
        return surfaces.get(panelId) || null
    }
    property alias layout: saver
    // Native video surfaces must stay hidden while docks are reparented.
    property bool restoringLayout: false
    // Let Quick polish the final header and panels before the first frame.
    // The native child must wait for that frame or it can cover neighbouring
    // docks with the previous monitor geometry during the swap.
    property bool presentingLayout: false
    onRestoringLayoutChanged: if (restoringLayout) presentingLayout = true
    onFrameSwapped: if (presentingLayout && !restoringLayout) presentingLayout = false
    signal layoutReady()
    function finishLayoutRestore() {
        if (!restoringLayout) return
        restoringLayout = false
        layoutReady()
        updateHeader()
    }
    property Item binGroup
    property Item binImportHint
    property Item inspectorGroup
    property Item topLeftGroup
    property Item topRightGroup
    // Let the native dividers and the middle docks use the entire window.
    // Reserve a separate toolbar row when a layout has no room between the sides.
    readonly property bool canSplitHeader: !!topLeftGroup && !!topRightGroup && !extraBar.visible
        && width - topLeftGroup.width - topRightGroup.width >= 160
    property bool splitHeader: false
    onCanSplitHeaderChanged: Qt.callLater(updateHeader)
    function updateHeader() { if (!restoringLayout) splitHeader = canSplitHeader }
    readonly property real sideHeaderHeight: splitHeader ? headerSlot.height : 0
    property Item overlayGroup
    property int overlayEdge
    Rectangle {
        parent: window.overlayGroup
        visible: !!parent
        anchors.fill: parent
        z: -1
        color: window.palette.window
    }
    MouseArea {
        id: resize
        parent: window.overlayGroup
        visible: !!parent
        z: 10
        readonly property bool vertical: window.overlayEdge === Qt.RightEdge || window.overlayEdge === Qt.LeftEdge
        readonly property bool trailing: window.overlayEdge === Qt.RightEdge || window.overlayEdge === Qt.BottomEdge
        width: vertical ? 7 : parent?.width ?? 0
        height: vertical ? parent?.height ?? 0 : 7
        x: vertical && !trailing ? (parent?.width ?? 0) - width : 0
        y: !vertical && !trailing ? (parent?.height ?? 0) - height : 0
        cursorShape: vertical ? Qt.SizeHorCursor : Qt.SizeVerCursor
        property real start
        property rect initial
        function coordinate(mouse) {
            const point = mapToItem(window.contentItem, mouse.x, mouse.y)
            return vertical ? point.x : point.y
        }
        onPressed: mouse => {
            start = coordinate(mouse)
            initial = Qt.rect(parent.x, parent.y, parent.width, parent.height)
        }
        onPositionChanged: mouse => {
            if (!pressed || !parent) return
            const delta = (coordinate(mouse) - start) * (trailing ? -1 : 1)
            if (vertical) {
                parent.width = Math.max(200, Math.min(parent.parent.width - 60, initial.width + delta))
                if (trailing) parent.x = initial.x + initial.width - parent.width
            } else {
                parent.height = Math.max(150, Math.min(parent.parent.height - 60, initial.height + delta))
                if (trailing) parent.y = initial.y + initial.height - parent.height
            }
        }
    }
    // Basic controls must use the editor palette even when the platform style differs.
    SystemPalette { id: colors }
    SystemPalette { id: disabledColors; colorGroup: SystemPalette.Disabled }
    palette.window: colors.window
    palette.windowText: colors.windowText
    palette.base: colors.base
    palette.alternateBase: colors.alternateBase
    palette.text: colors.text
    palette.button: colors.button
    palette.buttonText: colors.buttonText
    palette.highlight: colors.highlight
    palette.highlightedText: colors.highlightedText
    palette.placeholderText: colors.placeholderText
    palette.link: colors.accent
    palette.linkVisited: colors.accent
    palette.mid: colors.mid
    palette.dark: colors.dark
    palette.light: colors.light
    palette.disabled.text: disabledColors.text
    palette.disabled.windowText: disabledColors.windowText
    palette.disabled.buttonText: disabledColors.buttonText
    color: palette.window
    header: Item {
        height: window.splitHeader ? 0 : headerSlot.height + (extraBar.visible ? extraBar.height : 0)
        Item {
            id: headerSlot
            objectName: "workspaceHeader"
            width: parent.width
            height: children.length ? Math.max(32, children[0].implicitHeight) : 0
        }
        Item {
            id: extraBar
            y: headerSlot.height
            objectName: "workspaceToolbar"
            width: parent.width
            height: children.length ? children[0].implicitHeight : 0
            visible: false
        }
    }
    Wunjo.MotionImportDialog {
        motion: window.motion
        automatic: true
    }
    footer: Item {
        objectName: "workspaceFooter"
        implicitHeight: 32
        Rectangle {
            // The status message paints its own opaque background.
            z: 1
            width: parent.width
            height: 1
            color: Qt.alpha(colors.windowText, 0.1)
        }
    }
    Dock.LayoutSaver { id: saver }
    Item {
        objectName: "workspaceArea"
        anchors.fill: parent
        Keys.onEscapePressed: window.escapePressed()
    }
    Loader {
        anchors.fill: parent
        active: window.panels.length > 0
        sourceComponent: Dock.DockingArea {
            uniqueName: "WunjoKDDock"
            // Let menus and focused editors consume Escape before the timeline.
            Keys.onEscapePressed: window.escapePressed()
            Repeater {
                model: window.panels
                delegate: Dock.DockWidget {
                    id: dock
                    required property var modelData
                    uniqueName: modelData.id
                    title: modelData.title
                    Item {
                        objectName: dock.modelData.id
                        palette: window.palette
                        implicitWidth: 260
                        implicitHeight: 240
                        Component.onCompleted: window.surfaces.set(dock.modelData.id, this)
                    }
                }
            }
        }
    }
}
