// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import com.kdab.dockwidgets 2.0 as Dock

// Keep the native KDDockWidgets tab hit targets and drag handling on both edges.
Rectangle {
    id: group
    property Dock.GroupView groupCpp
    readonly property QtObject titleBarCpp: groupCpp?.titleBar ?? null
    readonly property bool hasCustomMouseEventRedirector: false
    readonly property int nonContentsHeight: headerInset + titleBar.height + 2 + (tabs.vertical ? 0 : tabs.height)
    readonly property int tabBarHeight: tabs.vertical ? 0 : tabs.height
    anchors.fill: parent
    SystemPalette { id: colors }
    color: colors.window
    onGroupCppChanged: {
        if (groupCpp)
            groupCpp.setStackLayout(stack)
    }
    onNonContentsHeightChanged: groupCpp?.geometryUpdated()

    // Restoring a saved workspace clears the layout id. The actual tab
    // groups determine whether the source monitor belongs inside the bin.
    readonly property var frame: Window.window
    readonly property bool docked: visible && !!frame && !frame.transientParent && !titleBar.overlay && !frame.restoringLayout
    readonly property bool withBin: tabs.names.includes("project_bin")
    readonly property bool withInspector: !withBin && tabs.names.includes("chat")
    readonly property bool chatInspecting: docked && withInspector && tabs.names.includes("effect_stack")
                                            && tabs.names[tabs.currentTabIndex] === "chat"
    readonly property bool combined: docked && withBin && tabs.names.includes("clipmonitor")
    readonly property bool binActive: combined && tabs.names[tabs.currentTabIndex] === "project_bin"
    // Older saved layouts can have the former preview tab selected. Leave
    // explicit requests to expand the monitor after restoration untouched.
    onCombinedChanged: if (combined) Qt.callLater(restoreBin)
    function restoreBin() {
        if (combined && tabs.names[tabs.currentTabIndex] === "clipmonitor")
            tabs.tabBarCpp?.setCurrentIndex(tabs.names.indexOf("project_bin"))
    }
    Binding {
        target: group.docked && group.withBin ? group.frame : null
        property: "binGroup"
        when: !!target
        value: group
    }
    Binding {
        target: group.docked && group.withInspector ? group.frame : null
        property: "inspectorGroup"
        when: !!target
        value: group
    }

    // Use the actual corners, including when the project restores an unnamed
    // layout. Detached panels and sidebar overlays keep their own title bars.
    // KDDockWidgets emits geometry changes while it resizes neighbours.
    // Wait for the entire splitter move before changing header height.
    property int topEdge: 0
    function updateCorner() {
        const origin = docked ? mapToItem(frame.contentItem, 0, 0) : Qt.point(-1, -1)
        topEdge = origin.y !== 0 || width <= 0 ? 0
                : origin.x === 0 ? (width >= 128 ? Qt.LeftEdge : 0)
                // Compact layout picker and search (92), spacing (4),
                // render button (34) and outer margins (14).
                : origin.x + width === frame.width ? (width >= 144 ? Qt.RightEdge : 0)
                : Qt.TopEdge
    }
    Connections {
        target: group.frame && !group.frame.transientParent ? group.frame : null
        function onLayoutReady() {
            tabs.updatePanels()
            group.updateCorner()
        }
    }
    onDockedChanged: Qt.callLater(updateCorner)
    onWidthChanged: Qt.callLater(updateCorner)
    Component.onCompleted: Qt.callLater(updateCorner)
    Connections {
        target: group.parent
        function onXChanged() { Qt.callLater(group.updateCorner) }
        function onYChanged() { Qt.callLater(group.updateCorner) }
    }
    Binding {
        target: group.topEdge === Qt.LeftEdge && !group.frame?.transientParent ? group.frame : null
        property: "topLeftGroup"
        when: !!target
        value: group
    }
    Binding {
        target: group.topEdge === Qt.RightEdge && !group.frame?.transientParent ? group.frame : null
        property: "topRightGroup"
        when: !!target
        value: group
    }
    readonly property int headerInset: topEdge === Qt.LeftEdge || topEdge === Qt.RightEdge ? frame?.sideHeaderHeight ?? 0 : 0

    // Keep the compact header controls usable when the inspector is very narrow.
    readonly property int headerRailWidth: headerInset && topEdge === Qt.RightEdge && tabs.trailing
                                           && width >= 144 + tabs.width ? tabs.width : 0
    readonly property color dividerColor: Qt.alpha(colors.windowText, 0.1)

    DockTitle {
        id: titleBar
        alignHeader: group.topEdge === Qt.TopEdge && !!group.frame?.splitHeader
        x: 1
        y: 1 + group.headerInset
        width: Math.max(0, group.width - 2 - group.headerRailWidth)
    }
    DockTabs {
        id: tabs
        combinePreview: group.combined
        readonly property bool trailing: vertical && !names.includes("project_bin")
        x: trailing ? group.width - width - 1 : 1
        readonly property int railTop: group.headerRailWidth ? Math.round((group.headerInset - width) / 2) : titleBar.y + titleBar.height
        y: vertical ? railTop : group.height - height - 1
        width: vertical ? 38 : Math.max(0, group.width - 2)
        implicitHeight: vertical ? Math.max(0, group.height - railTop - 1) : 32
        vertical: count > 1 && (names.includes("project_bin") || names.includes("chat")
                               || names.includes("effect_stack") || names.includes("clip_properties"))
        function updatePanels() { names = editorShell.panelNames(group.groupCpp) }
        onCountChanged: Qt.callLater(updatePanels)
        Component.onCompleted: Qt.callLater(updatePanels)
        Connections {
            target: tabs.tabBarCpp?.dockWidgetModel ?? null
            function onRowsMoved() { Qt.callLater(tabs.updatePanels) }
            function onModelReset() { Qt.callLater(tabs.updatePanels) }
        }
    }
    Rectangle {
        visible: tabs.vertical
        x: tabs.trailing ? tabs.x : tabs.x + tabs.width - 1
        y: group.headerRailWidth || (group.headerInset && !tabs.trailing && !titleBar.height) ? 0 : tabs.y
        width: 1
        height: Math.max(0, group.height - y)
        color: group.dividerColor
    }
    Rectangle {
        visible: group.headerInset > 0
        x: tabs.vertical && !tabs.trailing ? tabs.x + tabs.width : 0
        y: group.headerInset
        width: Math.max(0, group.width - x - group.headerRailWidth)
        height: 1
        color: group.dividerColor
    }
    Item {
        id: stack
        clip: true
        anchors {
            top: titleBar.bottom
            left: tabs.vertical && !tabs.trailing ? tabs.right : parent.left
            leftMargin: tabs.vertical ? 0 : 1
            right: tabs.trailing ? tabs.left : parent.right
            rightMargin: 1
            bottom: tabs.vertical ? parent.bottom : tabs.top
            bottomMargin: tabs.vertical ? 1 : 0
        }
    }
}
