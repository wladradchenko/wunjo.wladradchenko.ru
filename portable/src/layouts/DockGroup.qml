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
    readonly property int nonContentsHeight: titleBar.height + 2 + (tabs.vertical ? 0 : tabs.height)
    readonly property int tabBarHeight: tabs.vertical ? 0 : tabs.height
    anchors.fill: parent
    SystemPalette { id: colors }
    color: colors.window
    border.color: Qt.alpha(colors.windowText, 0.045)
    onGroupCppChanged: {
        if (groupCpp)
            groupCpp.setStackLayout(stack)
    }
    onNonContentsHeightChanged: groupCpp?.geometryUpdated()

    DockTitle {
        id: titleBar
        x: 1
        y: 1
        width: Math.max(0, group.width - 2)
    }
    DockTabs {
        id: tabs
        readonly property bool trailing: vertical && !names.includes("project_bin")
        x: trailing ? group.width - width - 1 : 1
        y: vertical ? titleBar.y + titleBar.height : group.height - height - 1
        width: vertical ? 38 : Math.max(0, group.width - 2)
        implicitHeight: vertical ? Math.max(0, group.height - titleBar.height - 2) : 32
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
