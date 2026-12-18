// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import com.kdab.dockwidgets 2.0 as Dock

// KDDockWidgets owns the stack and drag handling. Reserve a left column for
// the Project Bin group and keep horizontal tabs in the other groups.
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
    border.color: colors.mid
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
        x: 1
        y: vertical ? titleBar.y + titleBar.height : group.height - height - 1
        width: vertical ? 30 : Math.max(0, group.width - 2)
        implicitHeight: vertical ? Math.max(0, group.height - titleBar.height - 2) : 32
        onCountChanged: vertical = count > 1 && editorShell.hasProjectBin(group.groupCpp)
    }
    Item {
        id: stack
        anchors {
            top: titleBar.bottom
            left: tabs.vertical ? tabs.right : parent.left
            leftMargin: tabs.vertical ? 0 : 1
            right: parent.right
            rightMargin: 1
            bottom: tabs.vertical ? parent.bottom : tabs.top
            bottomMargin: tabs.vertical ? 1 : 0
        }
    }
}
