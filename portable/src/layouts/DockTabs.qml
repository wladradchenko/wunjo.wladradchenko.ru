// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import org.kde.kirigami as Kirigami
import "PanelIcons.js" as Panels
import Wunjo.Dock 1.0
import online.wunjo.make
import org.kde.ki18n

DockTabsBase {
    id: bar
    property var names: []
    property bool vertical: false
    property bool combinePreview: false
    readonly property real length: vertical ? height : width
    readonly property real extent: vertical ? strip.height : strip.width
    readonly property real available: Math.max(0, length - (hideButton.visible ? 30 : 0))
    readonly property bool overflow: extent > available
    readonly property int buttonSize: 24
    readonly property int arrowSize: overflow ? buttonSize : 0
    readonly property real page: Math.max(0, available - 2 * arrowSize)
    readonly property real limit: Math.max(0, extent - page)
    readonly property real offset: vertical ? viewport.contentY : viewport.contentX
    SystemPalette { id: colors }
    clip: true

    function getTabAtIndex(index) {
        return tabs.itemAt(index)
    }
    function getTabIndexAtPosition(globalPoint) {
        if (!viewport.contains(viewport.mapFromGlobal(globalPoint)))
            return -1
        const point = strip.mapFromGlobal(globalPoint)
        const item = strip.childAt(point.x, point.y)
        return item ? item.tabIndex : -1
    }
    function scrollTo(position) {
        const value = Math.max(0, Math.min(limit, position))
        viewport.contentX = vertical ? 0 : value
        viewport.contentY = vertical ? value : 0
    }
    function revealSelection() {
        const item = getTabAtIndex(currentTabIndex)
        if (!item || !item.visible) {
            scrollTo(offset)
            return
        }
        const start = vertical ? item.y : item.x
        const end = start + (vertical ? item.height : item.width)
        scrollTo(Math.min(start, Math.max(end - page, offset)))
    }
    Timer { id: reveal; interval: 0; onTriggered: bar.revealSelection() }
    onCurrentTabIndexChanged: reveal.restart()
    onPageChanged: reveal.restart()
    onExtentChanged: reveal.restart()
    Rectangle {
        anchors.fill: parent
        color: colors.window
    }
    Flickable {
        id: viewport
        objectName: "dockTabViewport"
        x: bar.vertical ? 0 : bar.arrowSize
        y: bar.vertical ? bar.arrowSize : 0
        width: bar.vertical ? bar.width : bar.page
        height: bar.vertical ? bar.page : bar.height
        clip: true
        contentWidth: strip.width
        contentHeight: strip.height
        boundsBehavior: Flickable.StopAtBounds
        // Drag gestures on the tab itself belong to KDDockWidgets.
        interactive: false
        Grid {
            id: strip
            columns: bar.vertical ? 1 : Math.max(1, tabs.count)
            Repeater {
                id: tabs
                model: bar.tabBarCpp ? bar.tabBarCpp.dockWidgetModel : null
                delegate: Item {
                    id: tab
                    required property int index
                    required property string title
                    readonly property int tabIndex: index
                    readonly property bool active: index === bar.currentTabIndex
                    visible: !bar.combinePreview || bar.names[index] !== "clipmonitor"
                    readonly property real length: Math.max(0, Math.min(190, bar.available - 2 * bar.buttonSize, Math.ceil(caption.implicitWidth) + 22))
                    width: bar.vertical ? bar.width : length
                    height: bar.vertical ? 38 : bar.height
                    Accessible.role: Accessible.PageTab
                    Accessible.name: title
                    Accessible.selected: active
                    HoverHandler { id: hover }
                    ToolTip.text: title
                    ToolTip.visible: hover.hovered && (bar.vertical || caption.truncated)
                    ToolTip.delay: 350
                    Rectangle {
                        anchors.fill: parent
                        anchors.margins: 3
                        radius: 7
                        color: tab.active ? Qt.alpha(colors.accent, 0.16)
                             : hover.hovered ? Qt.alpha(colors.windowText, 0.08) : "transparent"
                    }
                    Kirigami.Icon {
                        visible: bar.vertical
                        anchors.centerIn: parent
                        width: 18
                        height: 18
                        source: Panels.icon(bar.names[tab.index])
                        isMask: true
                        color: tab.active ? colors.accent : colors.windowText
                        opacity: tab.active || hover.hovered ? 1 : 0.78
                    }
                    Label {
                        id: caption
                        visible: !bar.vertical
                        anchors.centerIn: parent
                        width: Math.max(0, tab.length - 20)
                        text: bar.names[tab.index] === "motion_scenes" ? KI18n.i18n("Compositions")
                            : bar.names[tab.index] === "motion_files" ? KI18n.i18n("Files") : tab.title
                        textFormat: Text.PlainText
                        horizontalAlignment: Text.AlignHCenter
                        elide: Text.ElideRight
                        color: tab.active ? colors.accent : colors.windowText
                    }
                }
            }
        }
    }
    component ScrollButton: SettingsIconButton {
        required property bool forward
        readonly property real position: forward ? bar.available - bar.arrowSize : 0
        objectName: forward ? "scrollTabsForward" : "scrollTabsBack"
        visible: bar.overflow
        enabled: forward ? bar.offset < bar.limit : bar.offset > 0
        z: bar.mouseAreaZ + 1
        x: bar.vertical ? (bar.width - width) / 2 : position
        y: bar.vertical ? position : (bar.height - height) / 2
        implicitWidth: bar.buttonSize
        implicitHeight: bar.buttonSize
        symbolSize: 14
        symbol: bar.vertical ? (forward ? "go-down" : "go-up") : (forward ? "go-next" : "go-previous")
        label: forward ? KI18n.i18n("Scroll tabs forward") : KI18n.i18n("Scroll tabs back")
        onClicked: bar.scrollTo(bar.offset + (forward ? bar.page : -bar.page))
    }
    ScrollButton { forward: false }
    ScrollButton { forward: true }
    SettingsIconButton {
        id: hideButton
        objectName: "autoHideTabs"
        x: bar.width - width
        y: (bar.height - height) / 2
        z: bar.mouseAreaZ + 1
        visible: !bar.vertical && Window.window && !Window.window.transientParent
        implicitWidth: 28
        implicitHeight: 28
        symbolSize: 15
        symbol: "sidebar-expand-right"
        label: KI18n.i18n("Auto-hide current panel")
        onClicked: Qt.callLater(editorShell.toggleAutoHide, bar.groupCpp)
    }
    WheelHandler {
        target: null
        onWheel: event => {
            const delta = event.pixelDelta.x || event.pixelDelta.y || (event.angleDelta.x || event.angleDelta.y) / 2
            bar.scrollTo(bar.offset - delta)
            event.accepted = true
        }
    }
}
