// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import Wunjo.Dock 1.0
import online.wunjo.make
import org.kde.ki18n

DockTabsBase {
    id: bar
    SystemPalette { id: colors }
    implicitHeight: 32
    clip: true
    function getTabAtIndex(index) {
        return tabs.itemAt(index)
    }
    function getTabIndexAtPosition(globalPoint) {
        const point = row.mapFromGlobal(globalPoint)
        const item = row.childAt(point.x, point.y)
        return item ? item.tabIndex : -1
    }
    function revealSelection() {
        const item = getTabAtIndex(currentTabIndex)
        if (!item) return
        const left = item.x + item.width - viewport.width
        viewport.contentX = Math.max(0, Math.min(item.x, Math.max(left, viewport.contentX)))
    }
    Timer { id: reveal; interval: 0; onTriggered: bar.revealSelection() }
    onCurrentTabIndexChanged: reveal.restart()
    onWidthChanged: reveal.restart()
    Rectangle {
        anchors.fill: parent
        color: colors.window
    }
    Flickable {
        id: viewport
        anchors.fill: parent
        anchors.rightMargin: hideButton.visible ? 31 : 0
        clip: true
        contentWidth: row.width
        boundsBehavior: Flickable.StopAtBounds
        interactive: false
        Row {
            id: row
            Repeater {
                id: tabs
                model: bar.tabBarCpp ? bar.tabBarCpp.dockWidgetModel : null
                delegate: Item {
                    id: tab
                    required property int index
                    required property string title
                    readonly property int tabIndex: index
                    readonly property bool active: index === bar.currentTabIndex
                    width: Math.min(190, caption.implicitWidth + 22)
                    height: bar.height
                    Accessible.role: Accessible.PageTab
                    Accessible.name: title
                    Accessible.selected: active
                    Label {
                        id: caption
                        anchors.centerIn: parent
                        width: parent.width - 20
                        text: tab.title
                        textFormat: Text.PlainText
                        horizontalAlignment: Text.AlignHCenter
                        elide: Text.ElideRight
                        opacity: tab.active ? 1 : 0.78
                    }
                    Rectangle {
                        visible: tab.active
                        anchors.bottom: parent.bottom
                        anchors.horizontalCenter: parent.horizontalCenter
                        width: parent.width - 18
                        height: 2
                        color: colors.highlight
                    }
                }
            }
        }
    }
    SettingsIconButton {
        id: hideButton
        objectName: "autoHideTabs"
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        z: bar.mouseAreaZ + 1
        visible: Window.window && !Window.window.transientParent
        implicitWidth: 28
        implicitHeight: 28
        symbolSize: 15
        symbol: "sidebar-expand-right"
        label: KI18n.i18n("Auto-hide current panel")
        onClicked: editorShell.toggleAutoHide(bar.groupCpp)
    }
    WheelHandler {
        target: null
        onWheel: event => {
            const limit = Math.max(0, row.width - viewport.width)
            viewport.contentX = Math.min(limit, Math.max(0, viewport.contentX - (event.angleDelta.x || event.angleDelta.y) / 2))
        }
    }
}
