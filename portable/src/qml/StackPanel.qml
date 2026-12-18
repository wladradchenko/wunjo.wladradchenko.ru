// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import org.kde.ki18n
import online.wunjo.make as Wunjo

Item {
    id: panel
    property var effectList
    required property var host
    required property var toolbar
    required property var transition
    required property var mix
    required property var stack
    required property var masks
    required property var pluginSets
    readonly property var current: masks?.shown ? masks : pluginSets?.shown ? pluginSets
                                   : transition?.shown ? transition : mix?.shown ? mix : stack
    onCurrentChanged: if (viewport) viewport.contentY = 0

    Wunjo.StackSlot {
        id: bar
        width: parent.width
        controller: panel.toolbar
    }
    Flickable {
        id: viewport
        anchors { top: bar.bottom; bottom: parent.bottom; left: parent.left; right: parent.right }
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        flickableDirection: Flickable.VerticalFlick
        contentWidth: width
        contentHeight: body.height
        ScrollBar.vertical: ScrollBar {
            id: scroll
            policy: viewport.contentHeight > viewport.height ? ScrollBar.AlwaysOn : ScrollBar.AlwaysOff
            width: 10
        }
        function scrollTo(y) {
            contentY = Math.max(0, Math.min(y, contentHeight - height))
        }
        onContentHeightChanged: if (!moving && contentY + height > contentHeight) scrollTo(contentY)
        Wunjo.StackSlot {
            id: body
            controller: panel.current
            color: panel.transition?.shown || panel.mix?.shown ? palette.base : "transparent"
            width: Math.max(0, viewport.width - (scroll.policy === ScrollBar.AlwaysOn ? scroll.width + 4 : 0))
            height: panel.masks?.shown || panel.pluginSets?.shown ? Math.max(viewport.height, implicitHeight) : implicitHeight
            focus: true
        }
        Connections {
            target: panel.stack?.item ?? null
            function onReveal(top, bottom) {
                if (panel.current !== panel.stack)
                    return
                if (top < viewport.contentY || bottom - top > viewport.height)
                    viewport.scrollTo(top)
                else if (bottom > viewport.contentY + viewport.height)
                    viewport.scrollTo(bottom - viewport.height)
            }
        }
    }

    Binding {
        target: panel.stack?.item ?? null
        property: "effectList"
        when: !!target
        value: panel.effectList
    }
    Wunjo.PanelHint {
        visible: !panel.current?.shown
        symbol: "view-filter"
        message: KI18n.i18n("Select a clip or track on the timeline to see its effects.")
    }

    DropArea {
        id: dropArea
        anchors.fill: viewport
        enabled: !!panel.stack?.shown
        keys: ["wunjo/effect"]
        readonly property var target: containsDrag ? panel.stack.item.targetAt(drag.y + viewport.contentY) : null
        readonly property int fromRow: panel.stack?.item?.draggedRow ?? -1
        readonly property bool canDrop: !!target && (fromRow < 0 || (target.row !== fromRow && target.row !== fromRow + 1))
        onDropped: drop => {
            if (canDrop) {
                panel.stack.command("drop", {row: target.row, effect: drop.getDataAsString("wunjo/effect")})
                drop.accept(fromRow < 0 ? Qt.CopyAction : Qt.MoveAction)
            }
        }
        Timer {
            interval: 45
            repeat: true
            running: dropArea.containsDrag && (dropArea.drag.y < 20 || dropArea.drag.y > dropArea.height - 20)
            onTriggered: viewport.scrollTo(viewport.contentY + (dropArea.drag.y < 20 ? -10 : 10))
        }
        Rectangle {
            visible: dropArea.canDrop
            y: Math.max(0, Math.min(dropArea.height - height, (dropArea.target?.y ?? 0) - viewport.contentY))
            width: body.width
            height: 2
            color: panel.palette.highlight
        }
    }
}
