// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import org.kde.ki18n

ListView {
    id: list
    required property var host
    property var entries: []
    model: entries
    clip: true
    focus: true
    boundsBehavior: Flickable.StopAtBounds
    onCountChanged: if (count && currentIndex < 0) currentIndex = 0
    function activate(row) {
        if (row >= 0 && row < count)
            host.command("activate", entries[row].id)
    }
    Keys.onReturnPressed: activate(currentIndex)
    Keys.onEnterPressed: activate(currentIndex)
    ScrollBar.vertical: ScrollBar { id: scroll }
    Label {
        anchors.fill: parent
        anchors.margins: 10
        visible: list.count === 0
        verticalAlignment: Text.AlignVCenter
        horizontalAlignment: Text.AlignHCenter
        wrapMode: Text.Wrap
        text: KI18n.i18n("Add effects to your favorites to see them here.")
    }
    delegate: SettingsListItem {
        id: entry
        required property int index
        required property var modelData
        width: list.width - (scroll.visible ? scroll.width : 0)
        height: Math.max(27, implicitContentHeight + 8)
        text: modelData.name
        highlighted: ListView.isCurrentItem
        onClicked: list.currentIndex = index
        onDoubleClicked: list.activate(index)
        DragHandler { id: dragHandler; target: null }
        Drag.active: dragHandler.active
        Drag.dragType: Drag.Automatic
        Drag.supportedActions: Qt.CopyAction
        Drag.mimeData: ({ "wunjo/effect": modelData.id })
    }
}
