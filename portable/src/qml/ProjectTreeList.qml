// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami

Rectangle {
    id: tree

    // Each group owns its children. File paths can be strings, profiles carry a name and an id.
    required property var groups
    required property string label
    required property string emptyText
    property string selection: ""
    property string query: ""
    property bool expandAll: false
    property string leafIcon: ""
    property int rowHeight: 28
    property var expansion: ({})
    property var searchExpansion: ({})
    signal selected(string id)

    SystemPalette { id: colors }
    color: colors.base
    radius: 4
    border.color: list.activeFocus ? list.palette.link : colors.mid

    readonly property var rows: {
        const result = []
        const searching = query.length > 0
        const overrides = searching ? searchExpansion : expansion
        for (const group of groups) {
            const header = result.length
            const key = group.key ?? group.name
            const open = overrides[key] ?? (expandAll || searching)
            result.push({name: group.name, key: key, icon: group.icon ?? (open ? "folder-open" : "folder"), expanded: open})
            if (!open)
                continue
            for (let i = 0; i < group.items.length; ++i) {
                const item = group.items[i]
                result.push({name: item.name ?? item, id: item.id, icon: item.icon ?? leafIcon, excluded: item.excluded ?? false, parentIndex: header, last: i === group.items.length - 1})
            }
        }
        return result
    }
    readonly property int selectedIndex: selection ? rows.findIndex(row => row.id === selection) : -1

    function revealSelection() {
        if (!visible || !rows.length)
            return
        if (selection && selectedIndex < 0 && !query.length) {
            const group = groups.find(entry => entry.items.some(item => item.id === selection))
            if (group)
                expansion = Object.assign({}, expansion, { [group.key ?? group.name]: true })
        }
        list.forceLayout()
        list.currentIndex = Math.max(0, selectedIndex)
        if (selectedIndex < 0) {
            list.positionViewAtBeginning()
            return
        }
        // Show the folder name along with the selection whenever both fit.
        const parentIndex = rows[selectedIndex].parentIndex
        list.positionViewAtIndex(Math.max(0, parentIndex - 1), ListView.Beginning)
        list.positionViewAtIndex(selectedIndex, ListView.Contain)
    }

    function toggle(index) {
        const row = rows[index]
        const offset = Math.max(0, list.contentY - list.originY)
        const update = { [row.key]: !row.expanded }
        if (query.length)
            searchExpansion = Object.assign({}, searchExpansion, update)
        else
            expansion = Object.assign({}, expansion, update)
        list.forceLayout()
        list.currentIndex = index
        list.contentY = list.originY + Math.min(offset, Math.max(0, list.contentHeight - list.height))
        list.positionViewAtIndex(index, ListView.Contain)
    }

    function activate(index) {
        const row = rows[index]
        if (!row)
            return
        list.currentIndex = index
        if (row.expanded !== undefined)
            toggle(index)
        else if (row.id && !row.excluded)
            selected(row.id)
    }

    function move(step) {
        const index = list.currentIndex + step
        if (index < 0 || index >= rows.length)
            return
        list.currentIndex = index
        list.positionViewAtIndex(index, ListView.Contain)
        if (rows[index].id && !rows[index].excluded)
            selected(rows[index].id)
    }

    onQueryChanged: searchExpansion = ({})
    onGroupsChanged: Qt.callLater(tree.revealSelection)
    onVisibleChanged: if (visible) Qt.callLater(tree.revealSelection)
    onSelectionChanged: {
        // A click or arrow key has already positioned the cursor. Only scroll for external changes.
        if (selectedIndex < 0 || selectedIndex !== list.currentIndex)
            Qt.callLater(tree.revealSelection)
    }

    ListView {
        id: list
        anchors.fill: parent
        anchors.margins: 4
        anchors.rightMargin: 15
        clip: true
        activeFocusOnTab: true
        boundsBehavior: Flickable.StopAtBounds
        model: tree.rows
        Accessible.name: tree.label
        keyNavigationEnabled: false

        Keys.onDownPressed: tree.move(1)
        Keys.onUpPressed: tree.move(-1)
        Keys.onReturnPressed: tree.activate(currentIndex)
        Keys.onSpacePressed: tree.activate(currentIndex)
        Keys.onLeftPressed: {
            const row = tree.rows[currentIndex]
            if (row?.expanded)
                tree.toggle(currentIndex)
            else if (row?.parentIndex !== undefined)
                currentIndex = row.parentIndex
        }
        Keys.onRightPressed: {
            const row = tree.rows[currentIndex]
            if (row?.expanded === false)
                tree.toggle(currentIndex)
            else if (row?.expanded)
                tree.move(1)
        }

        delegate: ItemDelegate {
            id: entry
            required property var modelData
            required property int index
            readonly property bool header: modelData.expanded !== undefined
            readonly property bool focused: list.activeFocus && ListView.isCurrentItem
            width: list.width
            height: tree.rowHeight
            padding: 0
            leftPadding: 4
            rightPadding: 4
            text: modelData.name
            enabled: !modelData.excluded
            highlighted: enabled && !!modelData.id && tree.selection === modelData.id
            focusPolicy: Qt.NoFocus
            onClicked: {
                list.forceActiveFocus()
                tree.activate(index)
            }
            ToolTip.visible: hovered && title.truncated
            ToolTip.text: text
            background: Rectangle {
                radius: 4
                color: entry.highlighted ? colors.highlight : colors.mid
                opacity: entry.highlighted ? 0.46 : entry.focused || entry.hovered ? 0.28 : 0
            }
            contentItem: RowLayout {
                spacing: 6
                Kirigami.Icon {
                    visible: entry.header
                    Layout.preferredWidth: 14
                    Layout.preferredHeight: 14
                    source: entry.modelData.expanded ? "go-down" : "go-next"
                    isMask: true
                    color: title.color
                }
                Item {
                    visible: !entry.header
                    Layout.preferredWidth: 42
                    Layout.fillHeight: true
                    opacity: 0.4
                    Rectangle {
                        x: 27
                        width: 1
                        height: entry.modelData.last ? Math.floor(parent.height / 2) + 1 : parent.height
                        color: colors.text
                    }
                    Rectangle {
                        x: 28
                        y: Math.floor(parent.height / 2)
                        width: parent.width - x
                        height: 1
                        color: colors.text
                    }
                }
                Kirigami.Icon {
                    visible: !!entry.modelData.icon
                    Layout.preferredWidth: 16
                    Layout.preferredHeight: 16
                    source: entry.modelData.icon
                    isMask: true
                    color: title.color
                }
                Label {
                    id: title
                    Layout.fillWidth: true
                    text: entry.text
                    textFormat: Text.PlainText
                    font.weight: entry.header ? Font.DemiBold : Font.Normal
                    elide: Text.ElideMiddle
                }
            }
        }

        ScrollBar.vertical: ScrollBar {
            parent: tree
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            anchors.margins: 2
            width: 10
        }
    }
    Label {
        anchors.centerIn: parent
        visible: !list.count
        text: tree.emptyText
    }
}
