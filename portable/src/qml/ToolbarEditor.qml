// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Item {
    id: root
    required property var backend
    implicitWidth: content.implicitWidth
    implicitHeight: content.implicitHeight
    property bool dirty: false
    property var timeline: backend.toolbar("timelineToolBar", false)
    property var main: backend.toolbar("mainToolBar", false)
    readonly property var current: selector.currentIndex === 0 ? timeline : main
    readonly property var all: backend.commands().sort((a, b) => a.label.localeCompare(b.label))
    readonly property var byId: {
        const items = {Separator: {label: KI18n.i18n("Separator")}, Spacer: {label: KI18n.i18n("Expanding space")}}
        for (const item of all) items[item.id] = item
        return items
    }
    property var changes: ({})
    function save() {
        if (!dirty) return true
        if (!backend.saveBars(timeline, main, changes)) return false
        dirty = false
        return true
    }
    function update(items, index) {
        if (selector.currentIndex === 0) timeline = items
        else main = items
        dirty = true
        active.select(index)
    }
    function reset() {
        changes = ({})
        update(backend.toolbar(selector.currentIndex === 0 ? "timelineToolBar" : "mainToolBar", true), 0)
    }
    function caption(id) {
        const item = byId[id]
        return changes[id]?.iconText || item?.iconText || item?.label || id
    }
    function symbol(id) { return changes[id]?.icon || byId[id]?.icon || "" }
    function add() {
        if (!available.selected) return
        const items = current.slice()
        const pos = active.selected ? active.position + 1 : items.length
        items.splice(pos, 0, available.selected)
        active.filter.clear()
        update(items, pos)
    }
    function remove() {
        if (!active.selected) return
        const items = current.slice()
        const pos = active.position
        items.splice(pos, 1)
        update(items, Math.min(pos, items.length - 1))
    }
    function move(delta) {
        const items = current.slice()
        const pos = active.position
        if (pos < 0 || pos + delta < 0 || pos + delta >= items.length) return
        items.splice(pos + delta, 0, items.splice(pos, 1)[0])
        update(items, pos + delta)
    }
    component CommandList: ColumnLayout {
        id: column
        required property bool currentList
        required property var items
        readonly property var selection: list.model[list.currentIndex]
        readonly property string selected: selection?.id ?? ""
        readonly property int position: selection?.position ?? -1
        property alias filter: search
        Layout.fillWidth: true
        Layout.preferredWidth: 1
        Layout.minimumWidth: 150
        Layout.fillHeight: true
        spacing: 7
        function select(index) {
            list.currentIndex = index
            if (index >= 0) list.positionViewAtIndex(index, ListView.Contain)
        }
        Label { text: column.currentList ? KI18n.i18n("Current actions") : KI18n.i18n("Available actions"); font.bold: true }
        SettingsField {
            id: search
            objectName: column.currentList ? "currentFilter" : "availableFilter"
            placeholderText: KI18n.i18n("Filter…")
            Keys.onDownPressed: { list.forceActiveFocus(); list.currentIndex = 0 }
        }
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            radius: 5
            color: palette.base
            border.color: palette.mid
            ListView {
                id: list
                objectName: column.currentList ? "currentActions" : "availableActions"
                anchors.fill: parent
                anchors.margins: 4
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                ScrollBar.vertical: ScrollBar {}
                model: {
                    const query = search.text.trim().toLocaleLowerCase()
                    return column.items.map((id, position) => ({id, position}))
                        .filter(row => !query || root.caption(row.id).toLocaleLowerCase().includes(query))
                }
                Keys.onReturnPressed: column.currentList ? root.remove() : root.add()
                Keys.onDeletePressed: if (column.currentList) root.remove()
                delegate: ItemDelegate {
                    id: line
                    required property int index
                    required property var modelData
                    readonly property string key: modelData.id
                    readonly property bool chosen: ListView.isCurrentItem
                    width: list.width - 12
                    height: Math.max(32, implicitContentHeight + 8)
                    horizontalPadding: 9
                    verticalPadding: 4
                    onClicked: { list.currentIndex = index; list.forceActiveFocus() }
                    onDoubleClicked: column.currentList ? root.remove() : root.add()
                    background: Rectangle {
                        radius: 4
                        color: line.chosen ? Qt.alpha(line.palette.highlight, 0.28)
                            : line.hovered ? Qt.alpha(line.palette.text, 0.08) : "transparent"
                    }
                    contentItem: RowLayout {
                        spacing: 9
                        Item {
                            Layout.preferredWidth: 16
                            Layout.preferredHeight: 16
                            Kirigami.Icon {
                                anchors.fill: parent
                                isMask: true
                                color: line.palette.text
                                source: root.symbol(line.key)
                            }
                            Rectangle {
                                anchors.centerIn: parent
                                height: 1
                                width: 16
                                color: line.palette.text
                                opacity: 0.6
                                visible: line.key === "Separator"
                            }
                        }
                        Label {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            text: root.caption(line.key)
                            elide: Text.ElideRight
                            color: line.palette.text
                            opacity: line.key === "Separator" || line.key === "Spacer" ? 0.65 : 1
                            ToolTip.visible: truncated && line.hovered
                            ToolTip.text: text
                        }
                    }
                }
                Label { anchors.centerIn: parent; visible: list.count === 0; text: KI18n.i18n("No actions") }
            }
        }
    }
    ColumnLayout {
        id: content
        anchors.fill: parent
        spacing: 10
        RowLayout {
            spacing: 10
            Label { text: KI18n.i18n("Toolbar") }
            EditorComboBox {
                id: selector
                objectName: "toolbarSelector"
                Layout.fillWidth: true
                Layout.preferredHeight: 32
                model: [KI18n.i18n("Timeline Toolbar"), KI18n.i18n("Main Toolbar")]
                onActivated: { active.filter.clear(); available.filter.clear(); active.select(0) }
            }
        }
        RowLayout {
            spacing: 10
            Layout.fillHeight: true
            Layout.fillWidth: true
            CommandList {
                id: available
                currentList: false
                items: {
                    const used = new Set(root.current)
                    return ["Separator", "Spacer", ...root.all.filter(x => !used.has(x.id)).map(x => x.id)]
                }
            }
            ColumnLayout {
                spacing: 5
                SettingsIconButton {
                    objectName: "addAction"
                    label: KI18n.i18n("Add action")
                    symbol: "go-next"
                    enabled: !!available.selected
                    onClicked: root.add()
                }
                SettingsIconButton {
                    objectName: "removeAction"
                    label: KI18n.i18n("Remove action")
                    symbol: "go-previous"
                    enabled: !!active.selected
                    onClicked: root.remove()
                }
                Item { implicitHeight: 8 }
                SettingsIconButton {
                    objectName: "moveUp"
                    label: KI18n.i18n("Move up")
                    symbol: "go-up"
                    enabled: active.position > 0 && !active.filter.text
                    onClicked: root.move(-1)
                }
                SettingsIconButton {
                    objectName: "moveDown"
                    label: KI18n.i18n("Move down")
                    symbol: "go-down"
                    enabled: active.position >= 0 && active.position < root.current.length - 1 && !active.filter.text
                    onClicked: root.move(1)
                }
            }
            CommandList { id: active; currentList: true; items: root.current }
        }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            enabled: !!root.byId[active.selected]?.id
            SettingsActionButton { text: KI18n.i18n("Change Icon…"); onClicked: icons.open() }
            SettingsActionButton { text: KI18n.i18n("Change Text…"); onClicked: { titleField.text = root.caption(active.selected); rename.open() } }
        }
    }
    function customize(name, value) {
        const result = Object.assign({}, changes)
        const properties = Object.assign({}, result[active.selected])
        properties[name] = value
        result[active.selected] = properties
        changes = result
        dirty = true
    }
    EditorDialog {
        id: rename
        anchors.centerIn: parent
        modal: true
        title: KI18n.i18n("Change Text")
        width: 350
        standardButtons: Dialog.Ok | Dialog.Cancel
        contentItem: SettingsField { id: titleField }
        onOpened: { titleField.forceActiveFocus(); titleField.selectAll() }
        onAccepted: if (titleField.text.trim()) root.customize("iconText", titleField.text.trim())
    }
    EditorPopup {
        id: icons
        anchors.centerIn: parent
        modal: true
        focus: true
        width: 404
        height: Math.min(360, root.height)
        padding: 12
        onOpened: { iconFilter.clear(); iconFilter.forceActiveFocus() }
        ColumnLayout {
            anchors.fill: parent
            SettingsField { id: iconFilter; placeholderText: KI18n.i18n("Search icons…") }
            GridView {
                id: grid
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                cellWidth: 36
                cellHeight: 36
                ScrollBar.vertical: ScrollBar {}
                model: icons.visible ? root.backend.icons().filter(name => name.includes(iconFilter.text.toLowerCase())) : []
                delegate: SettingsIconButton {
                    required property string modelData
                    label: modelData
                    symbol: modelData
                    onClicked: { root.customize("icon", modelData); icons.close() }
                }
            }
        }
    }
}
