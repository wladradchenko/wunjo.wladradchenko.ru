// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

import QtQuick.Dialogs as Dialogs
import org.kde.kirigami as Kirigami

ClipJobWindow {
    id: root
    title: KI18n.i18n("Configure Project Tags")
    submitText: KI18n.i18n("Save")
    property int nextKey: initial.tags.length + 1
    property int editing: -1
    property color shade: "#4986c3"
    property bool duplicate: false
    canSubmit: editing < 0
    ListModel { id: tags }

    Component.onCompleted: {
        for (const row of initial.tags) tags.append(row)
        list.currentIndex = tags.count ? 0 : -1
    }
    onSubmitted: {
        const rows = []
        for (let i = 0; i < tags.count; ++i) {
            const row = tags.get(i)
            rows.push({key: row.key, name: row.name, shade: row.shade})
        }
        backend.accept({tags: rows})
        close()
    }
    function edit(index: int) {
        if (index < 0 || editing >= 0) return
        editing = index
        const row = index < tags.count ? tags.get(index) : null
        name.text = row ? row.name : KI18n.i18n("New tag")
        shade = row ? row.shade : "#4986c3"
        checkColor()
        name.forceActiveFocus()
        name.selectAll()
    }
    function checkColor() {
        duplicate = false
        for (let i = 0; i < tags.count; ++i) {
            if (i !== editing && Qt.colorEqual(shade, tags.get(i).shade)) {
                duplicate = true
                return
            }
        }
    }
    function applyEdit() {
        if (!apply.enabled) return
        const row = {name: name.text.trim(), shade: shade.toString()}
        if (editing === tags.count) tags.append({key: nextKey++, name: row.name, shade: row.shade})
        else tags.set(editing, row)
        list.currentIndex = editing
        editing = -1
        list.forceActiveFocus()
    }
    function move(from: int, to: int) {
        if (from >= 0 && to >= 0 && to < tags.count && from !== to) {
            tags.move(from, to, 1)
            list.currentIndex = to
        }
    }
    ListView {
        id: list
        objectName: "tags"
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.preferredHeight: 234
        clip: true
        model: tags
        enabled: root.editing < 0
        focus: true
        Keys.onPressed: event => {
            if (event.key === Qt.Key_F2) {
                root.edit(currentIndex)
                event.accepted = true
            }
        }
        Keys.onDeletePressed: if (currentIndex >= 0) tags.remove(currentIndex)
        ScrollBar.vertical: ScrollBar { id: scroll }
        delegate: ItemDelegate {
            id: row
            required property int index
            required property string shade
            required property string name
            width: list.width - (scroll.visible ? scroll.width + 4 : 0)
            height: Math.max(34, label.implicitHeight + 10)
            leftPadding: 10
            rightPadding: 10
            highlighted: ListView.isCurrentItem
            Accessible.name: label.text
            onClicked: {
                list.currentIndex = index
                list.forceActiveFocus()
            }
            onDoubleClicked: root.edit(index)
            background: Rectangle {
                radius: 4
                color: Qt.alpha(row.highlighted ? row.palette.highlight : row.palette.text, row.highlighted ? 0.24 : row.hovered ? 0.08 : 0)
            }
            contentItem: RowLayout {
                spacing: 10
                Kirigami.Icon {
                    source: "tag"
                    isMask: true
                    color: row.shade
                    Layout.preferredWidth: 16
                    Layout.preferredHeight: 16
                }
                Label {
                    id: label
                    Layout.fillWidth: true
                    text: row.name || KI18n.i18n("Tag %1", row.index + 1)
                    elide: Text.ElideRight
                    textFormat: Text.PlainText
                }
            }
            DragHandler {
                id: drag
                target: null
                xAxis.enabled: false
                onActiveChanged: if (active) list.currentIndex = row.index
                onActiveTranslationChanged: if (active) {
                    const pos = row.mapToItem(list.contentItem, centroid.position)
                    root.move(row.index, list.indexAt(pos.x, pos.y))
                }
            }
        }
    }
    RowLayout {
        visible: root.editing < 0
        spacing: 2
        SettingsIconButton {
            objectName: "addTag"
            symbol: "tag-new"; label: KI18n.i18n("Add Tag")
            onClicked: root.edit(tags.count)
        }
        SettingsIconButton {
            symbol: "document-edit"; label: KI18n.i18n("Edit Tag")
            enabled: list.currentIndex >= 0
            onClicked: root.edit(list.currentIndex)
        }
        SettingsIconButton {
            symbol: "edit-delete"; label: KI18n.i18n("Delete")
            enabled: list.currentIndex >= 0
            onClicked: tags.remove(list.currentIndex)
        }
        SettingsIconButton {
            symbol: "go-up"; label: KI18n.i18n("Move Up")
            enabled: list.currentIndex > 0
            onClicked: root.move(list.currentIndex, list.currentIndex - 1)
        }
        SettingsIconButton {
            symbol: "go-down"; label: KI18n.i18n("Move Down")
            enabled: list.currentIndex >= 0 && list.currentIndex < tags.count - 1
            onClicked: root.move(list.currentIndex, list.currentIndex + 1)
        }
    }
    RowLayout {
        visible: root.editing >= 0
        ToolButton {
            implicitWidth: 32
            implicitHeight: 32
            Accessible.name: KI18n.i18n("Color")
            contentItem: Rectangle { radius: 4; color: root.shade; border.color: palette.mid }
            onClicked: {
                picker.selectedColor = root.shade
                picker.open()
            }
        }
        SettingsField {
            id: name
            objectName: "tagName"
            Accessible.name: KI18n.i18n("Name")
            Keys.onEscapePressed: root.editing = -1
            onAccepted: root.applyEdit()
        }
        SettingsActionButton {
            id: apply
            objectName: "applyTag"
            text: KI18n.i18n("OK")
            enabled: root.editing >= 0 && name.text.trim().length > 0 && !root.duplicate
            onClicked: root.applyEdit()
        }
        SettingsActionButton { text: KI18n.i18n("Cancel"); onClicked: root.editing = -1 }
    }
    SettingsNotice {
        visible: root.editing >= 0 && root.duplicate
        warning: true
        text: KI18n.i18n("This color is already used in another tag")
    }
    Dialogs.ColorDialog {
        id: picker
        onAccepted: {
            root.shade = selectedColor
            root.checkColor()
        }
    }
}
