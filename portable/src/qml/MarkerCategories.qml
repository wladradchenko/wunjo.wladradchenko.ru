// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import QtQuick.Dialogs as Dialogs
import org.kde.kirigami as Kirigami

Item {
    id: root
    implicitHeight: content.implicitHeight
    implicitWidth: content.implicitWidth
    required property var backend
    property int rows: 5
    SystemPalette { id: colors }

    function edit(category) {
        editor.categoryId = category?.id ?? -1
        editor.title = category ? KI18n.i18n("Edit Marker Category") : KI18n.i18n("Add category")
        editor.message = ""
        nameField.text = category?.name ?? KI18n.i18n("Category %1", backend.categories.length + 1)
        editor.tint = category?.color ?? "white"
        editor.open()
    }

    function remove(category) {
        if (!category.usage) {
            backend.remove(category.id, -1)
            return
        }
        deletion.category = category
        move.checked = true
        destination.currentIndex = 0
        deletion.open()
    }

    RowLayout {
        id: content
        anchors.fill: parent
        spacing: 10
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.preferredWidth: 450
            Layout.preferredHeight: root.rows * categories.rowHeight + 8
            color: colors.base
            radius: 4
            ListView {
                id: categories
                readonly property int rowHeight: Math.max(36, Math.ceil(metrics.height) + 14)
                FontMetrics { id: metrics }
                anchors.fill: parent
                anchors.margins: 4
                clip: true
                model: root.backend.categories
                readonly property var selected: model[currentIndex]
                ScrollBar.vertical: ScrollBar { width: 10 }
                Keys.onPressed: event => {
                    if (event.key === Qt.Key_F2 && selected && root.backend.editable) {
                        root.edit(selected)
                        event.accepted = true
                    }
                }
                delegate: ItemDelegate {
                    id: entry
                    required property var modelData
                    required property int index
                    width: categories.width - 14
                    height: categories.rowHeight
                    horizontalPadding: 10
                    verticalPadding: 0
                    highlighted: ListView.isCurrentItem
                    background: Rectangle {
                        radius: 4
                        color: entry.highlighted ? entry.palette.highlight : entry.palette.mid
                        opacity: entry.highlighted ? 0.46 : entry.hovered ? 0.22 : 0
                    }
                    text: modelData.name
                    onClicked: {
                        categories.currentIndex = index
                        categories.forceActiveFocus()
                    }
                    onDoubleClicked: if (root.backend.editable) root.edit(modelData)
                    contentItem: RowLayout {
                        Kirigami.Icon {
                            Layout.preferredWidth: 15
                            Layout.preferredHeight: 15
                            source: "tag"
                            isMask: true
                            color: entry.modelData.color
                        }
                        Label { text: entry.text; Layout.fillWidth: true; elide: Text.ElideRight }
                    }
                }
            }
        }
        ColumnLayout {
            Layout.maximumWidth: implicitWidth
            Layout.alignment: Qt.AlignTop
            Layout.topMargin: categories.anchors.topMargin + spacing / 2
            spacing: Math.max(0, categories.rowHeight - addButton.implicitHeight)
            enabled: root.backend.editable
            SettingsActionButton { id: addButton; Layout.fillWidth: true; text: KI18n.i18n("Add category"); onClicked: root.edit(null) }
            SettingsActionButton {
                Layout.fillWidth: true
                text: KI18n.i18n("Edit category")
                enabled: !!categories.selected
                onClicked: root.edit(categories.selected)
            }
            SettingsActionButton {
                Layout.fillWidth: true
                text: KI18n.i18n("Delete category")
                enabled: !!categories.selected && categories.count > 1
                onClicked: root.remove(categories.selected)
            }
        }
    }

    Dialogs.ColorDialog {
        id: picker
        options: Dialogs.ColorDialog.DontUseNativeDialog
        onAccepted: editor.tint = selectedColor
    }
    EditorDialog {
        id: deletion
        property var category
        title: KI18n.i18n("Delete Marker Category")
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(445, parent.width - 24)
        modal: true
        focus: true
        standardButtons: Dialog.Cancel | Dialog.Ok
        contentItem: ColumnLayout {
            RadioButton {
                id: move
                text: KI18n.i18n("Reassign the markers to :")
            }
            EditorComboBox {
                id: destination
                Layout.fillWidth: true
                textRole: "name"
                valueRole: "id"
                model: root.backend.categories.filter(item => item.id !== deletion.category?.id)
                enabled: move.checked
            }
            RadioButton { text: KI18n.i18n("Delete the %1 markers using this category", deletion.category?.usage ?? 0) }
        }
        onAccepted: root.backend.remove(category.id, move.checked ? destination.currentValue : -1)
    }
    EditorDialog {
        id: editor
        property int categoryId
        property color tint
        property string message
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(420, parent.width - 30)
        modal: true
        focus: true
        onOpened: {
            nameField.forceActiveFocus()
            nameField.selectAll()
        }
        function save() {
            message = root.backend.saveCategory(categoryId, nameField.text, tint)
            if (!message) {
                categories.currentIndex = categoryId < 0 ? categories.count - 1 : root.backend.categories.findIndex(row => row.id === categoryId)
                close()
            }
        }
        contentItem: ColumnLayout {
            RowLayout {
                Button {
                    implicitWidth: 48
                    implicitHeight: 32
                    contentItem: Rectangle { color: editor.tint; radius: 2 }
                    Accessible.name: KI18n.i18n("Color")
                    onClicked: { picker.selectedColor = editor.tint; picker.open() }
                }
                SettingsField { id: nameField; onAccepted: editor.save() }
            }
            Label { visible: !!editor.message; text: editor.message; Layout.fillWidth: true; wrapMode: Text.WordWrap }
        }
        footer: DialogButtonBox {
            standardButtons: Dialog.Cancel
            onRejected: editor.close()
            SettingsActionButton {
                text: KI18n.i18n("OK")
                enabled: nameField.text.trim().length > 0
                onClicked: editor.save()
            }
        }
    }
}
