/*
    SPDX-FileCopyrightText: 2024 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Window {
    id: editor
    palette: EditorPalette {}

    required property var backend
    property string selected: ""
    property string message: ""
    property bool adding: false
    readonly property var fields: backend.entries[selected] ?? []
    readonly property var labels: [
        KI18n.i18n("Relative path from clip to proxy"),
        KI18n.i18n("Proxy filename prefix"),
        KI18n.i18n("Proxy filename suffix"),
        KI18n.i18n("Relative path from proxy to clip"),
        KI18n.i18n("Original filename prefix"),
        KI18n.i18n("Original filename suffix")
    ]

    function syncSelection() {
        if (!backend.names.includes(selected))
            selected = backend.names[0] ?? ""
    }

    title: KI18n.i18n("Manage camcorder profiles")
    width: 640
    height: 430
    minimumWidth: 410
    minimumHeight: 340
    flags: Qt.Dialog
    color: colors.window

    Component.onCompleted: syncSelection()
    Connections {
        target: editor.backend
        function onNamesChanged() { editor.syncSelection() }
    }
    SystemPalette { id: colors }

    Shortcut { sequences: [StandardKey.Cancel]; onActivated: editor.close() }

    ColumnLayout {
        anchors.fill: parent
        spacing: 6

        SettingsScrollView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.leftMargin: 8
            Layout.rightMargin: 8
            Layout.topMargin: 7
            padding: 12

            RowLayout {
                Layout.fillWidth: true
                spacing: 6

                EditorComboBox {
                    Layout.fillWidth: true
                    Accessible.name: KI18n.i18n("Camcorder profile")
                    model: editor.backend.names
                    currentIndex: editor.backend.names.indexOf(editor.selected)
                    wheelEnabled: false
                    onActivated: editor.selected = currentText
                }
                SettingsActionButton {
                    text: KI18n.i18n("Add")
                    icon.name: "list-add"
                    onClicked: {
                        editor.adding = true
                        newName.clear()
                        newName.forceActiveFocus()
                        editor.message = ""
                    }
                }
                SettingsActionButton {
                    text: KI18n.i18n("Delete")
                    icon.name: "edit-delete"
                    enabled: editor.selected.length > 0
                    onClicked: {
                        const selected = editor.selected
                        confirmation.ask(KI18n.i18n("Delete camcorder profile?"), KI18n.i18n("Remove “%1” from the camcorder profiles?", selected),
                                         KI18n.i18n("Delete"), () => editor.backend.remove(selected), true)
                    }
                }
            }

            RowLayout {
                Layout.fillWidth: true
                visible: editor.adding
                spacing: 6

                TextField {
                    id: newName
                    Layout.fillWidth: true
                    placeholderText: KI18n.i18n("Profile name")
                    Accessible.name: placeholderText
                    selectByMouse: true
                    onAccepted: addNew.clicked()
                }
                SettingsActionButton {
                    id: addNew
                    text: KI18n.i18n("Create profile")
                    enabled: newName.text.trim().length > 0
                    onClicked: {
                        editor.message = editor.backend.add(newName.text, editor.selected)
                        if (!editor.message) {
                            editor.selected = newName.text.trim()
                            editor.adding = false
                        }
                    }
                }
            }

            GridLayout {
                Layout.fillWidth: true
                visible: editor.selected.length > 0
                columns: 2
                columnSpacing: 10
                rowSpacing: 5

                Repeater {
                    model: editor.labels
                    delegate: Label {
                        required property int index
                        required property string modelData
                        Layout.column: index < 3 ? 0 : 1
                        Layout.fillWidth: true
                        Layout.row: (index % 3) * 2
                        text: modelData
                        wrapMode: Text.WordWrap
                    }
                }
                Repeater {
                    model: editor.labels
                    delegate: TextField {
                        required property int index
                        required property string modelData
                        Layout.row: (index % 3) * 2 + 1
                        Layout.column: index < 3 ? 0 : 1
                        Layout.fillWidth: true
                        Accessible.name: modelData
                        selectByMouse: true
                        text: editor.fields[index] ?? ""
                        onTextEdited: editor.backend.setField(editor.selected, index, text)
                    }
                }
            }

            Label {
                Layout.fillWidth: true
                visible: editor.selected.length > 0
                wrapMode: Text.WordWrap
                text: KI18n.i18n("For several naming rules, separate the values in each field with semicolons.")
            }
            SettingsNotice {
                visible: text.length > 0
                warning: true
                text: editor.message || editor.backend.validationError
            }
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.leftMargin: 12
            Layout.rightMargin: 12
            Layout.bottomMargin: 12

            SettingsActionButton {
                text: KI18n.i18n("Restore profiles")
                icon.name: "view-refresh"
                onClicked: {
                    confirmation.ask(KI18n.i18n("Restore camcorder profiles?"),
                                     KI18n.i18n("Restoring the built-in profiles removes custom profiles when you save."),
                                     KI18n.i18n("Restore"), () => {
                                         editor.backend.restoreDefaults()
                                         editor.message = ""
                                     })
                }
            }
            Item { Layout.fillWidth: true }
            SettingsActionButton {
                text: KI18n.i18n("Cancel")
                onClicked: editor.close()
            }
            SettingsActionButton {
                text: KI18n.i18n("Save")
                icon.name: "document-save"
                enabled: !editor.backend.validationError.length
                onClicked: {
                    editor.message = editor.backend.save()
                    if (!editor.message)
                        editor.close()
                }
            }
        }
    }

    SettingsConfirmation { id: confirmation }
}
