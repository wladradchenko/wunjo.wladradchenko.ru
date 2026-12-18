// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

EditorDialog {
    id: manager

    required property var backend
    property int category: 2
    property var entries: []
    property int selected: -1
    property string message
    readonly property var current: entries[selected] ?? ({})

    function reload(name = "") {
        entries = backend.encodingProfiles(category)
        const index = entries.findIndex(entry => entry.name === name)
        selected = index >= 0 ? index : entries.length > 0 ? 0 : -1
    }

    function openFor(initialCategory) {
        category = initialCategory
        message = ""
        reload()
        open()
    }

    function edit(addNew) {
        const selectedProfile = current
        editor.original = addNew ? "" : selectedProfile.name
        nameField.text = editor.original
        paramsField.text = selectedProfile.params ?? ""
        extensionField.text = selectedProfile.extension ?? ""
        editor.message = ""
        editor.unknown = []
        editor.open()
    }

    modal: true
    focus: true
    anchors.centerIn: parent
    width: Math.min(595, parent.width - 24)
    height: Math.min(480, parent.height - 20)
    title: KI18n.i18n("Manage Encoding Profiles")
    standardButtons: Dialog.Close

    contentItem: ColumnLayout {
        spacing: 7

        EditorComboBox {
            Layout.fillWidth: true
            Accessible.name: KI18n.i18n("Profile category")
            model: [KI18n.i18n("Proxy Clips"), KI18n.i18n("Proxy Clips With Alpha"), KI18n.i18n("Timeline Preview"),
                    KI18n.i18n("Video4Linux Capture"), KI18n.i18n("Screen Capture"), KI18n.i18n("Decklink Capture")]
            currentIndex: manager.category
            wheelEnabled: false
            onActivated: {
                manager.category = currentIndex
                manager.message = ""
                manager.reload()
            }
        }

        ListView {
            id: profiles
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            model: manager.entries
            currentIndex: manager.selected
            boundsBehavior: Flickable.StopAtBounds
            keyNavigationEnabled: true
            activeFocusOnTab: true

            delegate: SettingsListItem {
                required property var modelData
                required property int index
                width: profiles.width - 13
                text: modelData.name
                highlighted: manager.selected === index
                onClicked: manager.selected = index
            }
            Keys.onReturnPressed: manager.selected = currentIndex
            ScrollBar.vertical: ScrollBar { width: 10 }
            Label {
                anchors.centerIn: parent
                visible: profiles.count === 0
                text: KI18n.i18n("No encoding profiles in this category")
            }
        }

        Label {
            visible: !!manager.current.params
            Layout.fillWidth: true
            text: manager.current.params ?? ""
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
            maximumLineCount: 3
            elide: Text.ElideRight
        }

        SettingsNotice {
            visible: manager.message.length > 0
            text: manager.message
            warning: true
        }

        RowLayout {
            Layout.fillWidth: true

            SettingsActionButton {
                text: KI18n.i18n("Add")
                icon.name: "list-add"
                onClicked: manager.edit(true)
            }
            SettingsActionButton {
                text: KI18n.i18n("Edit")
                icon.name: "document-edit"
                enabled: manager.selected >= 0
                onClicked: manager.edit(false)
            }
            SettingsActionButton {
                text: KI18n.i18n("Delete")
                icon.name: "edit-delete"
                enabled: manager.selected >= 0
                onClicked: {
                    const name = manager.current.name
                    confirmation.ask(KI18n.i18n("Delete encoding profile?"), KI18n.i18n("Delete the profile “%1”?", name),
                                     KI18n.i18n("Delete"), () => {
                                         manager.message = manager.backend.deleteEncodingProfile(manager.category, name)
                                         manager.reload()
                                     }, true)
                }
            }
        }
    }

    SettingsConfirmation { id: confirmation }

    EditorDialog {
        id: editor
        property string original
        property string message
        property var unknown: []

        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(490, parent.width - 24)
        height: Math.min(395, parent.height - 20)
        modal: true
        focus: true
        title: original ? KI18n.i18n("Edit encoding profile") : KI18n.i18n("Add encoding profile")
        onOpened: nameField.forceActiveFocus()

        footer: DialogButtonBox {
            SettingsActionButton {
                DialogButtonBox.buttonRole: DialogButtonBox.RejectRole
                text: KI18n.i18n("Cancel")
                onClicked: editor.reject()
            }
            SettingsActionButton {
                DialogButtonBox.buttonRole: DialogButtonBox.ActionRole
                text: KI18n.i18n("Save")
                enabled: nameField.text.trim().length > 0 && paramsField.text.trim().length > 0 && extensionField.text.trim().length > 0
                onClicked: {
                    const result = manager.backend.saveEncodingProfile(manager.category, editor.original, nameField.text, paramsField.text,
                                                                        extensionField.text)
                    if (result.error) {
                        editor.message = result.error
                        editor.unknown = result.unknown ?? []
                        return
                    }
                    manager.reload(nameField.text.trim())
                    manager.message = ""
                    editor.accept()
                }
            }
        }

        contentItem: SettingsScrollView {
            padding: 6
            GridLayout {
                Layout.fillWidth: true
                columns: 2
                columnSpacing: 12
                rowSpacing: 8

                Label { text: KI18n.i18n("Profile name") }
                TextField {
                    id: nameField
                    Layout.fillWidth: true
                    Accessible.name: KI18n.i18n("Profile name")
                    selectByMouse: true
                }

                Label {
                    Layout.alignment: Qt.AlignTop
                    Layout.topMargin: 6
                    text: KI18n.i18n("Encoding parameters")
                }
                ScrollView {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 92
                    TextArea {
                        id: paramsField
                        Accessible.name: KI18n.i18n("Encoding parameters")
                        selectByMouse: true
                        wrapMode: TextEdit.Wrap
                        onTextChanged: {
                            editor.unknown = []
                            editor.message = ""
                        }
                    }
                }

                Label { text: KI18n.i18n("File extension") }
                TextField {
                    id: extensionField
                    Layout.fillWidth: true
                    Accessible.name: KI18n.i18n("File extension")
                    selectByMouse: true
                }
            }
            SettingsNotice {
                visible: editor.message.length > 0
                warning: true
                text: editor.unknown.length > 0 ? editor.message + "\n" + editor.unknown.join(", ") : editor.message
                actionIcon: "dialog-ok"
                actionText: editor.unknown.length > 0 ? KI18n.i18n("Allow parameters") : ""
                onActionTriggered: {
                    manager.backend.allowProxyParameters(editor.unknown)
                    editor.unknown = []
                    editor.message = ""
                }
            }
        }
    }
}
