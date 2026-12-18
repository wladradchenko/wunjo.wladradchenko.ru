// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

EditorDialog {
    id: editor

    required property var backend
    property string profileId
    property var draft: ({})
    property bool dirty: false
    property string message
    readonly property bool editable: profileId.length === 0 || !!draft.editable
    signal useAsDefault(string id)

    function openFor(id) {
        profileId = id
        draft = backend.profile(id)
        dirty = false
        message = ""
        open()
    }

    function change(key, value) {
        if (!editable || draft[key] === value)
            return
        const copy = Object.assign({}, draft)
        copy[key] = value
        draft = copy
        dirty = true
        message = ""
    }

    function saveProfile() {
        const result = backend.saveProfile(profileId, draft)
        if (!result.id) {
            message = result.error
            return false
        }
        profileId = result.id
        draft = backend.profile(profileId)
        dirty = false
        message = ""
        return true
    }

    function closeEditor() {
        if (!dirty) {
            close()
            return
        }
        confirmation.ask(KI18n.i18n("Discard profile changes?"), KI18n.i18n("Changes to this profile have not been saved."),
                         KI18n.i18n("Discard changes"), () => editor.close(), true)
    }

    title: KI18n.i18n("Manage project profile")
    modal: true
    focus: true
    closePolicy: Popup.NoAutoClose
    anchors.centerIn: parent
    width: Math.min(565, parent.width - 24)
    height: Math.min(490, parent.height - 20)
    header: Label {
        leftPadding: 12
        topPadding: 10
        bottomPadding: 10
        text: editor.title
        font.pointSize: editor.font.pointSize * 1.25
    }

    component NumberField: NumberInput {
        id: field
        required property string key
        from: 1
        to: 1000000
        editable: true
        live: true
        value: editor.draft[key] ?? 1
        enabled: editor.editable
        Layout.preferredWidth: 102
        onValueModified: editor.change(key, value)
    }

    footer: DialogButtonBox {
        SettingsActionButton {
            DialogButtonBox.buttonRole: DialogButtonBox.ActionRole
            text: KI18n.i18n("Use as default")
            enabled: editor.profileId.length > 0 && !editor.dirty
            onClicked: {
                editor.useAsDefault(editor.profileId)
                editor.close()
            }
        }
        SettingsActionButton {
            DialogButtonBox.buttonRole: DialogButtonBox.ActionRole
            text: KI18n.i18n("Save profile")
            icon.name: "document-save"
            enabled: editor.editable && editor.dirty
            onClicked: editor.saveProfile()
        }
        SettingsActionButton {
            DialogButtonBox.buttonRole: DialogButtonBox.ActionRole
            text: KI18n.i18n("Close")
            onClicked: editor.closeEditor()
        }
    }

    contentItem: SettingsScrollView {
        Keys.onEscapePressed: editor.closeEditor()
        padding: 5

        RowLayout {
            Layout.fillWidth: true
            SettingsActionButton {
                text: KI18n.i18n("Duplicate")
                icon.name: "list-add"
                enabled: editor.profileId.length > 0
                onClicked: {
                    editor.profileId = ""
                    editor.draft = Object.assign({}, editor.draft, {name: KI18n.i18n("%1 (copy)", editor.draft.name), inUse: false})
                    editor.dirty = true
                    editor.message = ""
                }
            }
            SettingsActionButton {
                text: KI18n.i18n("Delete")
                icon.name: "edit-delete"
                enabled: editor.profileId.length > 0 && editor.editable
                onClicked: {
                    const id = editor.profileId
                    confirmation.ask(KI18n.i18n("Delete project profile?"), KI18n.i18n("Delete the profile “%1”?", editor.draft.name),
                                     KI18n.i18n("Delete"), () => {
                                         editor.message = editor.backend.deleteProfile(id)
                                         if (!editor.message)
                                             editor.close()
                                     }, true)
                }
            }
            Item { Layout.fillWidth: true }
        }

        SettingsNotice {
            visible: !!editor.draft.inUse || editor.message.length > 0
            warning: true
            text: editor.message || KI18n.i18n("The profile of the current project cannot be edited while the project is open.")
        }

        SettingsNotice {
            visible: !!editor.draft.id && !editor.draft.progressive && !editor.backend.fieldOrderSupported
            warning: true
            text: KI18n.i18n("This build cannot change the field order of interlaced video.")
        }

        GridLayout {
            Layout.fillWidth: true
            columns: 2
            columnSpacing: 9
            rowSpacing: 6

            Label { text: KI18n.i18n("Profile name") }
            TextField {
                Layout.fillWidth: true
                enabled: editor.editable
                Accessible.name: KI18n.i18n("Profile name")
                text: editor.draft.name ?? ""
                selectByMouse: true
                onTextEdited: editor.change("name", text)
            }

            Label { text: KI18n.i18n("Frame size") }
            RowLayout {
                NumberField { key: "width"; from: 2; to: 16384; stepSize: 2; Accessible.name: KI18n.i18n("Frame width") }
                Label { text: "×" }
                NumberField { key: "height"; from: 2; to: 16384; stepSize: 2; Accessible.name: KI18n.i18n("Frame height") }
            }

            Label { text: KI18n.i18n("Frame rate") }
            RowLayout {
                NumberField { key: "frameNumerator"; Accessible.name: KI18n.i18n("Frame rate numerator") }
                Label { text: "/" }
                NumberField { key: "frameDenominator"; Accessible.name: KI18n.i18n("Frame rate denominator") }
            }

            Label { text: KI18n.i18n("Display aspect ratio") }
            RowLayout {
                NumberField { key: "displayNumerator"; to: 10000; Accessible.name: KI18n.i18n("Display aspect numerator") }
                Label { text: ":" }
                NumberField { key: "displayDenominator"; to: 10000; Accessible.name: KI18n.i18n("Display aspect denominator") }
            }

            Label { text: KI18n.i18n("Pixel aspect ratio") }
            Label {
                readonly property var details: editor.draft
                text: details.width && details.displayDenominator
                    ? (details.displayNumerator * details.height / (details.displayDenominator * details.width)).toLocaleString(Qt.locale(), "f", 3)
                    : ""
            }

            Label { text: KI18n.i18n("Scanning") }
            EditorComboBox {
                Layout.fillWidth: true
                enabled: editor.editable
                model: [KI18n.i18n("Interlaced"), KI18n.i18n("Progressive")]
                currentIndex: editor.draft.progressive ? 1 : 0
                Accessible.name: KI18n.i18n("Scanning")
                onActivated: editor.change("progressive", currentIndex === 1)
            }

            Label { text: KI18n.i18n("Field order"); visible: !editor.draft.progressive }
            EditorComboBox {
                Layout.fillWidth: true
                visible: !editor.draft.progressive
                enabled: editor.editable
                model: [KI18n.i18n("Top field first"), KI18n.i18n("Bottom field first")]
                currentIndex: editor.draft.bottomFirst ? 1 : 0
                Accessible.name: KI18n.i18n("Field order")
                onActivated: editor.change("bottomFirst", currentIndex === 1)
            }

            Label { text: KI18n.i18n("Color space") }
            EditorComboBox {
                Layout.fillWidth: true
                enabled: editor.editable
                textRole: "label"
                valueRole: "value"
                model: editor.backend.colorSpaces()
                currentValue: editor.draft.colorSpace ?? 709
                Accessible.name: KI18n.i18n("Color space")
                onActivated: editor.change("colorSpace", currentValue)
            }
        }
    }

    SettingsConfirmation { id: confirmation }
}
