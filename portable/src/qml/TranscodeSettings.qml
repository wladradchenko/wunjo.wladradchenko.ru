// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
SettingsScrollView {
    id: root
    required property var backend
    property string selected
    property bool adding: false
    property string message
    property var original: ({})
    readonly property string searchText: [descriptionLabel.text, extensionLabel.text, parametersLabel.text, audio.text,
                                          add.text, update.text, remove.text, ...backend.names].join("\n")
    readonly property bool edited: description.text !== original.description || extension.text !== original.extension
                                   || parameters.text !== original.parameters || audio.checked !== original.audio

    function select(name) {
        selected = name
        original = backend.profile(name)
        adding = false
        message = ""
        description.text = original.description
        extension.text = original.extension
        parameters.text = original.parameters
        audio.checked = original.audio
        profiles.currentIndex = backend.names.indexOf(name)
        profiles.positionViewAtIndex(profiles.currentIndex, ListView.Contain)
    }

    function save() {
        const name = adding ? newName.text.trim() : selected
        message = backend.saveProfile(name, parameters.text, extension.text, description.text, audio.checked, adding)
        if (!message)
            select(name)
    }

    Component.onCompleted: select(backend.names[0] ?? "")
    leftPadding: 16
    Rectangle {
        Layout.fillWidth: true
        Layout.preferredHeight: Math.max(120, root.height - (root.adding ? 346 : 300))
        color: root.palette.base
        radius: 4
        ListView {
            id: profiles
            anchors.fill: parent
            anchors.margins: 4
            clip: true
            model: root.backend.names
            enabled: !root.adding
            ScrollBar.vertical: ScrollBar { width: 10 }
            keyNavigationEnabled: true
            Keys.onReturnPressed: root.select(model[currentIndex])
            onCurrentIndexChanged: if (activeFocus && currentIndex >= 0 && model[currentIndex] !== root.selected) root.select(model[currentIndex])
            delegate: SettingsListItem {
                required property string modelData
                required property int index
                width: profiles.width - 14
                height: 28
                highlighted: ListView.isCurrentItem
                text: modelData
                onClicked: root.select(modelData)
                ToolTip.visible: hovered && ToolTip.text.length > 0
                ToolTip.delay: 600
                ToolTip.text: root.backend.profile(modelData).description
            }
        }
    }
    GridLayout {
        Layout.fillWidth: true
        columns: 2
        columnSpacing: 12
        rowSpacing: 7
        Label { visible: root.adding; text: KI18n.i18n("Name:") }
        SettingsField { id: newName; visible: root.adding; placeholderText: KI18n.i18n("Enter the name of this preset:") }
        Label { id: descriptionLabel; text: KI18n.i18n("Description:") }
        SettingsField { id: description; Accessible.name: descriptionLabel.text }
        Label { id: extensionLabel; text: KI18n.i18n("Extension:") }
        RowLayout {
            Layout.fillWidth: true
            SettingsField { id: extension; Layout.maximumWidth: 136; Accessible.name: extensionLabel.text }
            CheckBox { id: audio; text: KI18n.i18n("Audio only") }
        }
        Label { id: parametersLabel; text: KI18n.i18n("Parameters"); Layout.alignment: Qt.AlignTop; Layout.topMargin: 6 }
        ScrollView {
            Layout.fillWidth: true
            Layout.preferredHeight: 100
            clip: true
            contentWidth: availableWidth
            TextArea {
                id: parameters
                wrapMode: TextEdit.Wrap
                selectByMouse: true
                rightPadding: 16
                Accessible.name: parametersLabel.text
            }
        }
    }
    Label { Layout.fillWidth: true; visible: !!root.message; wrapMode: Text.WordWrap; text: root.message }
    RowLayout {
        Layout.fillWidth: true
        SettingsActionButton {
            id: add
            visible: !root.adding
            text: KI18n.i18n("Add Profile…")
            onClicked: {
                root.adding = true
                root.message = ""
                newName.clear()
                newName.forceActiveFocus()
            }
        }
        SettingsActionButton {
            id: update
            text: root.adding ? KI18n.i18n("Add Profile") : KI18n.i18n("Update Profile")
            enabled: extension.text.trim().length > 0 && (root.adding ? newName.text.trim().length > 0 : !!root.selected && root.edited)
            onClicked: root.save()
        }
        SettingsActionButton {
            visible: root.adding
            text: KI18n.i18n("Cancel")
            onClicked: root.select(root.selected)
        }
        SettingsActionButton {
            id: remove
            visible: !root.adding
            enabled: !!root.selected
            text: KI18n.i18n("Delete Profile")
            onClicked: {
                const name = root.selected
                const index = profiles.currentIndex
                confirm.ask(text, name, text, () => {
                    root.backend.remove(name)
                    root.select(root.backend.names[Math.min(index, profiles.count - 1)] ?? "")
                }, true)
            }
        }
    }
    SettingsConfirmation { id: confirm }
}
