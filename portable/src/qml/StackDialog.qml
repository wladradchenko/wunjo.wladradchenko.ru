// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

Window {
    id: dialog
    palette: EditorPalette {}
    property string initialName
    property string initialDescription
    property string nameLabel
    property string descriptionLabel
    property string message
    property string warning
    property string action
    property bool remember
    property bool submitted: false
    readonly property string entryName: nameField.text
    readonly property string entryDescription: description.text
    readonly property bool remembered: rememberBox.checked
    readonly property bool editing: nameLabel.length > 0
    flags: Qt.Dialog
    minimumWidth: 360
    width: 446
    minimumHeight: Math.min(Screen.desktopAvailableHeight - 80, Math.ceil(body.implicitHeight) + 32)
    height: minimumHeight
    color: palette.window
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: dialog.close() }
    ColumnLayout {
        id: body
        anchors.fill: parent
        anchors.margins: 16
        spacing: 8
        Label { visible: dialog.editing; text: dialog.nameLabel }
        TextField {
            id: nameField
            Layout.fillWidth: true
            Layout.preferredHeight: 32
            visible: dialog.editing
            focus: visible
            selectByMouse: true
            text: dialog.initialName
            Accessible.name: dialog.nameLabel
            onTextEdited: dialog.warning = ""
            onAccepted: if (accept.enabled) accept.click()
            Component.onCompleted: selectAll()
        }
        Label {
            Layout.fillWidth: true
            visible: dialog.warning.length > 0
            text: dialog.warning
            wrapMode: Text.Wrap
        }
        Label { visible: dialog.descriptionLabel.length > 0; text: dialog.descriptionLabel }
        ScrollView {
            visible: dialog.descriptionLabel.length > 0 || dialog.message.length > 0
            Layout.fillWidth: true
            Layout.fillHeight: true
            implicitHeight: dialog.editing ? 104 : Math.min(320, description.implicitHeight + 2)
            clip: true
            TextArea {
                id: description
                text: dialog.editing ? dialog.initialDescription : dialog.message
                readOnly: !dialog.editing
                textFormat: TextEdit.PlainText
                wrapMode: TextEdit.Wrap
                selectByMouse: true
                Accessible.name: dialog.descriptionLabel
                background: Rectangle {
                    radius: 4
                    color: dialog.editing ? dialog.palette.base : "transparent"
                    border.color: dialog.editing ? dialog.palette.mid : "transparent"
                }
            }
        }
        CheckBox { id: rememberBox; visible: dialog.remember; text: KI18n.i18n("Do not ask again") }
        RowLayout {
            Layout.fillWidth: true
            Layout.topMargin: 6
            Item { Layout.fillWidth: true }
            Wunjo.SettingsActionButton {
                text: dialog.action.length ? KI18n.i18n("Cancel") : KI18n.i18n("Close")
                icon.name: "dialog-cancel"
                onClicked: dialog.close()
            }
            Wunjo.SettingsActionButton {
                id: accept
                visible: dialog.action.length > 0
                enabled: !dialog.editing || (nameField.text.trim().length > 0 && !dialog.warning.length)
                text: dialog.action
                icon.name: "dialog-ok"
                onClicked: {
                    dialog.submitted = true
                    dialog.close()
                }
            }
        }
    }
}
