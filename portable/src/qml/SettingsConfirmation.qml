/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
import QtQuick
import QtQuick.Controls

EditorDialog {
    id: confirmation
    property string prompt
    property string buttonText
    property var action
    property bool destructive: false
    parent: Overlay.overlay
    anchors.centerIn: parent
    width: Math.min(450, parent.width - 20)
    focus: true
    modal: true
    standardButtons: Dialog.Ok | Dialog.Cancel
    function ask(heading, message, caption, handler, remove = false) {
        title = heading
        prompt = message
        buttonText = caption
        action = handler
        destructive = remove
        open()
    }

    onOpened: {
        const acceptButton = standardButton(Dialog.Ok)
        acceptButton.text = buttonText
        acceptButton.icon.name = destructive ? "edit-delete" : "download"
        if (destructive)
            standardButton(Dialog.Cancel).forceActiveFocus()
    }
    onAccepted: action.call(undefined)
    contentItem: Label {
        text: confirmation.prompt
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
    }
}
