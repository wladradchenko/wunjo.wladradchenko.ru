/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

EditorDialog {
    id: confirmation
    property string prompt
    property string buttonText
    property var action
    property bool destructive: false
    property string actionIcon: destructive ? "edit-delete" : "download"
    readonly property color accent: destructive ? Kirigami.Theme.negativeTextColor : palette.highlight

    parent: Overlay.overlay
    anchors.centerIn: parent
    width: Math.min(432, Math.max(0, (parent?.width ?? 452) - 20))
    padding: width < 340 ? 14 : 20
    focus: true
    modal: true
    header: null
    footer: null
    background: Rectangle {
        radius: 12
        color: confirmation.palette.window
        border.color: Qt.alpha(confirmation.palette.windowText, 0.16)
    }
    function ask(heading, message, caption, handler, remove = false) {
        title = heading
        prompt = message
        buttonText = caption
        action = handler
        destructive = remove
        open()
    }

    onOpened: {
        body.contentY = 0
        if (destructive)
            cancelButton.forceActiveFocus()
        else
            acceptButton.forceActiveFocus()
    }
    onAccepted: action.call(undefined)

    contentItem: ColumnLayout {
        spacing: 14
        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            Rectangle {
                Layout.preferredWidth: 34
                Layout.preferredHeight: 34
                color: Qt.alpha(confirmation.accent, 0.15)
                radius: 9
                Kirigami.Icon {
                    anchors.centerIn: parent
                    width: 18
                    height: 18
                    source: confirmation.actionIcon
                    color: confirmation.accent
                    isMask: true
                }
            }
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: confirmation.title
                textFormat: Text.PlainText
                font.bold: true
                font.pixelSize: 16
                wrapMode: Text.Wrap
            }
        }
        Flickable {
            id: body
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(message.implicitHeight, (confirmation.parent?.height ?? 600) * 0.42)
            contentHeight: message.implicitHeight
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar { id: bar }
            Label {
                id: message
                width: Math.max(0, body.width - (bar.visible ? bar.width + 5 : 0))
                text: confirmation.prompt
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
                opacity: 0.85
            }
        }
        GridLayout {
            id: buttons
            Layout.topMargin: 4
            Layout.alignment: Qt.AlignRight
            columns: cancelButton.implicitWidth + acceptButton.implicitWidth + columnSpacing > confirmation.availableWidth ? 1 : 2
            columnSpacing: 8
            rowSpacing: 6
            SettingsActionButton {
                id: cancelButton
                Layout.preferredWidth: buttons.columns === 1 ? confirmation.availableWidth : implicitWidth
                Layout.minimumWidth: 0
                text: KI18n.i18n("Cancel")
                onClicked: confirmation.reject()
            }
            SettingsActionButton {
                id: acceptButton
                Layout.preferredWidth: buttons.columns === 1 ? confirmation.availableWidth : implicitWidth
                Layout.minimumWidth: 0
                highlighted: true
                palette.highlight: confirmation.accent
                palette.highlightedText: confirmation.destructive
                    ? (confirmation.accent.hslLightness > 0.58 ? "black" : "white") : confirmation.palette.highlightedText
                text: confirmation.buttonText
                onClicked: confirmation.accept()
            }
        }
    }
}
