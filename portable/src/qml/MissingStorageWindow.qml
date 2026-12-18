// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    title: KI18n.i18n("Project Storage Folder")
    modality: Qt.ApplicationModal
    minimumWidth: 480
    minimumHeight: content.implicitHeight + 28
    width: 600
    height: minimumHeight
    color: colors.window
    SystemPalette { id: colors }

    function chooseFolder() {
        if (backend.choose(path.text))
            close()
        else
            invalid.visible = true
    }
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: root.close() }
    Dialogs.FolderDialog {
        id: picker
        title: root.title
        currentFolder: root.backend.projectFolder
        onAccepted: path.text = root.backend.localPath(selectedFolder)
    }
    ColumnLayout {
        id: content
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10
        SettingsNotice {
            warning: true
            showIcon: false
            text: KI18n.i18n("The project's storage folder was not found.\n%1", root.backend.missingPath)
        }
        Label {
            Layout.fillWidth: true
            wrapMode: Text.Wrap
            text: KI18n.i18n("Choose an existing folder for the project files. If you cancel, the project folder will be used.")
        }
        RowLayout {
            Layout.fillWidth: true
            SettingsField {
                id: path
                objectName: "storagePath"
                Accessible.name: root.title
                text: root.backend.localPath(root.backend.projectFolder)
                focus: true
                onTextChanged: invalid.visible = false
                onAccepted: root.chooseFolder()
                rightPadding: clearPath.visible ? clearPath.width + 4 : 8
                SettingsIconButton {
                    id: clearPath
                    objectName: "clearStoragePath"
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    visible: path.text.length > 0
                    symbol: "dialog-close"
                    label: KI18n.i18n("Clear")
                    onClicked: { path.clear(); path.forceActiveFocus() }
                }
            }
            SettingsIconButton {
                symbol: "folder-open"
                label: KI18n.i18n("Browse")
                onClicked: picker.open()
            }
        }
        Label {
            id: invalid
            objectName: "storageError"
            Layout.fillWidth: true
            wrapMode: Text.Wrap
            visible: false
            text: KI18n.i18n("Enter the full path to an existing folder.")
        }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            SettingsActionButton {
                text: KI18n.i18n("OK")
                onClicked: root.chooseFolder()
            }
            SettingsActionButton {
                text: KI18n.i18n("Cancel")
                onClicked: root.close()
            }
        }
    }
}
