// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import org.kde.ki18n

RowLayout {
    id: root
    required property var backend
    required property string label
    property alias text: field.text
    property bool folder: false
    property bool save: false
    signal edited(string path)
    Layout.fillWidth: true
    Layout.minimumWidth: 120
    spacing: 4

    SettingsField {
        id: field
        objectName: root.objectName + "Input"
        Accessible.name: root.label
        onTextEdited: root.edited(text)
        onAccepted: focus = false
    }
    SettingsIconButton {
        symbol: "folder-open"
        label: root.label
        onClicked: {
            const folderUrl = root.backend.directory(field.text)
            if (root.folder) {
                directoryPicker.currentFolder = folderUrl
                directoryPicker.open()
            } else {
                filePicker.currentFolder = folderUrl
                if (root.save && field.text)
                    filePicker.selectedFile = root.backend.fileUrl(field.text)
                filePicker.open()
            }
        }
    }
    Dialogs.FolderDialog {
        id: directoryPicker
        title: root.label
        onAccepted: root.edited(root.backend.localPath(selectedFolder))
    }
    Dialogs.FileDialog {
        id: filePicker
        title: root.label
        fileMode: root.save ? Dialogs.FileDialog.SaveFile : Dialogs.FileDialog.OpenFile
        options: Dialogs.FileDialog.DontConfirmOverwrite
        onAccepted: root.edited(root.backend.localPath(selectedFile))
    }
}
