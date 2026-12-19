// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    readonly property bool compact: width < 850
    property string resultMessage
    title: KI18n.i18n("Clip Problems")
    modality: Qt.ApplicationModal
    minimumWidth: 680
    minimumHeight: 460
    width: 982
    height: 465
    color: colors.window
    SystemPalette { id: colors }

    component ResourceAction: SettingsActionButton {
        Layout.fillWidth: true
        alignToStart: true
    }

    function search(proxies) {
        searchPicker.proxies = proxies
        searchPicker.currentFolder = backend.folder
        searchPicker.open()
    }
    function edit() {
        if (!backend.canEdit || backend.busy)
            return
        editor.resource = backend.editor()
        if (editor.isFont)
            fonts.currentIndex = fonts.find(editor.resource.font)
        else
            path.text = editor.resource.path
        editor.open()
    }
    function confirm() {
        if (backend.accept(recreate.checked))
            close()
    }

    Connections {
        target: root.backend
        function onSearchFinished(message) { root.resultMessage = message }
    }
    Shortcut {
        sequences: [StandardKey.Cancel]
        enabled: !editor.visible
        onActivated: root.close()
    }
    Shortcut {
        sequences: ["Return", "Enter"]
        enabled: !editor.visible && !abortButton.activeFocus && !okButton.activeFocus
        onActivated: {
            if (root.backend.hasRemote)
                root.close()
            else if (root.backend.canAccept)
                root.confirm()
        }
    }
    Dialogs.FolderDialog {
        id: searchPicker
        property bool proxies
        title: proxies ? KI18n.i18nc("@title:window", "Proxy Clips Folder") : KI18n.i18nc("@title:window", "Clips Folder")
        onAccepted: {
            root.resultMessage = ""
            root.backend.search(selectedFolder, proxies)
        }
    }
    Dialogs.FileDialog {
        id: filePicker
        title: KI18n.i18n("Enter new location for file")
        onAccepted: path.text = root.backend.localPath(selectedFile)
    }
    Dialogs.FolderDialog {
        id: folderPicker
        title: KI18n.i18n("Enter new location for folder")
        onAccepted: path.text = root.backend.localPath(selectedFolder)
    }
    EditorDialog {
        id: editor
        objectName: "replacement"
        anchors.centerIn: parent
        width: Math.min(root.width - 40, isFont ? 390 : 580)
        padding: 14
        modal: true
        property var resource: ({})
        readonly property bool isFont: resource.font !== undefined
        title: isFont ? KI18n.i18n("Title Font") : resource.slides ? folderPicker.title : filePicker.title
        onOpened: {
            if (isFont)
                fonts.forceActiveFocus()
            else {
                path.forceActiveFocus()
                path.selectAll()
            }
        }
        onAccepted: root.backend.replace(isFont ? fonts.currentText : path.text)
        contentItem: ColumnLayout {
            spacing: 12
            EditorComboBox {
                id: fonts
                implicitHeight: 32
                leftPadding: 8
                objectName: "fontFamily"
                visible: editor.isFont
                Layout.fillWidth: true
                model: editor.isFont ? Qt.fontFamilies() : []
                Accessible.name: editor.title
            }
            RowLayout {
                visible: !editor.isFont
                Layout.fillWidth: true
                SettingsField {
                    id: path
                    objectName: "replacementPath"
                    Accessible.name: editor.title
                    onAccepted: if (text.length) editor.accept()
                }
                SettingsIconButton {
                    symbol: "folder-open"
                    label: KI18n.i18n("Browse")
                    onClicked: {
                        const folderUrl = editor.resource.folder
                        if (editor.resource.slides) {
                            folderPicker.currentFolder = folderUrl
                            folderPicker.open()
                        } else {
                            filePicker.currentFolder = folderUrl
                            filePicker.open()
                        }
                    }
                }
            }
            RowLayout {
                Layout.alignment: Qt.AlignRight
                SettingsActionButton {
                    text: KI18n.i18n("OK")
                    enabled: editor.isFont ? fonts.currentIndex >= 0 : path.text.length > 0
                    onClicked: editor.accept()
                }
                SettingsActionButton {
                    text: KI18n.i18n("Cancel")
                    onClicked: editor.reject()
                }
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 9
        SettingsNotice {
            visible: root.backend.hasRemote
            showIcon: false
            accent: Kirigami.Theme.negativeTextColor
            text: KI18n.i18n("This project is trying to load sources from the internet. This can pose a security risk! Abort loading the project unless this is intentional and you fully trust the remote sources.")
        }
        GridLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            columns: root.compact ? 1 : 2
            columnSpacing: 12
            rowSpacing: 8
            MissingClipsTable {
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumWidth: 0
                Layout.minimumHeight: 76
                backend: root.backend
                onEditRequested: root.edit()
            }
            GridLayout {
                id: actions
                Layout.alignment: Qt.AlignTop
                Layout.fillWidth: root.compact
                columns: root.compact ? 4 : 1
                columnSpacing: 6
                rowSpacing: 5
                enabled: !root.backend.busy

                Label { text: KI18n.i18n("Selected Items:") }
                ResourceAction {
                    objectName: "manualSearch"
                    icon.name: "find-location"
                    text: KI18n.i18n("Search Manually")
                    enabled: root.backend.canEdit
                    onClicked: root.edit()
                }
                ResourceAction {
                    objectName: "removeSelected"
                    icon.name: "edit-delete"
                    text: KI18n.i18n("Remove")
                    enabled: root.backend.canRemove
                    onClicked: root.backend.removeSelected()
                }
                Item { visible: root.compact }
                Label {
                    Layout.topMargin: root.compact ? 0 : 12
                    text: KI18n.i18n("All Missing Items:")
                }
                ResourceAction {
                    objectName: "recursiveSearch"
                    icon.name: "tools-wizard"
                    text: KI18n.i18n("Search Recursively")
                    enabled: root.backend.canSearch
                    onClicked: root.search(false)
                }
                ResourceAction {
                    objectName: "usePlaceholders"
                    text: KI18n.i18n("Use Placeholders")
                    icon.name: "view-preview"
                    enabled: root.backend.canSearch
                    onClicked: root.backend.usePlaceholders()
                }
                ResourceAction {
                    objectName: "searchProxies"
                    text: KI18n.i18n("Search Proxies")
                    icon.name: "edit-find"
                    enabled: root.backend.hasProxies
                    onClicked: root.search(true)
                }
            }
        }
        RowLayout {
            visible: root.backend.busy
            Layout.fillWidth: true
            Label { text: KI18n.i18n("Recursive search: processing clips") }
            ProgressBar {
                Layout.fillWidth: true
                id: progress
                from: 0
                to: root.backend.selection.model.rowCount()
                value: root.backend.progress
            }
            Label { text: progress.value + " / " + progress.to }
        }
        SettingsNotice {
            visible: text.length > 0 && !root.backend.busy
            positive: true
            showIcon: false
            text: root.resultMessage
            actionText: KI18n.i18n("Close")
            onActionTriggered: root.resultMessage = ""
        }
        Label {
            Layout.fillWidth: true
            visible: text.length > 0 && !root.backend.hasRemote
            text: root.backend.summary
            wrapMode: Text.Wrap
        }
        RowLayout {
            Layout.fillWidth: true
            CheckBox {
                id: recreate
                objectName: "recreateProxies"
                text: KI18n.i18n("Recreate missing proxies")
                enabled: root.backend.canRecreate && !root.backend.busy
                visible: root.backend.hasProxies
            }
            Item { Layout.fillWidth: true }
            SettingsActionButton {
                id: okButton
                objectName: "confirm"
                enabled: root.backend.canAccept
                text: KI18n.i18n("OK")
                onClicked: root.confirm()
                Keys.onReturnPressed: root.confirm()
                Keys.onEnterPressed: root.confirm()
            }
            SettingsActionButton {
                id: abortButton
                objectName: "abort"
                focus: root.backend.hasRemote
                text: KI18n.i18n("Abort")
                onClicked: root.close()
                Keys.onReturnPressed: root.close()
                Keys.onEnterPressed: root.close()
            }
        }
    }
}
