// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Templates as T
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import org.kde.ki18n

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    readonly property bool extracting: backend.extracting
    readonly property bool busy: backend.busy
    property bool closeWhenStopped: false
    title: extracting ? KI18n.i18n("Open Archived Project") : KI18n.i18n("Archive Project")
    modality: Qt.ApplicationModal
    minimumWidth: 520
    minimumHeight: extracting ? Math.max(148, body.implicitHeight + 28) : 440
    width: extracting ? 580 : 700
    height: extracting ? minimumHeight : 560
    color: colors.window
    SystemPalette { id: colors }

    onClosing: event => {
        if (busy) {
            event.accepted = false
            askStop(true)
        }
    }
    Shortcut {
        sequences: [StandardKey.Cancel]
        enabled: !confirm.visible && !picker.visible
        onActivated: root.close()
    }

    function askStop(closeAfter) {
        const caption = extracting ? KI18n.i18n("Stop Extracting") : KI18n.i18n("Stop Archiving")
        const prompt = extracting ? KI18n.i18n("Extraction in progress, do you want to stop it?")
                                  : KI18n.i18n("Archiving in progress, do you want to stop it?")
        confirm.ask(caption, prompt, caption, "process-stop", () => {
            root.closeWhenStopped = closeAfter
            root.backend.cancel()
        })
    }

    Connections {
        target: root.backend
        function onOverwriteRequested(message) {
            confirm.ask(KI18n.i18n("Overwrite files"), message, KI18n.i18n("Overwrite"), "document-save", () => root.backend.confirmOverwrite())
        }
        function onChanged() {
            if (!root.busy) {
                if (confirm.visible)
                    confirm.close()
                if (root.closeWhenStopped)
                    root.close()
            }
        }
        function onExtracted(project) { root.close() }
    }

    Dialogs.FolderDialog {
        id: picker
        onAccepted: root.backend.chooseFolder(selectedFolder)
    }

    ColumnLayout {
        id: body
        anchors.fill: parent
        anchors.margins: 14
        spacing: 9
        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            enabled: !root.busy && !root.backend.opening
            Label { id: location; text: root.extracting ? KI18n.i18n("Extract to") : KI18n.i18n("Archive folder:") }
            SettingsField {
                Accessible.name: location.text
                text: root.backend.folder
                onTextEdited: root.backend.folder = text
            }
            SettingsIconButton {
                symbol: "folder-open"
                label: KI18n.i18n("Choose folder")
                onClicked: {
                    picker.currentFolder = root.backend.folderUrl()
                    picker.open()
                }
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            spacing: 3
            enabled: !root.busy
            visible: !root.extracting
            RowLayout {
                spacing: 14
                CheckBox {
                    id: compression
                    objectName: "compression"
                    text: KI18n.i18n("Compressed archive:")
                }
                EditorComboBox {
                    id: format
                    objectName: "compressionType"
                    model: ["tar.gz", "zip"]
                    Layout.preferredWidth: 120
                    implicitHeight: 32
                    enabled: compression.checked
                    wheelEnabled: false
                    Accessible.name: compression.text
                }
            }
            CheckBox {
                id: proxy
                objectName: "proxyOnly"
                text: KI18n.i18n("Archive only proxy clips when available")
                onToggled: root.backend.select(checked, timeline.checked)
            }
            CheckBox {
                id: timeline
                objectName: "timelineOnly"
                text: KI18n.i18n("Archive only timeline clips")
                onToggled: root.backend.select(proxy.checked, checked)
            }
        }
        SettingsNotice {
            visible: !!text
            text: root.backend.message
            warning: !root.backend.success
            positive: root.backend.success
            showIcon: false
        }
        GridLayout {
            Layout.fillWidth: true
            columns: !root.extracting && summary.implicitWidth + space.implicitWidth + 16 > body.width ? 1 : 2
            rowSpacing: 3
            visible: !root.extracting || root.backend.ready || root.backend.opening || root.busy
            Label {
                Layout.fillWidth: true
                id: summary
                Layout.minimumWidth: 0
                text: !root.extracting ? root.backend.summary : root.backend.opening ? KI18n.i18n("Opening archive…")
                      : root.busy ? KI18n.i18n("Extracting…") : KI18n.i18n("Ready")
                wrapMode: Text.Wrap
                font.weight: Font.DemiBold
            }
            Label {
                id: space
                visible: root.backend.ready
                text: root.backend.space
                wrapMode: Text.Wrap
                Layout.maximumWidth: root.extracting ? body.width * 0.64 : body.width
            }
        }
        SettingsNotice {
            visible: !root.backend.ready && !root.backend.opening && !root.busy && !root.backend.message
            text: root.backend.space
            warning: true
            showIcon: false
        }
        ProjectTreeList {
            id: files
            objectName: "archiveFiles"
            visible: !root.extracting
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumWidth: 0
            Layout.minimumHeight: 0
            label: KI18n.i18n("Project Files")
            emptyText: KI18n.i18n("No files to archive.")
            groups: root.backend.groups
            onSelected: id => selection = id
        }
        Item { Layout.fillHeight: true; visible: root.extracting }
        Label {
            Layout.fillWidth: true
            visible: root.busy && !!text
            text: root.backend.currentFile
            textFormat: Text.PlainText
            elide: Text.ElideMiddle
        }
        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            T.ProgressBar {
                id: progress
                Layout.preferredHeight: 7
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                from: 0
                to: 100
                value: root.backend.progress
                indeterminate: root.backend.opening
                padding: 0
                background: Rectangle {
                    implicitHeight: 7
                    radius: 3
                    color: colors.mid
                }
                contentItem: Item {
                    implicitHeight: 7
                    Rectangle {
                        height: parent.height
                        radius: 3
                        color: progress.palette.link
                        width: parent.width * (progress.indeterminate ? 0.25 : progress.visualPosition)
                        SequentialAnimation on x {
                            running: progress.indeterminate
                            loops: Animation.Infinite
                            NumberAnimation { from: 0; to: progress.availableWidth * 0.75; duration: 800 }
                            NumberAnimation { to: 0; duration: 800 }
                        }
                        onWidthChanged: if (!progress.indeterminate) x = 0
                    }
                }
            }
            Label { text: root.backend.progress + "%"; visible: !root.backend.opening }
            SettingsActionButton {
                Layout.leftMargin: 10
                text: KI18n.i18n("Close")
                onClicked: root.close()
            }
            SettingsActionButton {
                objectName: "startArchive"
                enabled: root.busy || root.backend.ready
                text: root.busy ? KI18n.i18n("Abort") : root.extracting ? KI18n.i18n("Extract") : KI18n.i18n("Archive")
                onClicked: root.busy ? root.askStop(false) : root.backend.start(compression.checked, format.currentIndex === 1)
            }
        }
    }

    EditorDialog {
        id: confirm
        property string message
        property var action
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(510, root.width - 24)
        modal: true
        focus: true
        function ask(heading, details, caption, iconName, handler) {
            title = heading
            message = details
            apply.text = caption
            apply.icon.name = iconName
            action = handler
            open()
        }
        onOpened: {
            cancel.forceActiveFocus()
            scroll.ScrollBar.vertical.position = 0
        }
        onAccepted: action.call(undefined)
        contentItem: ScrollView {
            id: scroll
            contentWidth: availableWidth
            implicitHeight: Math.min(details.implicitHeight, Math.max(48, root.height - 125))
            clip: true
            Label {
                id: details
                width: scroll.availableWidth
                padding: 12
                rightPadding: 24
                text: confirm.message
                wrapMode: Text.Wrap
                textFormat: Text.PlainText
            }
        }
        footer: RowLayout {
            Item { Layout.fillWidth: true }
            SettingsActionButton {
                id: apply
                objectName: "confirmArchive"
                Layout.bottomMargin: 10
                onClicked: confirm.accept()
            }
            SettingsActionButton {
                id: cancel
                Layout.bottomMargin: 10
                Layout.rightMargin: 10
                text: KI18n.i18n("Cancel")
                onClicked: confirm.reject()
            }
        }
    }
}
