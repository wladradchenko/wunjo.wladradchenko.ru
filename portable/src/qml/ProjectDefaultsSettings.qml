// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n

SettingsScrollView {
    id: root

    required property var backend
    required property var encodingProfiles
    readonly property var values: backend.values
    readonly property int fieldHeight: Math.max(32, Math.ceil(metrics.height) + 8)
    readonly property bool narrow: width < 520
    property var projectDialog: null
    property string cacheFolder
    property string searchQuery
    readonly property var labels: ({
        folder: KI18n.i18n("Project folder"),
        defaultFolder: projectDialog ? KI18n.i18n("Default: %1", cacheFolder) : KI18n.i18n("Default"),
        parentFolder: KI18n.i18n("Parent folder of project file"),
        customFolder: KI18n.i18n("Custom project folder"),
        profile: KI18n.i18n("Project profile"),
        tracks: KI18n.i18n("Tracks"),
        video: KI18n.i18n("Video tracks"),
        audio: KI18n.i18n("Audio tracks"),
        channels: KI18n.i18n("Audio channels"),
        preview: KI18n.i18n("Timeline preview")
    })
    readonly property string searchText: Object.values(labels).join("\n")

    leftPadding: 16
    FontMetrics { id: metrics; font: root.font }
    SystemPalette { id: colors }
    background: Rectangle { color: colors.window }

    component Caption: Label {
        id: caption
        Layout.preferredWidth: root.narrow ? -1 : 155
        Layout.alignment: Qt.AlignTop
        Layout.topMargin: root.narrow ? 0 : 5
        font.weight: Font.DemiBold
        wrapMode: Text.WordWrap
        background: Rectangle {
            readonly property string query: root.searchQuery.trim().toLowerCase()
            visible: query.length > 0 && caption.text.toLowerCase().includes(query)
            color: colors.highlight
            opacity: 0.28
            radius: 3
        }
    }

    component FolderOption: RadioButton {
        id: folderOption
        required property int mode
        checked: root.values.folderMode === mode
        ButtonGroup.group: folderModes
        onClicked: root.backend.setFolderMode(mode)
        background: Rectangle {
            readonly property string query: root.searchQuery.trim().toLowerCase()
            visible: query.length > 0 && folderOption.text.toLowerCase().includes(query)
            color: colors.highlight
            opacity: 0.28
            radius: 3
        }
    }

    component TrackCount: SettingsSpinBox {
        enabled: !root.projectDialog || root.projectDialog.newProject
        from: 0
        to: 99
        implicitHeight: root.fieldHeight
        Layout.preferredWidth: 74
    }

    component IconAction: SettingsActionButton {
        display: AbstractButton.IconOnly
        ToolTip.text: text
        ToolTip.visible: hovered
    }

    Label {
        visible: !root.projectDialog
        Layout.fillWidth: true
        text: KI18n.i18n("These defaults apply to new projects. Use Project Settings to change the current project.")
        wrapMode: Text.WordWrap
    }

    GridLayout {
        Layout.fillWidth: true
        Layout.topMargin: 4
        columns: root.narrow ? 1 : 2
        columnSpacing: 14
        rowSpacing: 15

        Caption { text: root.labels.folder }
        ColumnLayout {
            Layout.fillWidth: true
            Layout.maximumWidth: 580
            spacing: 0

            FolderOption { mode: 0; text: root.labels.defaultFolder }
            FolderOption { mode: 1; text: root.labels.parentFolder }
            FolderOption { mode: 2; text: root.labels.customFolder }
            RowLayout {
                visible: root.values.folderMode === 2
                Layout.fillWidth: true
                Layout.leftMargin: 25
                Layout.topMargin: 3
                spacing: 6

                TextField {
                    Layout.fillWidth: true
                    implicitHeight: root.fieldHeight
                    placeholderText: root.backend.defaultFolder
                    text: root.values.folder
                    selectByMouse: true
                    Accessible.name: root.labels.customFolder
                    onTextEdited: root.backend.setFolder(text)
                }
                IconAction {
                    text: KI18n.i18n("Choose project folder")
                    icon.name: "folder-open"
                    onClicked: {
                        folderPicker.currentFolder = root.backend.folderUrl
                        folderPicker.open()
                    }
                }
            }
        }

        Caption { text: root.labels.profile }
        ProjectProfilePicker {
            Layout.fillWidth: true
            Layout.maximumWidth: 580
            backend: root.backend
            fieldHeight: root.fieldHeight
            onManage: profileId => videoEditor.openFor(profileId)
        }

        Caption { text: root.labels.tracks }
        RowLayout {
            Layout.fillWidth: true
            spacing: 7

            Label { text: KI18n.i18n("Video") }
            TrackCount {
                number: root.values.videoTracks
                Accessible.name: root.labels.video
                onNumberEdited: newValue => root.backend.setTracks(newValue, root.values.audioTracks)
            }
            Label { text: KI18n.i18n("Audio"); Layout.leftMargin: 8 }
            TrackCount {
                number: root.values.audioTracks
                Accessible.name: root.labels.audio
                onNumberEdited: newValue => root.backend.setTracks(root.values.videoTracks, newValue)
            }
            Item { Layout.fillWidth: true }
        }

        Caption { text: root.labels.channels }
        EditorComboBox {
            enabled: !root.projectDialog || root.projectDialog.newProject
            Layout.preferredWidth: 205
            implicitHeight: root.fieldHeight
            model: [KI18n.i18n("2 channels (stereo)"), KI18n.i18n("4 channels"), KI18n.i18n("6 channels")]
            currentIndex: root.values.channels
            wheelEnabled: false
            Accessible.name: root.labels.channels
            onActivated: root.backend.setAudioChannels(currentIndex)
        }

        Caption { visible: !!root.projectDialog; text: KI18n.i18n("Thumbnails:") }
        RowLayout {
            visible: !!root.projectDialog
            CheckBox {
                text: KI18n.i18n("Video")
                checked: root.projectDialog?.videoThumbs ?? false
                onToggled: root.projectDialog.videoThumbs = checked
            }
            CheckBox {
                text: KI18n.i18n("Audio")
                checked: root.projectDialog?.audioThumbs ?? false
                onToggled: root.projectDialog.audioThumbs = checked
            }
        }
        Caption { text: root.labels.preview }
        ColumnLayout {
            Layout.fillWidth: true
            Layout.maximumWidth: 470
            spacing: 5

            RowLayout {
                Layout.fillWidth: true
                spacing: 6

                EditorComboBox {
                    id: preview
                    Layout.fillWidth: true
                    implicitHeight: root.fieldHeight
                    textRole: "name"
                    valueRole: "value"
                    model: root.backend.previewProfiles
                    currentValue: root.values.preview
                    wheelEnabled: false
                    Accessible.name: root.labels.preview
                    onActivated: root.backend.selectPreview(currentValue)

                    delegate: SettingsListItem {
                        required property var modelData
                        required property int index
                        width: preview.popup.availableWidth
                        text: modelData.name
                        enabled: modelData.available
                        highlighted: preview.highlightedIndex === index
                        ToolTip.visible: hovered && !modelData.available
                        ToolTip.text: KI18n.i18n("The preview frame rate differs from the project profile.")
                    }
                }
                IconAction {
                    text: KI18n.i18n("Manage Encoding Profiles")
                    icon.name: "configure"
                    onClicked: encodingManager.openFor(2)
                }
                IconAction {
                    id: previewInfo
                    text: KI18n.i18n("Show Profile Parameters")
                    icon.name: "dialog-information"
                    checkable: true
                }
            }
            Label {
                visible: previewInfo.checked
                Layout.fillWidth: true
                text: root.values.previewParams || KI18n.i18n("Wunjo Make selects the preview encoding automatically.")
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
            }
            SettingsNotice {
                visible: root.backend.previewNotice.length > 0
                warning: true
                text: root.backend.previewNotice
            }
        }
    }

    ButtonGroup { id: folderModes }

    Dialogs.FolderDialog {
        id: folderPicker
        title: KI18n.i18n("Choose project folder")
        options: Dialogs.FolderDialog.DontUseNativeDialog
        onAccepted: root.backend.pickFolder(selectedFolder)
    }

    ProjectProfileEditor {
        id: videoEditor
        parent: Overlay.overlay
        backend: root.backend
        onUseAsDefault: profileId => root.backend.selectProfile(profileId)
    }

    EncodingProfileManager {
        id: encodingManager
        parent: Overlay.overlay
        backend: root.encodingProfiles
    }
}
