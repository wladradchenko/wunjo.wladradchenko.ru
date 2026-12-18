// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import org.kde.ki18n

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    property int frames: backend.initial.duration
    title: backend.initial.title
    width: 580
    height: Math.min(650, Screen.desktopAvailableHeight - 40)
    minimumWidth: 400
    minimumHeight: 380
    modality: Qt.ApplicationModal
    color: palette.window
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: root.close() }
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10
        Image {
            objectName: "generatorPreview"
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 110
            Layout.preferredHeight: root.width * 9 / 16
            source: root.backend.preview
            fillMode: Image.PreserveAspectFit
            cache: false
        }
        RowLayout {
            Layout.fillWidth: true
            Label { text: KI18n.i18n("Duration:"); Layout.fillWidth: true }
            ClipTimeField {
                id: duration
                objectName: "duration"
                backend: root.backend
                frame: root.frames
                relativeEditing: true
                minimumFrame: 1
                Layout.preferredWidth: 164
                onFrameEdited: value => {
                    root.frames = value
                    root.backend.updateDuration(value)
                }
                onSubmitted: save.open()
            }
        }
        ScrollView {
            id: scroll
            Layout.fillWidth: true
            Layout.minimumHeight: Math.min(80, parameters.implicitHeight)
            Layout.preferredHeight: parameters.implicitHeight
            contentWidth: availableWidth
            clip: true
            StackSlot {
                id: parameters
                width: scroll.availableWidth - 14
                controller: root.backend.initial.parameters
            }
        }
        SettingsNotice { id: failure; visible: !!text; warning: true; text: "" }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            SettingsActionButton {
                text: KI18n.i18n("OK")
                onClicked: {
                    duration.commit()
                    save.open()
                }
            }
            SettingsActionButton { text: KI18n.i18n("Cancel"); onClicked: root.close() }
        }
    }
    Dialogs.FileDialog {
        id: save
        fileMode: Dialogs.FileDialog.SaveFile
        currentFolder: root.backend.initial.folder
        nameFilters: [KI18n.i18n("MLT Playlist (*.mlt)")]
        defaultSuffix: "mlt"
        onAccepted: {
            if (root.backend.save(selectedFile, root.frames)) root.close()
            else failure.text = KI18n.i18n("Unable to write to file %1", selectedFile)
        }
    }
}
