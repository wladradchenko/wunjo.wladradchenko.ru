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
    readonly property var initial: backend.initial
    readonly property bool editing: initial.editing
    property bool byType: initial.byType
    property string folder: initial.folder
    property string firstFrame: initial.firstFrame
    readonly property bool frames: units.currentIndex === 1
    readonly property bool tooLong: files.count * duration.value > 2147483647

    title: editing ? KI18n.i18nc("@title:window", "Edit Image Sequence") : KI18n.i18nc("@title:window", "Add Image Sequence")
    modality: Qt.ApplicationModal
    minimumWidth: Math.max(500, form.Layout.minimumWidth + 32)
    width: Math.max(700, minimumWidth)
    minimumHeight: content.Layout.minimumHeight + 32
    height: minimumHeight + 124
    color: colors.window
    SystemPalette { id: colors }

    function scan() {
        delay.stop()
        backend.images.load(byType ? folder : firstFrame, byType ? format.currentValue : "")
    }
    function selectMethod(useFolder) {
        if (editing || byType === useFolder)
            return
        byType = useFolder
        backend.selectMethod(byType)
        duration.value = byType ? initial.imageFrames : initial.sequenceFrames
        scan()
    }
    function confirm() {
        duration.commit()
        transition.commit()
        if (!ok.enabled)
            return
        if (backend.accept({
            name: name.text, extension: format.currentValue, ttl: duration.value,
            loop: loop.checked, crop: crop.checked, fade: fade.checked, transition: transition.value,
            wipe: wipe.checked ? masks.currentValue : "", softness: softness.value,
            animation: animation.currentValue, lowPass: lowPass.checked
        }))
            close()
    }
    Component.onCompleted: scan()
    Timer { id: delay; interval: 200; onTriggered: root.scan() }
    Shortcut {
        sequences: [StandardKey.Cancel]
        enabled: !folderPicker.visible && !filePicker.visible && !masks.popup.visible && !animation.popup.visible
                 && !units.popup.visible && !format.popup.visible
        onActivated: root.close()
    }

    component Option: CheckBox {
        id: option
        padding: 0
        spacing: 7
        implicitHeight: Math.max(26, implicitContentHeight)
        contentItem: Label {
            leftPadding: option.indicator.width + option.spacing
            text: option.text
            color: colors.windowText
            opacity: option.enabled ? 1 : 0.62
            verticalAlignment: Text.AlignVCenter
        }
    }

    component Choice: EditorComboBox {
        id: choice
        property string initialValue: ""
        Layout.fillWidth: true
        Layout.minimumWidth: 140
        implicitHeight: 32
        textRole: "name"
        valueRole: "value"
        currentIndex: Math.max(0, model.findIndex(item => item.value === initialValue))
        wheelEnabled: false
        leftPadding: 8
    }

    component Duration: StackLayout {
        id: editor
        required property int value
        required property string label
        Layout.fillHeight: false
        Layout.preferredHeight: 32
        Layout.minimumWidth: 148
        Layout.fillWidth: true
        currentIndex: root.frames ? 1 : 0
        function commit() {
            if (!root.frames)
                timecode.commit()
        }
        ClipTimeField {
            id: timecode
            objectName: editor.objectName + "Time"
            Accessible.name: editor.label
            backend: root.backend
            color: Qt.alpha(colors.windowText, enabled ? 1 : 0.65)
            frame: editor.value
            onFrameEdited: value => editor.value = value
            onSubmitted: root.confirm()
        }
        SettingsSpinBox {
            objectName: editor.objectName + "Frames"
            Accessible.name: editor.label
            implicitHeight: 32
            from: 1
            to: 256000
            palette.disabled.text: Qt.alpha(colors.text, 0.62)
            number: editor.value
            onNumberEdited: value => editor.value = value
        }
    }

    ColumnLayout {
        id: content
        anchors.fill: parent
        anchors.margins: 16
        spacing: 8
        GridLayout {
            id: form
            Layout.fillWidth: true
            columns: 3
            columnSpacing: 12
            rowSpacing: 7
            Label { id: nameLabel; text: KI18n.i18n("Name:") }
            SettingsField {
                id: name
                objectName: "clipName"
                Layout.columnSpan: 2
                Accessible.name: nameLabel.text
                text: root.initial.name
                onAccepted: root.confirm()
            }

            Label { visible: !root.editing; text: KI18n.i18n("Source:") }
            RowLayout {
                visible: !root.editing
                Layout.columnSpan: 2
                spacing: 18
                RadioButton {
                    objectName: "byType"
                    text: KI18n.i18n("&MIME type")
                    checked: root.byType
                    onClicked: root.selectMethod(true)
                }
                RadioButton {
                    objectName: "byPattern"
                    text: KI18n.i18n("Fi&lename pattern")
                    checked: !root.byType
                    onClicked: root.selectMethod(false)
                }
            }
            Label {
                id: pathLabel
                visible: !root.editing
                text: root.byType ? KI18n.i18n("Folder:") : KI18n.i18n("First frame:")
            }
            RowLayout {
                visible: !root.editing
                Layout.columnSpan: 2
                Layout.fillWidth: true
                spacing: 4
                SettingsField {
                    id: path
                    objectName: "sourcePath"
                    Accessible.name: pathLabel.text
                    text: root.byType ? root.folder : root.firstFrame
                    onTextEdited: {
                        if (root.byType)
                            root.folder = text
                        else
                            root.firstFrame = text
                        delay.restart()
                    }
                    onAccepted: if (delay.running) root.scan(); else root.confirm()
                }
                SettingsIconButton {
                    symbol: "folder-open"
                    label: root.byType ? KI18n.i18n("Choose Folder") : KI18n.i18n("Choose First Frame")
                    onClicked: {
                        const folderUrl = root.backend.folderUrl(path.text || root.folder)
                        if (root.byType) {
                            folderPicker.currentFolder = folderUrl
                            folderPicker.open()
                        } else {
                            filePicker.currentFolder = folderUrl
                            filePicker.open()
                        }
                    }
                }
            }
            Label { id: typeLabel; visible: format.visible; text: KI18n.i18n("Image type:") }
            Choice {
                id: format
                objectName: "imageType"
                visible: !root.editing && root.byType
                Layout.columnSpan: 2
                Accessible.name: typeLabel.text
                model: root.backend.formats
                initialValue: root.initial.extension
                onActivated: root.scan()
            }
            Label { id: durationLabel; text: KI18n.i18n("Frame duration:") }
            Duration { id: duration; objectName: "duration"; value: root.initial.ttl; label: durationLabel.text }
            EditorComboBox {
                id: units
                objectName: "units"
                Layout.fillWidth: true
                Layout.minimumWidth: implicitWidth
                implicitHeight: 32
                model: [KI18n.i18n("hh:mm:ss:ff"), KI18n.i18n("Frames")]
                onActivated: if (root.frames) {
                    duration.value = Math.max(1, Math.min(256000, duration.value))
                    transition.value = Math.max(1, Math.min(256000, transition.value))
                }
            }
            Option { id: loop; objectName: "loop"; text: KI18n.i18n("Loop"); checked: root.initial.loop }
            Option {
                id: crop
                objectName: "crop"
                Layout.columnSpan: 2
                text: KI18n.i18n("Center crop")
                checked: root.initial.crop
            }
            Option { id: fade; objectName: "fade"; text: KI18n.i18n("Dissolve:"); checked: root.initial.fade }
            Duration {
                id: transition
                objectName: "transition"
                Layout.columnSpan: 2
                enabled: fade.checked
                value: root.initial.transition
                label: fade.text
            }
            Option {
                id: wipe
                objectName: "wipe"
                text: KI18n.i18n("Wipe:")
                checked: root.initial.wipe.length > 0
                enabled: fade.checked && masks.count > 0
            }
            Choice {
                id: masks
                objectName: "masks"
                Layout.columnSpan: 2
                Accessible.name: wipe.text
                enabled: wipe.enabled && wipe.checked
                model: root.backend.wipes
                initialValue: root.initial.wipe
                displayText: ""
                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 8
                    anchors.rightMargin: 26
                    spacing: 8
                    opacity: masks.enabled ? 1 : 0.62
                    Image {
                        Layout.preferredWidth: 44
                        Layout.preferredHeight: 24
                        fillMode: Image.PreserveAspectFit
                        source: masks.model[masks.currentIndex]?.preview ?? ""
                        sourceSize.width: 88
                    }
                    Label {
                        Layout.fillWidth: true
                        text: masks.currentText
                        textFormat: Text.PlainText
                        elide: Text.ElideMiddle
                        color: colors.windowText
                        verticalAlignment: Text.AlignVCenter
                    }
                }
                delegate: ItemDelegate {
                    id: mask
                    required property var modelData
                    required property int index
                    width: masks.width
                    highlighted: masks.highlightedIndex === index
                    text: modelData.name
                    contentItem: RowLayout {
                        Image {
                            Layout.preferredWidth: 50
                            Layout.preferredHeight: 30
                            source: mask.modelData.preview
                            sourceSize.width: 100
                            fillMode: Image.PreserveAspectFit
                        }
                        Label { Layout.fillWidth: true; text: mask.text; textFormat: Text.PlainText; elide: Text.ElideMiddle }
                    }
                }
            }
            Label { id: softLabel; text: KI18n.i18n("Softness:"); opacity: softness.enabled ? 1 : 0.62 }
            Slider {
                id: softness
                objectName: "softness"
                Layout.columnSpan: 2
                Layout.fillWidth: true
                Accessible.name: softLabel.text
                enabled: masks.enabled
                value: root.initial.softness
                to: 100
                stepSize: 1
                ToolTip.visible: pressed
                ToolTip.text: Math.round(value) + "%"
            }
            Label { id: animationLabel; text: KI18n.i18n("Animation:") }
            Choice {
                id: animation
                objectName: "animation"
                Accessible.name: animationLabel.text
                model: root.backend.animations
                initialValue: root.initial.animation
            }
            Option {
                id: lowPass
                objectName: "lowPass"
                text: KI18n.i18n("Low pass")
                enabled: animation.currentIndex > 0
                checked: root.initial.lowPass
            }
        }
        SequencePreview {
            id: files
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 116
            model: root.backend.images
            thumbnails: thumbnails.checked
        }
        RowLayout {
            Layout.fillWidth: true
            Option {
                id: thumbnails
                objectName: "thumbnails"
                text: KI18n.i18n("Show thumbnails")
                checked: root.initial.thumbnails
                onToggled: root.backend.showThumbnails(checked)
            }
            Label {
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignRight
                wrapMode: Text.Wrap
                text: root.tooLong ? KI18n.i18n("Reduce the frame duration.") : root.backend.images.status
            }
        }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            SettingsActionButton {
                id: ok
                objectName: "confirm"
                text: KI18n.i18n("OK")
                enabled: !delay.running && !root.backend.images.busy && files.count > 0 && duration.value > 0 && !root.tooLong
                onClicked: root.confirm()
            }
            SettingsActionButton { objectName: "cancel"; text: KI18n.i18n("Cancel"); onClicked: root.close() }
        }
    }

    Dialogs.FolderDialog {
        id: folderPicker
        onAccepted: {
            root.folder = root.backend.localPath(selectedFolder)
            root.scan()
        }
    }
    Dialogs.FileDialog {
        id: filePicker
        onAccepted: {
            root.firstFrame = root.backend.localPath(selectedFile)
            root.scan()
        }
    }
}
