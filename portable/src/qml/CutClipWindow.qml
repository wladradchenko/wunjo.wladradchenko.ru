// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18n("Cut Clip")
    preferredWidth: 590
    readonly property string videoCodec: initial.video ? ["copy", "libx264", ""][video.currentIndex] : ""
    readonly property string audioCodec: initial.audio ? ["copy", "pcm_s24le", "aac", ""][audio.currentIndex] : ""
    property string path: initial.path

    function updateEncoding() {
        path = backend.destination(path, videoCodec, audioCodec)
        options.text = backend.parameters(videoCodec, audioCodec)
    }
    Component.onCompleted: updateEncoding()
    canSubmit: path.trim().length > 0 && options.text.trim().length > 0 && !!(audioCodec || videoCodec)
    property string errorMessage: ""
    onPathChanged: errorMessage = ""
    function finish(overwrite) {
        backend.accept({path, parameters: options.text, add: addClip.checked, overwrite})
        close()
    }
    onSubmitted: {
        errorMessage = backend.outputError(path)
        if (errorMessage)
            return
        if (backend.exists(path)) {
            confirmOverwrite.ask(KI18n.i18n("File already exists"),
                                 KI18n.i18n("File %1 already exists. Overwrite it or cancel to choose another name.", path),
                                 KI18n.i18n("Overwrite"), () => root.finish(true), true)
        } else {
            finish(false)
        }
    }
    SettingsConfirmation {
        id: confirmOverwrite
        onOpened: standardButton(Dialog.Ok).icon.name = "document-save"
    }
    Label { Layout.fillWidth: true; text: root.initial.info; wrapMode: Text.Wrap }
    GridLayout {
        Layout.fillWidth: true
        columns: 3
        columnSpacing: 10
        rowSpacing: 8
        Label { id: videoLabel; text: KI18n.i18n("Video") }
        Label { text: root.initial.video || KI18n.i18n("none"); Layout.maximumWidth: 100; elide: Text.ElideRight }
        EditorComboBox {
            id: video
            objectName: "videoCodec"
            Layout.fillWidth: true
            implicitHeight: 32
            Accessible.name: videoLabel.text
            enabled: !!root.initial.video
            model: enabled ? [KI18n.i18n("Copy stream"), KI18n.i18n("X264 encoding"), KI18n.i18n("Disable stream")] : []
            currentIndex: root.initial.videoCopy ? 0 : 1
            onActivated: root.updateEncoding()
        }
        Label { id: audioLabel; text: KI18n.i18n("Audio") }
        Label { text: root.initial.audio || KI18n.i18n("none"); Layout.maximumWidth: 100; elide: Text.ElideRight }
        EditorComboBox {
            id: audio
            objectName: "audioCodec"
            Layout.fillWidth: true
            implicitHeight: 32
            Accessible.name: audioLabel.text
            enabled: !!root.initial.audio
            model: enabled ? [KI18n.i18n("Copy stream"), KI18n.i18n("PCM encoding"), KI18n.i18n("AAC encoding"), KI18n.i18n("Disable stream")] : []
            currentIndex: root.initial.audioCopy ? 0 : 1
            onActivated: root.updateEncoding()
        }
        Label { id: destination; Layout.columnSpan: 2; text: KI18n.i18n("Save to") }
        JobPathField {
            objectName: "destination"
            backend: root.backend
            label: destination.text
            save: true
            text: root.path
            onEdited: path => root.path = path
        }
    }
    SettingsNotice {
        visible: !!text
        showIcon: false
        warning: true
        text: root.errorMessage || (root.videoCodec || root.audioCodec ? root.initial.warning : KI18n.i18n("Select at least one stream."))
    }
    RowLayout {
        Layout.fillWidth: true
        CheckBox {
            id: addClip
            Layout.fillWidth: true
            checked: root.initial.add
            text: KI18n.i18n("Add clip to project")
        }
        SettingsIconButton {
            id: more
            objectName: "more"
            symbol: "configure"
            label: KI18n.i18n("Configure the job.")
            checkable: true
        }
    }
    JobTextArea {
        id: options
        objectName: "options"
        visible: more.checked
        label: KI18n.i18n("FFmpeg parameters")
    }
}
