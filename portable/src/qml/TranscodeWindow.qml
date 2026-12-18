// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Basic as Basic
import QtQuick.Layouts
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18nc("@title:window", "Transcode Clip")
    preferredWidth: 620
    minimumWidth: 460
    readonly property bool batch: initial.files.length > 1
    readonly property var preset: initial.profiles[profile.currentIndex] ?? initial
    property string source: initial.files[0] || ""
    property string destination: ""
    property bool showLog: false
    submitText: KI18n.i18n("Start")
    cancelText: backend.busy || !backend.message ? KI18n.i18n("Abort") : KI18n.i18n("Close")
    canSubmit: !backend.busy && !!source && !!destination && !!preset.params
    function suggest() {
        destination = batch ? initial.folder : backend.suggestedPath(source, preset.params)
    }
    Component.onCompleted: suggest()
    onSubmitted: backend.start(source, destination, preset.params)
    onClosing: backend.abort()

    Connections {
        target: root.backend
        function onConfirmOverwrite(path) {
            overwrite.ask(KI18n.i18n("File already exists"), KI18n.i18n("File %1 already exists.\nDo you want to overwrite it?", path),
                          KI18n.i18n("Overwrite"), () => root.backend.overwrite(true), true)
        }
        function onCompleted() {
            if (autoClose.checked)
                root.close()
        }
    }
    SettingsConfirmation {
        id: overwrite
        onOpened: standardButton(Dialog.Ok).icon.name = "document-save"
        onRejected: root.backend.overwrite(false)
    }
    JobFileList {
        visible: root.batch
        files: root.initial.files
        current: root.backend.current
    }
    GridLayout {
        Layout.fillWidth: true
        columns: 2
        columnSpacing: 12
        rowSpacing: 8
        enabled: !root.backend.busy
        Label { id: inputLabel; visible: !root.batch; text: KI18n.i18n("Source") }
        JobPathField {
            objectName: "source"
            visible: !root.batch
            backend: root.backend
            label: inputLabel.text
            text: root.source
            onEdited: value => {
                root.source = value
                root.suggest()
            }
        }
        Label { id: profileLabel; visible: profile.visible; text: KI18n.i18n("Profile") }
        EditorComboBox {
            id: profile
            objectName: "profile"
            visible: !root.initial.params
            Layout.fillWidth: true
            Layout.minimumWidth: 100
            implicitHeight: 32
            Accessible.name: profileLabel.text
            model: root.initial.profiles
            textRole: "name"
            onActivated: root.suggest()
        }
        Label { id: outputLabel; text: root.batch ? KI18n.i18n("Destination folder") : KI18n.i18n("Destination") }
        JobPathField {
            objectName: "destination"
            backend: root.backend
            label: outputLabel.text
            folder: root.batch
            save: !folder
            text: root.destination
            onEdited: value => root.destination = value
        }
    }
    Label {
        Layout.fillWidth: true
        visible: text.length > 0
        text: root.preset.description
        wrapMode: Text.Wrap
        textFormat: Text.PlainText
    }
    Label { id: params; text: KI18n.i18n("FFmpeg parameters") }
    JobTextArea {
        label: params.text
        text: root.preset.params
        readOnly: true
        Layout.fillHeight: !root.batch
        Layout.minimumHeight: 66
    }
    RowLayout {
        Layout.fillWidth: true
        Label { text: KI18n.i18n("Job status") }
        Basic.ProgressBar {
            Layout.fillWidth: true
            id: progress
            implicitWidth: 90
            implicitHeight: 7
            padding: 0
            background: Rectangle {
                radius: 3
                color: Qt.alpha(root.palette.windowText, 0.22)
            }
            contentItem: Item {
                clip: true
                Rectangle {
                    color: root.palette.link
                    radius: 3
                    height: parent.height
                    width: parent.width * (progress.indeterminate ? 0.25 : progress.visualPosition)
                    NumberAnimation on x {
                        running: progress.indeterminate
                        from: -progress.width / 4
                        to: progress.width
                        duration: 1200
                        loops: Animation.Infinite
                    }
                    onWidthChanged: if (!progress.indeterminate) x = 0
                }
            }
            from: 0
            to: 100
            value: root.backend.progress
            indeterminate: root.backend.busy && value === 0
        }
        Label { text: root.backend.progress + "%" }
        SettingsIconButton {
            visible: root.backend.log.length > 0
            symbol: "dialog-information"
            label: KI18n.i18n("Show log")
            checked: root.showLog
            onClicked: root.showLog = !root.showLog
        }
    }
    SettingsNotice {
        showIcon: false
        visible: !!text
        warning: root.backend.failed
        positive: !warning
        text: root.backend.message
    }
    JobTextArea {
        visible: (root.showLog || root.backend.failed) && !!text
        readOnly: true
        label: KI18n.i18n("Log")
        text: root.backend.log
        implicitHeight: 110
    }
    RowLayout {
        Layout.fillWidth: true
        CheckBox {
            objectName: "autoAdd"
            padding: 0
            visible: !root.initial.automatic
            text: root.batch ? KI18n.i18n("Add clips to project") : KI18n.i18n("Add clip to project")
            checked: root.backend.addToProject
            onToggled: root.backend.addToProject = checked
        }
        Item { Layout.fillWidth: true }
        CheckBox {
            id: autoClose
            objectName: "autoClose"
            padding: 0
            text: KI18n.i18n("Close after transcode")
            checked: true
        }
    }
}
