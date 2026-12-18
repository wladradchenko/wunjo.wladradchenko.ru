// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import org.kde.ki18n
import online.wunjo.make as Wunjo

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    readonly property var stateData: backend.values
    title: KI18n.i18n("Rendering")
    width: 954
    height: 715
    minimumWidth: 680
    minimumHeight: 490
    flags: Qt.Dialog
    onClosing: backend.saveConfig()
    Shortcut { sequence: "Esc"; enabled: !question.visible && !naming.visible && !chooseFile.visible && !jobs.sharing; onActivated: root.close() }

    function commitOutput() {
        if (output.text !== stateData.output)
            backend.setValue("output", output.text)
        output.text = stateData.output
    }

    function render(script = "") {
        commitOutput()
        backend.requestExport(script, false, false)
    }

    function ask(heading, message, label, callback, alternative = "", otherAction = null) {
        question.title = heading
        question.message = message
        question.acceptText = label
        question.acceptAction = callback
        question.alternative = alternative
        question.otherAction = otherAction
        question.open()
    }

    Connections {
        target: root.backend
        function onShowTab(tab, row) {
            tabs.currentIndex = tab
            if (tab === 1)
                jobs.selectRow(row)
            else
                scripts.selectRow(row)
        }
        function onWarning(message) {
            alert.text = message
            alert.visible = true
        }
        function onConfirmExport(script, existingFiles) {
            if (!existingFiles.length) {
                root.ask(KI18n.i18n("Variable frame rate"),
                         KI18n.i18n("Rendering a project with variable framerate clips can lead to audio/video desync.\nWe recommend to transcode to an edit friendly format."),
                         KI18n.i18n("Render Anyway"), () => root.backend.requestExport(script, true, false),
                         KI18n.i18n("Transcode"), () => root.backend.transcode())
            } else {
                root.ask(KI18n.i18n("Overwrite"), KI18n.i18np("This file already exists. Overwrite it?", "These %1 files already exist. Overwrite them?", existingFiles.length) + "\n" + existingFiles.slice(0, 5).join("\n"),
                         KI18n.i18n("Overwrite"), () => root.backend.requestExport(script, true, true))
            }
        }
        function onConfirmScript(row) {
            root.ask(KI18n.i18n("Overwrite"), KI18n.i18n("Output file already exists. Do you want to overwrite it?"),
                     KI18n.i18n("Overwrite"), () => root.backend.startScript(row, true))
        }
        function onValuesChanged() {
            if (!output.activeFocus)
                output.text = root.stateData.output
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0
        Keys.onPressed: event => {
            if (event.key === Qt.Key_Return || event.key === Qt.Key_Enter) {
                if (tabs.currentIndex === 0 && renderButton.enabled)
                    root.render()
                else if (tabs.currentIndex === 1)
                    jobs.startCurrent()
                else if (tabs.currentIndex === 2)
                    scripts.startCurrent()
                event.accepted = true
            }
        }
        TabBar {
            id: tabs
            Layout.fillWidth: true
            implicitHeight: 34
            padding: 0
            spacing: 0
            background: Item {}
            Wunjo.UnderlineTabButton { text: KI18n.i18n("Render Project") }
            Wunjo.UnderlineTabButton { text: KI18n.i18n("Job Queue") }
            Wunjo.UnderlineTabButton { text: KI18n.i18n("Scripts") }
            onCurrentIndexChanged: if (currentIndex === 2) root.backend.loadScripts()
        }
        Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: root.palette.mid }
        Wunjo.SettingsNotice {
            id: alert
            visible: false
            Layout.margins: 8
            text: ""
            warning: true
            showIcon: false
            actionText: KI18n.i18n("Dismiss")
            onActionTriggered: visible = false
        }
        Wunjo.SettingsNotice {
            Layout.margins: 8
            visible: text.length > 0
            text: root.backend.memoryWarning
            warning: true
            showIcon: false
        }
        StackLayout {
            currentIndex: tabs.currentIndex
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumWidth: 0
            Layout.minimumHeight: 0
            Layout.margins: 10
            RowLayout {
                spacing: 12
                ColumnLayout {
                    spacing: 8
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumWidth: 0
                    RowLayout {
                        spacing: 6
                        Label { text: KI18n.i18n("Output file") }
                        Wunjo.SettingsField {
                            id: output
                            Layout.minimumWidth: 90
                            implicitHeight: 30
                            rightPadding: 32
                            Wunjo.SettingsIconButton {
                                width: 26
                                height: 26
                                anchors.right: parent.right
                                anchors.verticalCenter: parent.verticalCenter
                                visible: output.text.length > 0
                                focusPolicy: Qt.NoFocus
                                symbol: "edit-clear"
                                label: KI18n.i18n("Clear")
                                onClicked: { output.forceActiveFocus(); output.clear() }
                            }
                            Component.onCompleted: text = root.stateData.output
                            onEditingFinished: root.commitOutput()
                            onAccepted: root.commitOutput()
                        }
                        Wunjo.SettingsIconButton {
                            symbol: "folder-open"
                            label: KI18n.i18n("Select output destination")
                            onClicked: {
                                chooseFile.selectedFile = root.stateData.outputUrl
                                chooseFile.open()
                            }
                        }
                    }
                    Wunjo.RenderPresetTree {
                        id: tree
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.minimumHeight: 60
                        Layout.minimumWidth: 0
                        backend: root.backend
                        onEdit: (source, edit) => editor.openPreset(source, edit)
                        onRemove: name => root.ask(KI18n.i18n("Delete preset"), KI18n.i18n("Delete preset %1?", name),
                                                   KI18n.i18n("Delete"), () => root.backend.deletePreset())
                    }
                    Flow {
                        Layout.fillWidth: true
                        spacing: 8
                        Repeater {
                            model: [KI18n.i18n("Full project"), KI18n.i18n("Selected zone"), KI18n.i18n("Marker zone")]
                            RadioButton {
                                required property int index
                                required property string modelData
                                text: modelData
                                implicitHeight: 26
                                checked: root.stateData.mode === index
                                enabled: index !== 2 || root.stateData.hasMarkers
                                onClicked: root.backend.setValue("mode", index)
                            }
                        }
                    }
                    RowLayout {
                        visible: root.stateData.mode === 2
                        Label { text: KI18n.i18n("From") }
                        EditorComboBox {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 50
                            implicitHeight: 30
                            model: root.stateData.starts
                            currentIndex: root.stateData.start
                            onActivated: root.backend.setValue("start", currentIndex)
                        }
                        Label { text: KI18n.i18n("to") }
                        EditorComboBox {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 50
                            implicitHeight: 30
                            enabled: !root.stateData.rangeEnd
                            model: root.stateData.ends
                            currentIndex: root.stateData.end
                            displayText: root.stateData.rangeEnd || currentText
                            onActivated: root.backend.setValue("end", currentIndex)
                        }
                    }
                    RowLayout {
                        CheckBox {
                            text: KI18n.i18n("Markers Multi-Export")
                            enabled: root.stateData.hasMarkers
                            checked: root.stateData.multi
                            implicitHeight: 28
                            onClicked: root.backend.setValue("multi", checked)
                        }
                        Item { Layout.fillWidth: true }
                        CheckBox {
                            text: KI18n.i18n("More options")
                            implicitHeight: 28
                            checked: root.stateData.options
                            onClicked: root.backend.setValue("options", checked)
                        }
                    }
                    RowLayout {
                        visible: root.stateData.multi
                        Label { text: KI18n.i18n("Markers to use as separator:") }
                        EditorComboBox {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 70
                            implicitHeight: 30
                            model: root.stateData.categories
                            textRole: "name"
                            valueRole: "value"
                            currentIndex: model.findIndex(entry => entry.value === root.stateData.category)
                            onActivated: root.backend.setValue("category", currentValue)
                        }
                    }
                    Wunjo.SettingsNotice {
                        text: root.stateData.info
                        warning: root.stateData.warning
                        showIcon: false
                    }
                    RowLayout {
                        Wunjo.SettingsActionButton {
                            id: renderButton
                            highlighted: true
                            Layout.minimumWidth: 70
                            enabled: root.stateData.canRender
                            text: KI18n.i18n("Render to File")
                            onClicked: root.render()
                        }
                        Wunjo.SettingsActionButton {
                            visible: !root.stateData.multi
                            enabled: root.stateData.canRender
                            Layout.minimumWidth: 70
                            text: KI18n.i18n("Generate Script")
                            onClicked: {
                                scriptName.text = root.backend.suggestedScript()
                                naming.open()
                            }
                        }
                        Item { Layout.fillWidth: true }
                        Wunjo.SettingsActionButton { text: KI18n.i18n("Close"); onClicked: root.close() }
                    }
                }
                Rectangle { visible: options.visible; Layout.fillHeight: true; implicitWidth: 1; color: root.palette.mid }
                Wunjo.RenderOptions {
                    id: options
                    backend: root.backend
                    visible: root.stateData.options
                    Layout.preferredWidth: Math.min(400, Math.max(342, root.width * 0.41), root.width - 392)
                    Layout.minimumWidth: 280
                    Layout.fillHeight: true
                }
            }
            Wunjo.RenderJobs { id: jobs; backend: root.backend; stored: false }
            Wunjo.RenderJobs {
                id: scripts
                backend: root.backend
                stored: true
                onDeleteScript: (row, name) => root.ask(KI18n.i18n("Delete Script"), KI18n.i18n("Delete %1?", name),
                                                       KI18n.i18n("Delete"), () => root.backend.removeScript(row))
            }
        }
    }

    Dialogs.FileDialog {
        id: chooseFile
        title: KI18n.i18n("Select output destination")
        fileMode: Dialogs.FileDialog.SaveFile
        options: Dialogs.FileDialog.DontConfirmOverwrite
        nameFilters: root.stateData.extension ? ["*." + root.stateData.extension] : []
        defaultSuffix: root.stateData.extension || ""
        onAccepted: root.backend.setValue("output", selectedFile.toString())
    }
    EditorDialog {
        id: question
        header: Label {
            text: question.title
            padding: 16
            bottomPadding: 0
            font.weight: Font.DemiBold
        }
        property string message
        property string acceptText
        property string alternative
        property var acceptAction
        property var otherAction
        anchors.centerIn: parent
        width: Math.min(480, root.width - 32)
        modal: true
        focus: true
        padding: 16
        contentItem: Label { text: question.message; wrapMode: Text.Wrap; textFormat: Text.PlainText }
        footer: DialogButtonBox {
            Wunjo.SettingsActionButton { text: question.acceptText; DialogButtonBox.buttonRole: DialogButtonBox.AcceptRole }
            Wunjo.SettingsActionButton {
                visible: !!question.alternative
                text: question.alternative
                onClicked: { question.close(); Qt.callLater(question.otherAction) }
            }
            Wunjo.SettingsActionButton { text: KI18n.i18n("Cancel"); DialogButtonBox.buttonRole: DialogButtonBox.RejectRole }
        }
        onAccepted: Qt.callLater(acceptAction)
    }
    EditorDialog {
        id: naming
        title: KI18n.i18n("Delayed Rendering")
        header: Label {
            text: naming.title
            padding: 16
            bottomPadding: 0
            font.weight: Font.DemiBold
        }
        anchors.centerIn: parent
        modal: true
        focus: true
        padding: 16
        width: 420
        standardButtons: Dialog.Ok | Dialog.Cancel
        contentItem: ColumnLayout {
            Label { text: KI18n.i18n("Select a name for this rendering.") }
            Wunjo.SettingsField {
                id: scriptName
                onAccepted: if (text.trim()) naming.accept()
            }
        }
        onOpened: { scriptName.forceActiveFocus(); scriptName.selectAll() }
        onAccepted: if (scriptName.text.trim()) root.render(scriptName.text)
    }
    Wunjo.RenderPresetEditor {
        id: editor
        backend: root.backend.editor
        transientParent: root
    }
}
