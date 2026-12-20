/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n

SettingsScrollView {
    id: root
    required property var backend
    readonly property var details: backend.info
    readonly property var installedVariants: backend.variants.filter(row => row.ready).map(row => ({label: row.label, value: row.id}))
    readonly property bool downloading: Object.keys(backend.transfers).length > 0
    property string fileKey: ""
    onBackendChanged: {
        if (keyEdit) {
            keyEdit.clear()
            fileKey = ""
            confirmation.close()
            parameterFile.close()
            variantsDialog.close()
            cudaDialog.close()
            aboutDialog.close()
            licenseDialog.close()
        }
    }

    component TransferRow: ColumnLayout {
        id: transferRow
        required property var entry
        property bool canRemove: false
        readonly property var job: root.backend.transfers[entry.key]
        Layout.fillWidth: true
        spacing: 4
        RowLayout {
            Layout.fillWidth: true
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 50
                text: transferRow.entry.label
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
            }
            Label {
                visible: text.length > 0
                text: transferRow.job ? KI18n.i18n("%1%", transferRow.job.progress)
                                      : (transferRow.entry.blocker || transferRow.entry.status || transferRow.entry.size || "")
                textFormat: Text.PlainText
                wrapMode: Text.WordWrap
                Layout.maximumWidth: 160
            }
            SettingsActionButton {
                visible: !!transferRow.job
                icon.name: transferRow.job?.paused ? "media-playback-start" : "media-playback-pause"
                text: transferRow.job?.paused ? KI18n.i18n("Resume") : KI18n.i18n("Pause")
                onClicked: root.backend.pauseDownload(transferRow.entry.key)
            }
            SettingsActionButton {
                visible: !!transferRow.job || (!transferRow.entry.ready && transferRow.entry.downloadable)
                icon.name: transferRow.job ? "process-stop" : "download"
                text: transferRow.job ? KI18n.i18n("Cancel") : transferRow.entry.resume ? KI18n.i18n("Continue") : KI18n.i18n("Download")
                onClicked: transferRow.job ? root.backend.cancelDownload(transferRow.entry.key) : root.backend.startDownload(transferRow.entry.key)
            }
            SettingsActionButton {
                visible: transferRow.canRemove && transferRow.entry.ready
                enabled: !root.downloading
                icon.name: "edit-delete"
                text: KI18n.i18n("Remove model")
                onClicked: {
                    const row = transferRow.entry
                    confirmation.ask(KI18n.i18n("Remove model"), KI18n.i18n("Delete the files used only by %1?", row.label),
                                     KI18n.i18n("Remove model"), () => root.backend.removeVariant(row.id), true)
                }
            }
        }
        Label {
            Layout.fillWidth: true
            visible: text.length > 0
            text: transferRow.job?.detail || transferRow.entry.note || ""
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
        }
        ProgressBar {
            Layout.fillWidth: true
            visible: !!transferRow.job
            from: 0
            to: 100
            value: transferRow.job?.progress ?? 0
        }
    }

    RowLayout {
        Layout.fillWidth: true
        Item { Layout.fillWidth: true }
        SettingsActionButton {
            visible: !!root.details.updateUrl
            icon.name: "download"
            text: KI18n.i18n("Update")
            onClicked: root.backend.openLink(root.details.updateUrl)
        }
        SettingsActionButton {
            icon.name: "help-about"
            text: KI18n.i18n("About")
            onClicked: aboutDialog.open()
        }
    }

    RowLayout {
        Layout.fillWidth: true
        visible: root.backend.requirements.length > 0
        Label { text: KI18n.i18n("Device"); Layout.preferredWidth: 118 }
        EditorComboBox {
            wheelEnabled: false
            Layout.fillWidth: true
            implicitHeight: 34
            model: root.backend.devices
            textRole: "label"
            valueRole: "value"
            currentValue: root.details.device
            Accessible.name: KI18n.i18n("Device")
            onActivated: root.backend.setDevice(currentValue)
        }
        SettingsActionButton {
            text: KI18n.i18n("GPU Support")
            enabled: root.backend.environment.state.installed && !root.backend.environment.state.busy
            onClicked: {
                cudaChoice.currentIndex = root.backend.requirements.findIndex(option => option.supported)
                cudaDialog.open()
            }
        }
    }

    PluginEnvironmentPane { environment: root.backend.environment }

    RowLayout {
        Layout.fillWidth: true
        visible: root.backend.variants.length > 0
        Label { text: KI18n.i18n("Model"); Layout.preferredWidth: 118 }
        EditorComboBox {
            wheelEnabled: false
            Layout.fillWidth: true
            implicitHeight: 34
            model: root.installedVariants
            textRole: "label"
            valueRole: "value"
            currentValue: root.details.variant
            Accessible.name: KI18n.i18n("Model")
            displayText: count > 0 ? currentText : KI18n.i18n("No models installed")
            onActivated: root.backend.setVariant(currentValue)
        }
        SettingsActionButton {
            text: KI18n.i18n("Manage models")
            visible: root.installedVariants.length > 0
            onClicked: variantsDialog.open()
        }
    }
    SettingsNotice {
        visible: root.backend.variants.length > 0 && !root.installedVariants.length && !root.downloading
        text: root.details.recommended ? KI18n.i18n("Install a model to use this plugin. Recommended: %1.", root.details.recommended)
                                      : KI18n.i18n("Install a model to use this plugin.")
        actionText: KI18n.i18n("Manage models")
        actionIcon: "download"
        onActionTriggered: variantsDialog.open()
    }
    Repeater {
        model: root.backend.modelRows
        delegate: ColumnLayout {
            id: modelRow
            required property var modelData
            required property int index
            Layout.fillWidth: true
            Label {
                visible: modelRow.index === 0 || root.backend.modelRows[modelRow.index - 1].group !== modelRow.modelData.group
                text: modelRow.modelData.group
                textFormat: Text.PlainText
                font.bold: true
            }
            TransferRow { entry: modelRow.modelData }
        }
    }
    SettingsNotice {
        visible: text.length > 0
        warning: true
        text: root.backend.modelMessage
    }
    RowLayout {
        Layout.fillWidth: true
        visible: root.backend.variants.length > 0 || root.backend.modelRows.length > 0
        SettingsActionButton {
            icon.name: "folder-open"
            text: KI18n.i18n("Open models folder")
            onClicked: root.backend.openModelsFolder()
        }
        SettingsActionButton {
            icon.name: "edit-delete"
            text: KI18n.i18n("Delete all models")
            enabled: !root.downloading
            onClicked: confirmation.ask(KI18n.i18n("Delete all models"), KI18n.i18n("Delete the downloaded models for %1?", root.details.name),
                                         KI18n.i18n("Delete all models"), () => root.backend.removeAllModels(), true)
        }
    }

    ColumnLayout {
        Layout.fillWidth: true
        visible: !!root.details.provider
        Flow {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            spacing: 6
            visible: !!root.details.browserSignIn && !root.details.keyStored
            enabled: !root.details.accountPending && !root.backend.environment.state.busy
                     && (!root.backend.environment.state.required || root.backend.environment.state.ready)
            SettingsActionButton {
                width: Math.min(implicitWidth, parent.width)
                text: KI18n.i18n("Connect to %1", root.details.provider)
                onClicked: root.backend.requestAccount(false)
            }
            SettingsActionButton {
                width: Math.min(implicitWidth, parent.width)
                text: KI18n.i18n("Disconnect account")
                onClicked: confirmation.ask(KI18n.i18n("Disconnect account"),
                    KI18n.i18n("Remove the browser sign-in for %1 on this device? Manual keys are kept.", root.details.provider),
                    KI18n.i18n("Disconnect account"), () => root.backend.requestAccount(true), true)
            }
        }
        Label {
            Layout.fillWidth: true
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
            visible: !!text
            text: root.details.accountMessage || ""
        }
        Label { text: KI18n.i18n("%1 API key", root.details.provider); font.bold: true }
        RowLayout {
            Layout.fillWidth: true
            TextField {
                id: keyEdit
                Layout.fillWidth: true
                implicitHeight: 34
                echoMode: TextInput.Password
                selectByMouse: true
                placeholderText: root.details.keyStored ? KI18n.i18n("Key saved. Enter a new one to replace it.") : KI18n.i18n("Paste your API key")
                Accessible.name: KI18n.i18n("API key")
                onAccepted: saveKeyButton.clicked()
            }
            SettingsActionButton {
                id: saveKeyButton
                text: KI18n.i18n("Save key")
                enabled: keyEdit.text.trim().length > 0
                onClicked: {
                    if (keyEdit.text.trim().length > 0) {
                        root.backend.saveKey(keyEdit.text)
                        keyEdit.clear()
                    }
                }
            }
        }
        RowLayout {
            SettingsActionButton {
                visible: !!root.details.signupUrl
                text: KI18n.i18n("Get a key")
                onClicked: root.backend.openLink(root.details.signupUrl)
            }
            SettingsActionButton {
                visible: root.details.keyStored
                icon.name: "edit-delete"
                text: KI18n.i18n("Remove key")
                onClicked: confirmation.ask(KI18n.i18n("Remove API key"), KI18n.i18n("Remove the saved key for %1?", root.details.provider),
                                             KI18n.i18n("Remove key"), () => root.backend.saveKey(""), true)
            }
        }
    }

    Repeater {
        model: root.backend.parameters
        delegate: ColumnLayout {
            id: parameterRow
            required property var modelData
            required property int index
            Layout.fillWidth: true
            Label {
                visible: parameterRow.index === 0 || root.backend.parameters[parameterRow.index - 1].group !== parameterRow.modelData.group
                text: parameterRow.modelData.group || KI18n.i18n("Parameters")
                textFormat: Text.PlainText
                font.bold: true
            }
            RowLayout {
                Layout.fillWidth: true
                Label {
                    text: parameterRow.modelData.label
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                    Layout.preferredWidth: 180
                    Layout.minimumWidth: 100
                }
                Loader {
                    Layout.fillWidth: true
                    sourceComponent: {
                        switch (parameterRow.modelData.type) {
                        case "bool": return booleanEditor
                        case "enum": return enumEditor
                        case "number": return numericEditor
                        default: return textEditor
                        }
                    }
                }
            }
            Component {
                id: booleanEditor
                CheckBox {
                    checked: !!parameterRow.modelData.value
                    Accessible.name: parameterRow.modelData.label
                    onToggled: root.backend.saveParameter(parameterRow.modelData.key, checked)
                }
            }
            Component {
                id: enumEditor
                EditorComboBox {
                    wheelEnabled: false
                    implicitHeight: 34
                    model: parameterRow.modelData.options
                    currentValue: parameterRow.modelData.value
                    Accessible.name: parameterRow.modelData.label
                    onActivated: root.backend.saveParameter(parameterRow.modelData.key, currentText)
                }
            }
            Component {
                id: numericEditor
                RowLayout {
                    TextField {
                        id: number
                        Layout.fillWidth: true
                        Layout.minimumWidth: 80
                        implicitHeight: 34
                        text: Number(parameterRow.modelData.value).toLocaleString(Qt.locale(), 'g', 12)
                        selectByMouse: true
                        Accessible.name: parameterRow.modelData.label
                        validator: DoubleValidator {
                            bottom: Math.min(parameterRow.modelData.min, parameterRow.modelData.max)
                            top: Math.max(parameterRow.modelData.min, parameterRow.modelData.max)
                        }
                        onEditingFinished: {
                            if (acceptableInput)
                                root.backend.saveParameter(parameterRow.modelData.key, Number.fromLocaleString(Qt.locale(), text))
                            else
                                text = Number(parameterRow.modelData.value).toLocaleString(Qt.locale(), 'g', 12)
                        }
                    }
                    SettingsActionButton {
                        text: "−"
                        Accessible.name: KI18n.i18n("Decrease %1", parameterRow.modelData.label)
                        onClicked: root.backend.saveParameter(parameterRow.modelData.key, parameterRow.modelData.value - parameterRow.modelData.step)
                    }
                    SettingsActionButton {
                        text: "+"
                        Accessible.name: KI18n.i18n("Increase %1", parameterRow.modelData.label)
                        onClicked: root.backend.saveParameter(parameterRow.modelData.key, parameterRow.modelData.value + parameterRow.modelData.step)
                    }
                }
            }
            Component {
                id: textEditor
                RowLayout {
                    TextField {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 80
                        implicitHeight: 34
                        text: String(parameterRow.modelData.value ?? "")
                        Accessible.name: parameterRow.modelData.label
                        selectByMouse: true
                        onEditingFinished: root.backend.saveParameter(parameterRow.modelData.key, text)
                    }
                    SettingsActionButton {
                        visible: parameterRow.modelData.type === "file"
                        icon.name: "document-open"
                        text: KI18n.i18n("Browse…")
                        onClicked: {
                            root.fileKey = parameterRow.modelData.key
                            parameterFile.nameFilters = parameterRow.modelData.filter ? parameterRow.modelData.filter.split(";;") : []
                            parameterFile.open()
                        }
                    }
                }
            }
        }
    }

    SettingsConfirmation { id: confirmation }
    Dialogs.FileDialog {
        id: parameterFile
        title: KI18n.i18n("Select file")
        options: Dialogs.FileDialog.DontUseNativeDialog
        onAccepted: root.backend.chooseFile(root.fileKey, selectedFile)
    }

    EditorDialog {
        id: variantsDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(600, parent.width - 20)
        height: Math.min(440, parent.height - 20)
        modal: true
        title: KI18n.i18n("Manage models")
        standardButtons: Dialog.Close
        contentItem: SettingsScrollView {
            padding: 4
            Repeater {
                model: root.backend.variants
                delegate: TransferRow {
                    required property var modelData
                    entry: modelData
                    canRemove: true
                }
            }
            SettingsNotice {
                visible: text.length > 0
                warning: true
                text: root.backend.modelMessage
            }
        }
    }
    EditorDialog {
        id: cudaDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(440, parent.width - 20)
        modal: true
        title: KI18n.i18n("GPU Support")
        standardButtons: Dialog.Cancel
        contentItem: ColumnLayout {
            Label {
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: KI18n.i18n("Select the CUDA version supported by your NVIDIA driver. Use this when automatic detection fails.")
            }
            EditorComboBox {
                wheelEnabled: false
                id: cudaChoice
                Layout.fillWidth: true
                model: root.backend.requirements
                textRole: "label"
                valueRole: "value"
                displayText: currentIndex >= 0 ? currentText : KI18n.i18n("Choose a CUDA version")
            }
            SettingsActionButton {
                Layout.alignment: Qt.AlignRight
                text: KI18n.i18n("Install GPU support")
                icon.name: "download"
                enabled: cudaChoice.currentIndex >= 0
                onClicked: {
                    const file = cudaChoice.currentValue
                    cudaDialog.close()
                    confirmation.ask(KI18n.i18n("Install GPU support"), KI18n.i18n("Reinstall the Python packages for the selected CUDA version?"),
                                     KI18n.i18n("Install"), () => root.backend.useRequirements(file))
                }
            }
        }
    }
    EditorDialog {
        id: aboutDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(530, parent.width - 20)
        height: Math.min(420, parent.height - 20)
        modal: true
        title: KI18n.i18n("About %1", root.details.name)
        standardButtons: Dialog.Close
        contentItem: SettingsScrollView {
            padding: 4
            Label {
                Layout.fillWidth: true
                text: root.details.about
                wrapMode: Text.Wrap
                textFormat: Text.RichText
            }
            SettingsActionButton {
                visible: !!root.details.homepage
                text: KI18n.i18n("Open website")
                onClicked: root.backend.openLink(root.details.homepage)
            }
            SettingsActionButton {
                visible: !!root.details.contact
                text: KI18n.i18n("Contact the author")
                onClicked: root.backend.openLink("mailto:" + root.details.contact)
            }
            SettingsActionButton {
                visible: !!root.backend.licenseText
                text: KI18n.i18n("View license")
                onClicked: licenseDialog.open()
            }
        }
    }
    SettingsLogDialog {
        id: licenseDialog
        title: KI18n.i18n("License")
        logText: root.backend.licenseText
    }
}
