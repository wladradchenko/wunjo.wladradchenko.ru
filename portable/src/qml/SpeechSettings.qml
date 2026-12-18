/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Control {
    id: root

    required property var backend
    readonly property var preferences: backend.settings
    readonly property var report: backend.status
    readonly property int fieldHeight: Math.max(34, Math.ceil(metrics.height) + 10)
    readonly property int gutter: 14
    property bool editCustomFolder: false
    padding: 10

    SystemPalette { id: colors }
    FontMetrics { id: metrics; font: root.font }
    background: Rectangle { color: colors.window }

    function stringChoices(values) {
        return values.map(value => ({label: value.charAt(0).toUpperCase() + value.slice(1), value: value}))
    }

    function confirmPluginInstall() {
        const title = report.canUpdate ? KI18n.i18n("Update speech plugin") : KI18n.i18n("Install speech plugin")
        const buttonText = report.canUpdate ? KI18n.i18n("Update plugin") : KI18n.i18n("Install plugin")
        confirmation.ask(title, KI18n.i18n("Wunjo Make will download the Python packages needed for speech recognition. After installation, recognition works offline."),
                buttonText, () => backend.installDependencies())
    }

    function getVoskModels() {
        Qt.openUrlExternally("https://alphacephei.com/vosk/models")
    }

    function manageModels(recommended) {
        catalogList.currentIndex = 0
        modelManager.open()
        backend.loadCatalog(recommended)
    }

    function browse(location, folder) {
        if (folder) {
            folderPicker.currentFolder = location
            folderPicker.open()
        } else {
            filePicker.purpose = "python"
            filePicker.open()
        }
    }

    component FieldChoice: EditorComboBox {
        required property string setting
        Layout.fillWidth: true
        Layout.minimumWidth: 92
        implicitHeight: root.fieldHeight
        valueRole: "value"
        textRole: "label"
        currentIndex: indexOfValue(root.preferences[setting])
        onActivated: root.backend.setSetting(setting, currentValue)
    }

    component Tool: ToolButton {
        id: tool
        required property string symbol
        required property string label
        implicitWidth: root.fieldHeight
        implicitHeight: root.fieldHeight
        Accessible.name: label
        ToolTip.text: label
        ToolTip.visible: hovered
        ToolTip.delay: 520
        contentItem: Item {
            Kirigami.Icon {
                anchors.centerIn: parent
                width: 16
                height: 16
                source: tool.symbol
                color: tool.palette.buttonText
                isMask: true
            }
        }
    }

    component PathField: TextField {
        required property string setting
        Layout.fillWidth: true
        Layout.minimumWidth: 80
        implicitHeight: root.fieldHeight
        text: root.preferences[setting]
        selectByMouse: true
        onEditingFinished: root.backend.setSetting(setting, text)
    }

    component LocationRow: RowLayout {
        id: location
        required property string key
        required property string title
        readonly property var details: root.backend.locations[key] || ({})
        visible: (details.size || "").length > 0
        Layout.fillWidth: true

        Label {
            text: location.title
            Layout.preferredWidth: 118
            Layout.minimumWidth: 55
            Layout.fillWidth: true
            Layout.maximumWidth: 118
            wrapMode: Text.Wrap
        }
        Label {
            text: location.details.size || ""
        }
        Label {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            text: location.details.path || ""
            elide: Text.ElideMiddle
        }
        Tool {
            symbol: "folder-open"
            label: KI18n.i18n("Open folder")
            onClicked: root.backend.openFolder(location.details.path)
        }
    }

    component StatusNotice: SettingsNotice {
        visible: text.length > 0
        warning: !!root.report.warning
        positive: !!root.report.positive
        text: root.report.message || ""
    }

    contentItem: Item {
        id: viewport
        Flickable {
            id: scroller
            anchors.fill: parent
            anchors.rightMargin: root.gutter
            contentWidth: width
            contentHeight: body.implicitHeight
            boundsBehavior: Flickable.StopAtBounds
            flickableDirection: Flickable.VerticalFlick
            clip: true

            ColumnLayout {
                id: body
                width: scroller.width
                spacing: 12

                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    spacing: 10
                    enabled: !root.backend.busy
                    Flow {
                        id: engines
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        spacing: 6

                        Label {
                            text: KI18n.i18n("Speech engine")
                            width: implicitWidth + 225 > engines.width ? engines.width : Math.max(120, implicitWidth)
                            height: Math.max(implicitHeight, root.fieldHeight)
                            verticalAlignment: Text.AlignVCenter
                            wrapMode: Text.Wrap
                        }
                        RadioButton {
                            text: "Whisper"
                            checked: root.preferences.whisper
                            onClicked: root.backend.setSetting("whisper", true)
                        }
                        RadioButton {
                            text: "VOSK"
                            checked: !root.preferences.whisper
                            onClicked: root.backend.setSetting("whisper", false)
                        }
                    }

                    SettingsNotice {
                        visible: root.report.needsEnvironment && !root.backend.busy
                        text: KI18n.i18n("Install the speech plugin to set up Python for %1.", root.preferences.whisper ? "Whisper" : "VOSK")
                        actionText: KI18n.i18n("Install plugin")
                        actionIcon: "download"
                        onActionTriggered: root.confirmPluginInstall()
                    }

                    GridLayout {
                        id: options
                        readonly property bool stacked: scroller.width < 330
                        readonly property bool inlineActions: scroller.width > 310 + Math.max(modelsButton.implicitWidth, gpuButton.implicitWidth)
                        visible: root.preferences.whisper
                        Layout.fillWidth: true
                        columns: stacked ? 1 : inlineActions ? 3 : 2
                        columnSpacing: 8
                        rowSpacing: 6

                        Label { text: KI18n.i18n("Model"); Layout.preferredWidth: 110; wrapMode: Text.Wrap }
                        FieldChoice {
                            id: whisperModel
                            setting: "model"
                            model: root.stringChoices(root.backend.whisperModels)
                            Accessible.name: KI18n.i18n("Model")
                            currentIndex: count > 0 ? Math.max(0, indexOfValue(root.preferences.model)) : -1
                            displayText: count > 0 ? currentText : KI18n.i18n("No models installed")
                        }
                        SettingsActionButton {
                            id: modelsButton
                            Layout.columnSpan: options.inlineActions ? 1 : options.columns
                            Layout.alignment: Qt.AlignRight
                            Layout.minimumWidth: 0
                            Layout.maximumWidth: scroller.width
                            text: KI18n.i18n("Manage models")
                            enabled: !root.report.needsEnvironment
                            onClicked: root.manageModels("")
                        }

                        Label { text: KI18n.i18n("Language"); Layout.preferredWidth: 110; wrapMode: Text.Wrap }
                        FieldChoice {
                            setting: "language"
                            model: root.backend.languages
                            Accessible.name: KI18n.i18n("Language")
                            enabled: !String(whisperModel.currentValue ?? root.preferences.model).endsWith(".en")
                        }
                        Item { visible: options.inlineActions }

                        Label { text: KI18n.i18n("Device"); Layout.preferredWidth: 110; wrapMode: Text.Wrap }
                        FieldChoice { setting: "device"; model: root.backend.devices; Accessible.name: KI18n.i18n("Device") }
                        SettingsActionButton {
                            id: gpuButton
                            Layout.columnSpan: options.inlineActions ? 1 : options.columns
                            Layout.alignment: Qt.AlignRight
                            Layout.minimumWidth: 0
                            Layout.maximumWidth: scroller.width
                            text: KI18n.i18n("GPU Support")
                            enabled: !root.report.needsEnvironment
                            onClicked: {
                                cudaChoice.currentIndex = root.backend.recommendedCuda()
                                cudaDialog.open()
                            }
                        }

                        CheckBox {
                            Layout.columnSpan: options.columns
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            text: KI18n.i18n("Disable half precision (FP16)")
                            checked: root.preferences.disableFp16
                            onToggled: root.backend.setSetting("disableFp16", checked)
                        }
                        CheckBox {
                            Layout.columnSpan: options.columns
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            text: KI18n.i18n("Translate text to English")
                            checked: root.preferences.translate
                            enabled: (whisperModel.currentValue ?? root.preferences.model) !== "turbo"
                            onToggled: root.backend.setSetting("translate", checked)
                        }
                    }

                    SettingsNotice {
                        visible: root.preferences.whisper && !root.report.needsEnvironment && !root.backend.whisperModels.length
                        text: KI18n.i18n("Download a Whisper model to start recognizing speech. Recommended: %1.", root.backend.recommendedModel)
                        actionText: root.backend.recommendedModel === "turbo" ? KI18n.i18n("Download (1.4 GB)") : KI18n.i18n("Download (0.5 GB)")
                        actionIcon: "download"
                        onActionTriggered: root.manageModels(root.backend.recommendedModel)
                    }

                    ColumnLayout {
                        visible: !root.preferences.whisper
                        Layout.fillWidth: true
                        spacing: 7

                        CheckBox {
                            text: KI18n.i18n("Custom models folder")
                            id: customFolderToggle
                            checked: root.preferences.voskFolder.length > 0 || root.editCustomFolder
                            onToggled: {
                                root.editCustomFolder = checked
                                if (!checked)
                                    root.backend.setSetting("voskFolder", "")
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            enabled: customFolderToggle.checked
                            PathField {
                                setting: "voskFolder"
                                placeholderText: KI18n.i18n("Default models folder")
                                Accessible.name: KI18n.i18n("Models folder")
                            }
                            Tool {
                                symbol: "folder-open"
                                label: KI18n.i18n("Choose models folder")
                                onClicked: root.browse(root.preferences.voskFolder.length ? root.backend.folderUrl(root.preferences.voskFolder) : "", true)
                            }
                        }
                        ListView {
                            id: voskList
                            Layout.fillWidth: true
                            Layout.preferredHeight: Math.min(145, Math.max(70, contentHeight))
                            model: root.backend.voskModels
                            clip: true
                            focus: true
                            Rectangle {
                                parent: voskList
                                anchors.fill: parent
                                z: -1
                                radius: 4
                                color: colors.base
                                border.color: modelDrop.containsDrag ? colors.highlight : colors.mid
                            }
                            delegate: SettingsListItem {
                                required property string modelData
                                required property int index
                                width: voskList.width - root.gutter
                                height: 31
                                text: modelData
                                highlighted: voskList.currentIndex === index
                                onClicked: voskList.currentIndex = index
                            }
                            ScrollBar.vertical: ScrollBar { width: 10 }
                            DropArea {
                                id: modelDrop
                                anchors.fill: parent
                                onDropped: drop => {
                                    if (drop.hasUrls && drop.urls.length) {
                                        root.backend.addDictionary(drop.urls[0].toString())
                                        drop.acceptProposedAction()
                                    }
                                }
                            }
                            Label {
                                anchors.centerIn: parent
                                visible: !voskList.count
                                text: KI18n.i18n("Drop a VOSK model archive here")
                                color: colors.placeholderText
                            }
                        }
                        GridLayout {
                            columns: scroller.width < 560 ? 1 : 3
                            Layout.fillWidth: true
                            SettingsActionButton {
                                icon.name: "list-add"
                                text: KI18n.i18n("Add model")
                                onClicked: {
                                    dictionaryPath.text = ""
                                    dictionaryDialog.open()
                                }
                            }
                            SettingsActionButton {
                                readonly property string selected: root.backend.voskModels[voskList.currentIndex] ?? ""
                                icon.name: "edit-delete"
                                text: KI18n.i18n("Remove model")
                                enabled: selected.length > 0 && !root.preferences.voskFolder.length
                                onClicked: {
                                    const model = selected
                                    confirmation.ask(KI18n.i18n("Remove VOSK model"),
                                                 KI18n.i18n("The model %1 will be deleted from disk. To use it again, add its model archive.", model),
                                                 KI18n.i18n("Remove model"), () => root.backend.removeDictionary(model), true)
                                }
                            }
                            SettingsActionButton {
                                visible: voskList.count > 0
                                text: KI18n.i18n("Get VOSK models")
                                onClicked: root.getVoskModels()
                            }
                        }
                        SettingsNotice {
                            visible: !voskList.count
                            text: KI18n.i18n("Download a VOSK model archive, then drop it here or use Add model.")
                            actionText: KI18n.i18n("Get VOSK models")
                            actionIcon: "download"
                            onActionTriggered: root.getVoskModels()
                        }
                        SettingsNotice {
                            visible: voskList.count > 0 && root.preferences.voskFolder.length > 0
                            text: KI18n.i18n("To remove a model in your custom folder, open the folder and delete the model there.")
                            actionText: KI18n.i18n("Open folder")
                            actionIcon: "folder-open"
                            onActionTriggered: root.backend.openFolder(root.preferences.voskFolder)
                        }
                    }

                    LocationRow { key: "whisper"; title: "Whisper"; visible: root.preferences.whisper && (details.size || "").length > 0 }
                    LocationRow { key: "vosk"; title: "VOSK"; visible: !root.preferences.whisper && (details.size || "").length > 0 }
                    LocationRow { key: "translation"; title: "SeamlessM4T"; visible: root.preferences.whisper && (details.size || "").length > 0 }
                    LocationRow { key: "python"; title: KI18n.i18n("Plugin size"); visible: !root.preferences.systemPython && (details.size || "").length > 0 }

                    Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: colors.mid }

                    CheckBox {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        text: KI18n.i18n("Use system packages only")
                        checked: root.preferences.systemPython
                        onToggled: root.backend.setSetting("systemPython", checked)
                    }

                    SettingsNotice {
                        visible: root.preferences.systemPython
                        warning: true
                        text: KI18n.i18n("Install these packages yourself in the selected Python environment: %1. Then click Check configuration.", root.report.dependencies || "")
                    }
                    RowLayout {
                        visible: root.preferences.systemPython
                        Layout.fillWidth: true
                        PathField {
                            setting: "python"
                            Accessible.name: KI18n.i18n("Python interpreter")
                            placeholderText: KI18n.i18n("Python interpreter")
                        }
                        Tool {
                            symbol: "document-open"
                            label: KI18n.i18n("Choose Python interpreter")
                            onClicked: root.browse("", false)
                        }
                    }
                    GridLayout {
                        columns: scroller.width < 620 ? 1 : 2
                        visible: !root.preferences.systemPython
                        Layout.fillWidth: true
                        SettingsActionButton {
                            Layout.minimumWidth: 0
                            Layout.maximumWidth: scroller.width
                            visible: root.preferences.whisper
                            text: root.backend.seamlessInstalled ? KI18n.i18n("Multilingual translation installed")
                                                                : KI18n.i18n("Install multilingual translation")
                            enabled: !root.backend.seamlessInstalled && !root.report.needsEnvironment
                            onClicked: confirmation.ask(KI18n.i18n("Install multilingual translation"),
                                                    KI18n.i18n("The SeamlessM4T model and its Python packages require a download of about 10 GB."),
                                                    KI18n.i18n("Install"), () => root.backend.installSeamless())
                        }
                        SettingsActionButton {
                            visible: root.preferences.whisper && !root.report.needsEnvironment && !!(root.backend.locations.python || {}).size
                            icon.name: "edit-delete"
                            text: KI18n.i18n("Uninstall plugin")
                            onClicked: confirmation.ask(KI18n.i18n("Uninstall speech plugin"),
                                                    KI18n.i18n("This deletes the speech plugin’s Python packages from %1. Downloaded models stay on disk. Reinstall the plugin to use speech recognition again.",
                                                              root.backend.locations.python.path),
                                                    KI18n.i18n("Uninstall plugin"), () => root.backend.uninstallWhisper(), true)
                        }
                    }
                }

                StatusNotice {}
                RowLayout {
                    visible: root.backend.busy
                    Layout.fillWidth: true
                    ProgressBar {
                        Layout.fillWidth: true
                        from: 0
                        to: 100
                        value: Math.max(0, root.report.progress)
                        indeterminate: root.report.progress < 0
                        Accessible.name: KI18n.i18n("Speech plugin progress")
                    }
                    Label {
                        visible: root.report.progress >= 0
                        text: KI18n.i18n("%1%", root.report.progress || 0)
                    }
                    Tool {
                        symbol: "process-stop"
                        label: KI18n.i18n("Cancel operation")
                        enabled: root.report.canAbort
                        onClicked: root.backend.abort()
                    }
                }

                GridLayout {
                    columns: scroller.width < 580 ? 1 : 4
                    Layout.fillWidth: true
                    SettingsActionButton {
                        text: KI18n.i18n("Check configuration")
                        icon.name: "view-refresh"
                        enabled: !root.backend.busy
                        onClicked: root.backend.checkConfig()
                    }
                    SettingsActionButton {
                        visible: !root.report.needsEnvironment && (root.report.canInstall || root.report.canUpdate)
                        text: root.report.canUpdate ? KI18n.i18n("Update plugin") : KI18n.i18n("Install plugin")
                        icon.name: "download"
                        enabled: !root.backend.busy
                        onClicked: root.confirmPluginInstall()
                    }
                    Item { visible: scroller.width >= 580; Layout.fillWidth: true }
                    Button {
                        text: KI18n.i18n("Show log")
                        visible: root.backend.log.length > 0
                        onClicked: logDialog.open()
                    }
                }
            }

            ScrollBar.vertical: ScrollBar {
                parent: viewport
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                anchors.right: parent.right
                width: 10
                policy: ScrollBar.AsNeeded
            }
        }
    }

    SettingsConfirmation { id: confirmation }

    EditorDialog {
        id: cudaDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(420, root.width - 20)
        modal: true
        title: KI18n.i18n("GPU Support")
        standardButtons: Dialog.Cancel
        contentItem: ColumnLayout {
            spacing: 8
            Label {
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: KI18n.i18n("Select the CUDA version supported by your NVIDIA driver.")
            }
            EditorComboBox { id: cudaChoice; Layout.fillWidth: true; model: ["11.8", "12.4", "12.6", "12.8"] }
            Button {
                Layout.alignment: Qt.AlignRight
                text: KI18n.i18n("Install GPU Support")
                enabled: cudaChoice.currentIndex >= 0
                onClicked: {
                    const selected = cudaChoice.currentIndex
                    cudaDialog.close()
                    confirmation.ask(KI18n.i18n("Install GPU support"),
                                 KI18n.i18n("Install the packages for CUDA %1. Use this when automatic detection fails.", cudaChoice.currentText),
                                 KI18n.i18n("Install"), () => root.backend.installCuda(selected))
                }
            }
        }
    }

    EditorDialog {
        id: dictionaryDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(480, root.width - 20)
        modal: true
        title: KI18n.i18n("Add VOSK model")
        standardButtons: Dialog.Cancel
        contentItem: ColumnLayout {
            Label {
                Layout.fillWidth: true
                text: KI18n.i18n("Choose a downloaded VOSK model archive or paste its direct download URL.")
                wrapMode: Text.WordWrap
            }
            RowLayout {
                Layout.fillWidth: true
                TextField {
                    id: dictionaryPath
                    Layout.fillWidth: true
                    placeholderText: KI18n.i18n("Archive path or download URL")
                    Accessible.name: placeholderText
                    selectByMouse: true
                    onAccepted: addDictionaryButton.clicked()
                }
                Tool {
                    symbol: "document-open"
                    label: KI18n.i18n("Choose archive")
                    onClicked: {
                        filePicker.purpose = "archive"
                        filePicker.open()
                    }
                }
            }
            SettingsActionButton {
                id: addDictionaryButton
                Layout.alignment: Qt.AlignRight
                text: KI18n.i18n("Add model")
                icon.name: "list-add"
                enabled: dictionaryPath.text.trim().length > 0
                onClicked: {
                    dictionaryDialog.close()
                    root.backend.addDictionary(dictionaryPath.text)
                }
            }
        }
    }

    EditorDialog {
        id: modelManager
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(510, root.width - 20)
        height: Math.min(440, root.height - 20)
        modal: true
        title: KI18n.i18n("Manage Whisper Models")
        standardButtons: Dialog.Close

        contentItem: ColumnLayout {
            spacing: 8
            ListView {
                id: catalogList
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                model: root.backend.catalog
                delegate: SettingsListItem {
                    required property var modelData
                    required property int index
                    width: catalogList.width - root.gutter
                    height: 34
                    onClicked: catalogList.currentIndex = index
                    highlighted: catalogList.currentIndex === index
                    text: modelData.label + (!modelData.available && !modelData.installed ? " — " + KI18n.i18n("Needs a graphics card")
                                                                                          : (modelData.installed ? " — " + KI18n.i18n("Installed") : ""))
                }
                ScrollBar.vertical: ScrollBar { width: 10 }
            }
            StatusNotice {}
            RowLayout {
                id: modelActions
                readonly property var selected: root.backend.catalog[catalogList.currentIndex] || ({})
                Layout.fillWidth: true
                ProgressBar {
                    visible: root.backend.busy
                    Layout.fillWidth: true
                    from: 0
                    to: 100
                    value: Math.max(0, root.report.progress)
                    indeterminate: root.report.progress < 0
                }
                Button {
                    visible: root.backend.busy
                    enabled: root.report.canAbort
                    text: KI18n.i18n("Cancel operation")
                    onClicked: root.backend.abort()
                }
                Button {
                    visible: !root.backend.busy && !!modelActions.selected.installed
                    text: KI18n.i18n("Verify")
                    onClicked: root.backend.verifyModel(modelActions.selected.name)
                }
                Item { Layout.fillWidth: !root.backend.busy }
                SettingsActionButton {
                    visible: !root.backend.busy
                    enabled: !!modelActions.selected.name && (modelActions.selected.installed || modelActions.selected.available)
                    text: modelActions.selected.installed ? KI18n.i18n("Remove model") : KI18n.i18n("Download model")
                    icon.name: modelActions.selected.installed ? "edit-delete" : "download"
                    onClicked: {
                        const model = modelActions.selected
                        if (model.installed)
                            confirmation.ask(KI18n.i18n("Remove Whisper model"),
                                         KI18n.i18n("The model %1 will be deleted from disk. To use it again, download it from Manage models.", model.label),
                                         KI18n.i18n("Remove model"), () => root.backend.removeModel(model.name), true)
                        else
                            root.backend.downloadModel(model.name)
                    }
                }
            }
        }
    }

    EditorDialog {
        id: logDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(510, root.width - 20)
        height: Math.min(390, root.height - 20)
        modal: true
        title: KI18n.i18n("Speech plugin log")
        standardButtons: Dialog.Close
        contentItem: ScrollView {
            clip: true
            rightPadding: root.gutter
            TextArea {
                text: root.backend.log
                selectByMouse: true
                readOnly: true
                wrapMode: TextEdit.Wrap
            }
        }
    }

    Dialogs.FolderDialog {
        id: folderPicker
        title: KI18n.i18n("Choose models folder")
        options: Dialogs.FolderDialog.DontUseNativeDialog
        onAccepted: root.backend.setSetting("voskFolder", root.backend.localPath(selectedFolder))
    }
    Dialogs.FileDialog {
        id: filePicker
        property string purpose: "python"
        title: purpose === "python" ? KI18n.i18n("Choose Python interpreter") : KI18n.i18n("Choose VOSK model archive")
        options: Dialogs.FileDialog.DontUseNativeDialog
        nameFilters: purpose === "archive" ? [KI18n.i18n("Model archives (*.zip *.tar *.tar.gz *.tar.bz2 *.tar.xz *.tgz)")] : []
        onAccepted: {
            if (purpose === "python")
                root.backend.setSetting("python", root.backend.localPath(selectedFile))
            else
                dictionaryPath.text = root.backend.localPath(selectedFile)
        }
    }
}
