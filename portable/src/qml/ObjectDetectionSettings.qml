/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n

Control {
    id: root
    required property var backend
    readonly property var preferences: backend.settings
    readonly property var report: backend.status
    readonly property int fieldHeight: Math.max(34, Math.ceil(metrics.height) + 10)
    readonly property int gutter: 14
    readonly property int labelWidth: Math.max(118, Math.ceil(metrics.advanceWidth(KI18n.i18n("Models folder"))))
    readonly property bool compact: scroller.width < labelWidth + 390
    padding: 10

    FontMetrics { id: metrics; font: root.font }
    SystemPalette { id: colors }
    background: Rectangle { color: colors.window }

    component Field: EditorComboBox {
        required property string setting
        Layout.fillWidth: true
        Layout.minimumWidth: 80
        implicitHeight: root.fieldHeight
        valueRole: "value"
        textRole: "label"
        currentValue: root.preferences[setting]
        onActivated: root.backend.setSetting(setting, currentValue)
    }

    component Location: RowLayout {
        id: location
        required property string title
        required property string path
        required property string size
        Layout.fillWidth: true
        visible: path.length > 0

        spacing: 8
        Label { text: location.title; Layout.preferredWidth: root.labelWidth; wrapMode: Text.Wrap }
        Label { text: location.size }
        Label {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            text: location.path
            elide: Text.ElideMiddle
            textFormat: Text.PlainText
        }
        ToolButton {
            implicitWidth: root.fieldHeight
            implicitHeight: root.fieldHeight
            icon.name: "folder-open"
            icon.width: 16
            icon.height: 16
            icon.color: palette.buttonText
            Accessible.name: KI18n.i18n("Open folder")
            ToolTip.visible: hovered
            ToolTip.text: Accessible.name
            onClicked: root.backend.openFolder(location.path)
        }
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

                SettingsNotice {
                    visible: root.report.canInstall && !root.report.busy
                    warning: root.report.hasEnvironment
                    text: root.report.hasEnvironment ? KI18n.i18n("Set up the missing Python packages for Object Detection.")
                                                     : KI18n.i18n("Install the plugin to set up Python for Object Detection.")
                    actionIcon: "download"
                    actionText: KI18n.i18n("Install plugin")
                    onActionTriggered: confirmation.ask(KI18n.i18n("Install Object Detection"),
                                                       KI18n.i18n("Wunjo Make will download the Python packages and, if needed, the smallest SAM 2.1 model. Object Detection then works offline."),
                                                       KI18n.i18n("Install plugin"), () => root.backend.installPlugin())
                }

                GridLayout {
                    Layout.fillWidth: true
                    columns: root.compact ? 2 : 3
                    columnSpacing: 8
                    rowSpacing: 6
                    enabled: !root.report.busy

                    Label { text: KI18n.i18n("Model"); Layout.preferredWidth: root.labelWidth }
                    Field {
                        setting: "model"
                        model: root.backend.models
                        displayText: currentIndex >= 0 ? currentText
                                                       : count ? KI18n.i18n("Select a model") : KI18n.i18n("No models installed")
                        Accessible.name: KI18n.i18n("Model")
                    }
                    SettingsActionButton {
                        Layout.column: root.compact ? 1 : 2
                        id: downloadButton
                        Layout.row: root.compact ? 1 : 0
                        Layout.preferredWidth: Math.max(downloadButton.implicitWidth, gpuButton.implicitWidth)
                        text: KI18n.i18n("Download models")
                        icon.name: "download"
                        enabled: root.report.ready
                        onClicked: {
                            modelDialog.selected = []
                            modelDialog.open()
                        }
                    }

                    Label { text: KI18n.i18n("Device") }
                    Field {
                        setting: "device"
                        model: root.backend.devices
                        Accessible.name: KI18n.i18n("Device")
                    }
                    SettingsActionButton {
                        Layout.column: root.compact ? 1 : 2
                        id: gpuButton
                        Layout.row: root.compact ? 3 : 1
                        Layout.preferredWidth: Math.max(downloadButton.implicitWidth, gpuButton.implicitWidth)
                        text: KI18n.i18n("GPU Support")
                        enabled: root.report.ready
                        ToolTip.visible: hovered
                        ToolTip.text: KI18n.i18n("Install GPU support if your NVIDIA device does not appear in the list.")
                        onClicked: {
                            cudaChoice.currentIndex = root.backend.recommendedCuda
                            cudaDialog.open()
                        }
                    }

                    CheckBox {
                        Layout.row: root.compact ? 4 : 2
                        Layout.column: 1
                        Layout.columnSpan: root.compact ? 1 : 2
                        leftPadding: 0
                        text: KI18n.i18n("Offload video to CPU")
                        checked: root.preferences.offload
                        ToolTip.visible: hovered
                        ToolTip.text: KI18n.i18n("Use less graphics memory by keeping video frames in system memory.")
                        onToggled: root.backend.setSetting("offload", checked)
                    }
                }

                SettingsNotice {
                    visible: root.report.ready && root.backend.models.length === 0 && !root.report.message
                    text: KI18n.i18n("Download a SAM 2.1 model to start detecting objects.")
                }

                Location {
                    title: KI18n.i18n("Models folder")
                    path: root.backend.storage.models?.path ?? ""
                    size: root.backend.storage.models?.size ?? ""
                }
                Location {
                    id: pythonStorage
                    title: KI18n.i18n("Plugin size")
                    path: root.backend.storage.environment?.path ?? ""
                    size: root.backend.storage.environment?.size ?? ""
                    visible: !root.preferences.systemPython && root.report.hasEnvironment && path.length > 0
                }
                RowLayout {
                    Layout.fillWidth: true
                    enabled: !root.report.busy
                    SettingsActionButton {
                        visible: root.backend.models.length > 0
                        text: KI18n.i18n("Delete all models")
                        icon.name: "edit-delete"
                        onClicked: confirmation.ask(KI18n.i18n("Delete Object Detection models"),
                                                   KI18n.i18n("All downloaded Object Detection models will be deleted from disk. Use Download models to install them again."),
                                                   KI18n.i18n("Delete all models"), () => root.backend.removeModels(), true)
                    }
                    Item { Layout.fillWidth: true }
                    SettingsActionButton {
                        visible: pythonStorage.visible
                        text: KI18n.i18n("Repair Python")
                        icon.name: "view-refresh"
                        onClicked: confirmation.ask(KI18n.i18n("Repair the Python environment"),
                                                   KI18n.i18n("Use this if Object Detection fails after a Python update. The repair updates the environment in %1.", pythonStorage.path),
                                                   KI18n.i18n("Repair Python"), () => root.backend.repairPlugin())
                    }
                    SettingsActionButton {
                        visible: pythonStorage.visible
                        text: KI18n.i18n("Uninstall plugin")
                        icon.name: "edit-delete"
                        onClicked: confirmation.ask(KI18n.i18n("Uninstall Object Detection"),
                                                   KI18n.i18n("This deletes the Python environment from %1. Downloaded models stay on disk. Reinstall the plugin to use Object Detection again.", pythonStorage.path),
                                                   KI18n.i18n("Uninstall plugin"), () => root.backend.uninstallPlugin(), true)
                    }
                }

                Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: colors.mid }

                CheckBox {
                    leftPadding: 0
                    text: KI18n.i18n("Use system packages only")
                    checked: root.preferences.systemPython
                    enabled: !root.report.busy
                    onToggled: root.backend.setSetting("systemPython", checked)
                }
                SettingsNotice {
                    visible: root.preferences.systemPython
                    warning: true
                    text: KI18n.i18n("Install these packages in the selected Python environment: %1. Then click Check configuration.", root.backend.dependencies)
                }
                RowLayout {
                    Layout.fillWidth: true
                    visible: root.preferences.systemPython
                    enabled: !root.report.busy
                    TextField {
                        Layout.fillWidth: true
                        implicitHeight: root.fieldHeight
                        text: root.preferences.python
                        Accessible.name: KI18n.i18n("Python interpreter")
                        placeholderText: Accessible.name
                        selectByMouse: true
                        onEditingFinished: root.backend.setSetting("python", text)
                    }
                    ToolButton {
                        implicitWidth: root.fieldHeight
                        implicitHeight: root.fieldHeight
                        icon.name: "document-open"
                        icon.width: 16
                        icon.height: 16
                        icon.color: palette.buttonText
                        Accessible.name: KI18n.i18n("Choose Python interpreter")
                        ToolTip.text: Accessible.name
                        ToolTip.visible: hovered
                        onClicked: pythonPicker.open()
                    }
                }

                SettingsNotice {
                    visible: text.length > 0
                    text: root.report.message
                    warning: root.report.warning
                    positive: root.report.positive
                }
                RowLayout {
                    Layout.fillWidth: true
                    visible: root.report.busy
                    ProgressBar {
                        Layout.fillWidth: true
                        from: 0
                        to: 100
                        value: Math.max(0, root.report.progress)
                        indeterminate: root.report.progress < 0
                    }
                    Label {
                        visible: root.report.progress >= 0
                        text: KI18n.i18n("%1%", root.report.progress)
                    }
                    SettingsActionButton {
                        visible: root.report.canCancel
                        icon.name: "process-stop"
                        text: KI18n.i18n("Cancel operation")
                        onClicked: root.backend.cancelOperation()
                    }
                }
                RowLayout {
                    Layout.fillWidth: true
                    SettingsActionButton {
                        icon.name: "view-refresh"
                        text: KI18n.i18n("Check configuration")
                        enabled: !root.report.busy
                        onClicked: root.backend.checkConfiguration()
                    }
                    Item { Layout.fillWidth: true }
                    SettingsActionButton {
                        visible: root.backend.log.length > 0
                        text: KI18n.i18n("Show log")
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
        id: modelDialog
        property var selected: []
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(480, root.width - 20)
        modal: true
        focus: true
        title: KI18n.i18n("Download Object Detection models")
        standardButtons: Dialog.Cancel
        contentItem: ColumnLayout {
            Label {
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: root.backend.catalog.length > 0 ? KI18n.i18n("Choose one or more SAM 2.1 models. The Tiny model uses the least memory.")
                                                      : KI18n.i18n("All models in the catalog are already installed.")
            }
            Label {
                Layout.fillWidth: true
                text: KI18n.i18n("<a href='https://github.com/facebookresearch/sam2'>About SAM 2</a>")
                onLinkActivated: link => Qt.openUrlExternally(link)
            }
            Repeater {
                model: root.backend.catalog
                delegate: CheckBox {
                    required property var modelData
                    text: modelData.label
                    checked: modelDialog.selected.includes(modelData.value)
                    onToggled: modelDialog.selected = checked ? modelDialog.selected.concat(modelData.value)
                                                              : modelDialog.selected.filter(file => file !== modelData.value)
                }
            }
            SettingsActionButton {
                Layout.alignment: Qt.AlignRight
                icon.name: "download"
                text: KI18n.i18n("Download selected models")
                enabled: modelDialog.selected.length > 0
                onClicked: {
                    root.backend.downloadModels(modelDialog.selected)
                    modelDialog.close()
                }
            }
        }
    }

    EditorDialog {
        id: cudaDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(420, root.width - 20)
        modal: true
        focus: true
        title: KI18n.i18n("GPU Support")
        standardButtons: Dialog.Cancel
        contentItem: ColumnLayout {
            Label {
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: KI18n.i18n("Select the CUDA version supported by your NVIDIA driver. Use this when automatic detection fails.")
            }
            EditorComboBox {
                id: cudaChoice
                Layout.fillWidth: true
                model: root.backend.cudaVersions
                displayText: currentIndex >= 0 ? currentText : KI18n.i18n("Choose a CUDA version")
            }
            SettingsActionButton {
                Layout.alignment: Qt.AlignRight
                icon.name: "download"
                text: KI18n.i18n("Install GPU Support")
                enabled: cudaChoice.currentIndex >= 0
                onClicked: {
                    const index = cudaChoice.currentIndex
                    const version = cudaChoice.currentText
                    cudaDialog.close()
                    confirmation.ask(KI18n.i18n("Install GPU support"), KI18n.i18n("Download and install the packages for CUDA %1?", version),
                                     KI18n.i18n("Install"), () => root.backend.installCuda(index))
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
        title: KI18n.i18n("Object Detection log")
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

    Dialogs.FileDialog {
        id: pythonPicker
        title: KI18n.i18n("Choose Python interpreter")
        options: Dialogs.FileDialog.DontUseNativeDialog
        onAccepted: root.backend.choosePython(selectedFile)
    }
}
