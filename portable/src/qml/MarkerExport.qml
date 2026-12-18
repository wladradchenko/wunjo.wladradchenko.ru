/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Window {
    id: dialog
    palette: EditorPalette {}
    required property var backend
    required property var categories
    required property var placeholders
    required property string defaultFormat
    required property string format
    required property url startFolder
    readonly property int fieldHeight: Math.max(32, Math.ceil(fieldMetrics.height) + 12)
    readonly property bool isText: fileType.currentIndex === 0
    readonly property bool hasOffset: fileType.currentIndex !== 2
    readonly property int offsetFrames: offsetMode.currentIndex === 1 ? offsetValue.frame
        : offsetMode.currentIndex === 2 ? -offsetValue.frame : 0
    readonly property var output: backend.generate(category.currentValue ?? -1, fileType.currentIndex, template.text, offsetFrames)
    property var saveResult: ({})

    title: KI18n.i18n("Export markers")
    flags: Qt.Dialog
    color: systemColors.window
    minimumWidth: 545
    minimumHeight: 400
    width: 575
    height: 468

    SystemPalette { id: systemColors }
    FontMetrics { id: fieldMetrics; font: template.font }
    Shortcut { sequence: "Escape"; onActivated: dialog.close() }
    onClosing: backend.rememberFormat(template.text)
    onOutputChanged: saveResult = ({})

    component ActionTool: ToolButton {
        id: action
        required property string symbol
        required property string label
        implicitWidth: dialog.fieldHeight
        implicitHeight: dialog.fieldHeight
        Accessible.name: label
        ToolTip.text: label
        ToolTip.visible: hovered
        ToolTip.delay: 600
        contentItem: Item {
            Kirigami.Icon {
                anchors.centerIn: parent
                width: 16
                height: 16
                source: action.symbol
                color: action.palette.buttonText
                isMask: true
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 8

        GridLayout {
            Layout.fillWidth: true
            columns: 2
            columnSpacing: 14
            rowSpacing: 6

            Label { text: KI18n.i18n("Category") }
            MarkerCategoryField {
                id: category
                Layout.fillWidth: true
                implicitHeight: dialog.fieldHeight
                Accessible.name: KI18n.i18n("Category")
                model: dialog.categories
            }
            Label { text: KI18n.i18n("Save As") }
            EditorComboBox {
                id: fileType
                Layout.fillWidth: true
                implicitHeight: dialog.fieldHeight
                Accessible.name: KI18n.i18n("Save As")
                model: [KI18n.i18n("Text File"), KI18n.i18n("FFmpeg Chapters"), KI18n.i18n("Wunjo JSON")]
            }
            Label { visible: dialog.hasOffset; text: KI18n.i18n("Offset") }
            RowLayout {
                visible: dialog.hasOffset
                Layout.fillWidth: true
                spacing: 6
                EditorComboBox {
                    id: offsetMode
                    Layout.fillWidth: true
                    implicitHeight: dialog.fieldHeight
                    Accessible.name: KI18n.i18n("Offset")
                    model: [KI18n.i18n("Disabled"), KI18n.i18n("Add"), KI18n.i18n("Subtract")]
                }
                MarkerTimecodeField {
                    id: offsetValue
                    Layout.preferredWidth: 142
                    implicitHeight: dialog.fieldHeight
                    enabled: offsetMode.currentIndex > 0
                    Accessible.name: KI18n.i18n("Offset time")
                    backend: dialog.backend
                    frame: 0
                    onFrameEdited: value => { frame = value }
                }
            }

            Label { visible: dialog.isText; text: KI18n.i18n("Format") }
            RowLayout {
                visible: dialog.isText
                Layout.fillWidth: true
                spacing: 4
                TextField {
                    id: template
                    Layout.fillWidth: true
                    implicitHeight: dialog.fieldHeight
                    text: dialog.format
                    selectByMouse: true
                    Accessible.name: KI18n.i18n("Format")
                }
                ActionTool {
                    symbol: "list-add"
                    label: KI18n.i18n("Insert format placeholder")
                    onClicked: tokens.popup()
                    EditorMenu {
                        id: tokens
                        Instantiator {
                            model: dialog.placeholders
                            delegate: MenuItem {
                                required property var modelData
                                text: modelData.description + " (" + modelData.token + ")"
                                onTriggered: {
                                    template.remove(template.selectionStart, template.selectionEnd)
                                    template.insert(template.cursorPosition, modelData.token)
                                    template.forceActiveFocus()
                                }
                            }
                            onObjectAdded: (index, object) => tokens.insertItem(index, object)
                            onObjectRemoved: (index, object) => tokens.removeItem(object)
                        }
                    }
                }
                ActionTool {
                    symbol: "edit-reset"
                    label: KI18n.i18n("Reset")
                    onClicked: template.text = dialog.defaultFormat
                }
            }
        }

        Rectangle {
            id: preview
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 112
            color: systemColors.base
            border.color: systemColors.mid
            radius: 4

            Flickable {
                anchors.fill: parent
                anchors.margins: 1
                anchors.rightMargin: verticalBar.width + 5
                clip: true
                boundsBehavior: Flickable.StopAtBounds

                TextArea.flickable: TextArea {
                    text: dialog.output.text
                    textFormat: TextEdit.PlainText
                    placeholderText: KI18n.i18n("Formatted chapter marker text will be generated here.")
                    Accessible.name: KI18n.i18n("Export preview")
                    readOnly: true
                    selectByMouse: true
                    wrapMode: TextEdit.Wrap
                    padding: 8
                    background: null
                }
                ScrollBar.vertical: ScrollBar {
                    id: verticalBar
                    parent: preview
                    anchors.top: parent.top
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    anchors.margins: 2
                    policy: ScrollBar.AsNeeded
                }
            }
        }

        Label {
            Layout.fillWidth: true
            visible: text.length > 0
            text: dialog.saveResult.message ?? ""
            textFormat: Text.PlainText
            color: dialog.saveResult.saved ? Kirigami.Theme.positiveTextColor : Kirigami.Theme.negativeTextColor
            elide: Text.ElideRight
        }
        RowLayout {
            Layout.fillWidth: true
            Button {
                visible: dialog.output.help
                text: KI18n.i18n("YouTube chapters")
                icon.name: "help-about"
                icon.color: palette.buttonText
                onClicked: chapterHelp.open()
                EditorPopup {
                    id: chapterHelp
                    y: -height - 6
                    width: Math.min(dialog.width - 32, 360)
                    padding: 12
                    contentItem: Label {
                        wrapMode: Text.WordWrap
                        text: KI18n.i18n("Start with a chapter at 00:00. Include at least three timestamps in ascending order, with each chapter at least 10 seconds long.")
                    }
                }
            }
            Item { Layout.fillWidth: true }
            Button {
                text: KI18n.i18n("Copy to Clipboard")
                icon.name: "edit-copy"
                icon.color: palette.buttonText
                onClicked: dialog.backend.copy(dialog.output.text)
            }
            Button {
                text: KI18n.i18n("Save")
                icon.name: "document-save"
                icon.color: palette.buttonText
                highlighted: true
                onClicked: saveFile.open()
            }
            Button {
                text: KI18n.i18n("Close")
                onClicked: dialog.close()
            }
        }
    }

    Dialogs.FileDialog {
        id: saveFile
        readonly property var filters: [KI18n.i18n("Text File (*.txt)"), KI18n.i18n("FFmpeg Metadata File (*.ffmetadata)"), KI18n.i18n("JSON File (*.json)")]
        title: KI18n.i18nc("@title:window", "Export Markers Data")
        fileMode: Dialogs.FileDialog.SaveFile
        options: Dialogs.FileDialog.DontUseNativeDialog
        currentFolder: dialog.startFolder
        nameFilters: [filters[fileType.currentIndex]]
        defaultSuffix: ["txt", "ffmetadata", "json"][fileType.currentIndex]
        onAccepted: dialog.saveResult = dialog.backend.save(selectedFile, fileType.currentIndex, dialog.output.text)
    }
}
