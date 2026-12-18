/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Window {
    id: root
    palette: EditorPalette {}

    required property var backend
    readonly property int fieldHeight: Math.max(34, Math.ceil(metrics.height) + 10)
    readonly property int labelWidth: 218
    readonly property int scrollGutter: 14
    readonly property string modelCode: modelChoice.currentValue || ""
    readonly property bool hasWarnings: backend.log.includes("UserWarning:")
    readonly property string notice: {
        if (backend.message.length)
            return backend.message
        if (!backend.models.length)
            return KI18n.i18n("Please install speech recognition models")
        if (backend.checkingDependencies)
            return KI18n.i18n("Checking speech recognition setup…")
        if (backend.requiresConfiguration)
            return KI18n.i18n("Please configure speech to text.")
        return backend.sourceError
    }

    title: KI18n.i18n("Automatic Subtitling")
    flags: Qt.Dialog | Qt.WindowCloseButtonHint
    color: colors.window
    width: 498
    height: Math.max(354, Math.min(580, settings.implicitHeight + status.implicitHeight + footer.implicitHeight + 52))
    minimumWidth: 425
    minimumHeight: 340

    SystemPalette { id: colors }
    FontMetrics { id: metrics; font: modelChoice.font }

    Shortcut {
        sequences: [StandardKey.Cancel]
        enabled: !logDialog.opened
        onActivated: root.close()
    }

    ButtonGroup { id: sourceGroup }

    component ChoiceField: EditorComboBox {
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        implicitHeight: root.fieldHeight
        textRole: "label"
        valueRole: "code"
    }

    component SourceChoice: RadioButton {
        required property int mode
        Layout.fillWidth: true
        implicitHeight: 30
        ButtonGroup.group: sourceGroup
        checked: root.backend.sourceMode === mode
        onClicked: root.backend.selectSource(mode)
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        Item {
            id: viewport
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 84

            Flickable {
                id: scrollArea
                anchors.fill: parent
                anchors.rightMargin: root.scrollGutter
                clip: true
                contentWidth: width
                contentHeight: settings.implicitHeight
                boundsBehavior: Flickable.StopAtBounds
                flickableDirection: Flickable.VerticalFlick

                ColumnLayout {
                    id: settings
                    width: scrollArea.width
                    spacing: 10
                    enabled: !root.backend.busy

                    GridLayout {
                        Layout.fillWidth: true
                        columns: 2
                        columnSpacing: 10
                        rowSpacing: 6

                        Label {
                            text: KI18n.i18n("Model")
                            Layout.preferredWidth: root.labelWidth
                        }
                        ChoiceField {
                            id: modelChoice
                            Accessible.name: KI18n.i18n("Model")
                            model: root.backend.models
                            currentIndex: root.backend.modelIndex
                            enabled: root.backend.models.length > 0
                            onActivated: index => root.backend.selectModel(index)
                        }

                        Label {
                            text: KI18n.i18n("Language")
                            visible: root.backend.whisper
                        }
                        ChoiceField {
                            id: languageChoice
                            Accessible.name: KI18n.i18n("Language")
                            visible: root.backend.whisper
                            model: root.backend.languages
                            currentIndex: root.backend.defaults.language
                            enabled: root.modelCode.length > 0 && !root.modelCode.endsWith(".en")
                        }

                        CheckBox {
                            id: limitWidth
                            implicitHeight: root.fieldHeight
                            text: KI18n.i18n("Maximum characters per line")
                            visible: root.backend.whisper
                            checked: root.backend.defaults.limitLineWidth
                            enabled: root.backend.canLimitLineWidth
                        }
                        NumberInput {
                            id: lineWidth
                            Layout.fillWidth: true
                            implicitHeight: root.fieldHeight
                            visible: root.backend.whisper
                            enabled: limitWidth.checked && limitWidth.enabled
                            from: 1
                            to: 99
                            value: root.backend.defaults.maxLineWidth
                            editable: true
                            Accessible.name: KI18n.i18n("Characters per line")
                            background: Rectangle {
                                radius: 4
                                color: colors.base
                                border.color: lineWidth.activeFocus ? colors.highlight : colors.mid
                            }
                        }
                    }

                    ColumnLayout {
                        visible: root.backend.whisper
                        Layout.fillWidth: true
                        spacing: 4

                        CheckBox {
                            id: translate
                            text: KI18n.i18n("Translate to English")
                            visible: !seamless.checked || !seamless.enabled
                            checked: root.backend.defaults.translate
                            enabled: root.modelCode.length > 0 && root.modelCode !== "turbo"
                        }
                        CheckBox {
                            id: seamless
                            text: KI18n.i18n("Translate with SeamlessM4T")
                            checked: root.backend.defaults.seamless
                            enabled: root.backend.seamlessLanguages.length > 0
                        }
                        GridLayout {
                            visible: seamless.checked && seamless.enabled
                            Layout.fillWidth: true
                            columns: 2
                            columnSpacing: 10
                            rowSpacing: 6

                            Label {
                                text: KI18n.i18n("Input language")
                                Layout.preferredWidth: root.labelWidth
                            }
                            ChoiceField {
                                id: seamlessInput
                                Accessible.name: KI18n.i18n("Input language")
                                model: root.backend.seamlessLanguages
                                currentIndex: root.backend.defaults.seamlessInput
                            }
                            Label { text: KI18n.i18n("Output language") }
                            ChoiceField {
                                id: seamlessOutput
                                Accessible.name: KI18n.i18n("Output language")
                                model: root.backend.seamlessLanguages
                                currentIndex: root.backend.defaults.seamlessOutput
                            }
                        }
                    }

                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: 1
                        color: colors.mid
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 0

                        Label {
                            text: KI18n.i18n("Audio source")
                            font.weight: Font.DemiBold
                            Layout.bottomMargin: 3
                        }
                        SourceChoice { mode: 1; text: KI18n.i18n("Full project") }
                        SourceChoice { mode: 2; text: KI18n.i18n("Timeline zone (all tracks)") }
                        SourceChoice { mode: 3; text: KI18n.i18n("Timeline zone (selected track)") }
                        SourceChoice { mode: 4; text: KI18n.i18n("Selected clip") }
                    }
                }

                ScrollBar.vertical: ScrollBar {
                    parent: viewport
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    anchors.margins: 1
                    width: root.scrollGutter - 4
                    policy: ScrollBar.AsNeeded
                }
            }
        }

        ColumnLayout {
            id: status
            Layout.fillWidth: true
            spacing: 5

            Label {
                id: noticeLabel
                Layout.fillWidth: true
                visible: text.length > 0
                text: root.notice
                wrapMode: Text.WordWrap
                color: root.backend.warning || root.backend.requiresConfiguration || root.backend.sourceError.length > 0
                       ? Kirigami.Theme.neutralTextColor : (root.backend.succeeded ? Kirigami.Theme.positiveTextColor : colors.text)
                Accessible.role: Accessible.StaticText
            }
            Label {
                visible: root.hasWarnings
                Layout.fillWidth: true
                text: KI18n.i18n("Speech recognition reported a warning. See the log for details.")
                color: Kirigami.Theme.neutralTextColor
                wrapMode: Text.WordWrap
            }
            RowLayout {
                visible: root.backend.busy
                Layout.fillWidth: true
                spacing: 8

                ProgressBar {
                    Layout.fillWidth: true
                    from: 0
                    to: 100
                    value: root.backend.progress
                    indeterminate: root.backend.exporting
                    Accessible.name: noticeLabel.text
                }
                Label {
                    visible: !root.backend.exporting
                    text: KI18n.i18n("%1%", root.backend.progress)
                }
                ToolButton {
                    implicitWidth: root.fieldHeight
                    implicitHeight: root.fieldHeight
                    icon.name: "process-stop"
                    icon.color: palette.buttonText
                    Accessible.name: KI18n.i18n("Abort Recognition")
                    ToolTip.text: Accessible.name
                    ToolTip.visible: hovered
                    ToolTip.delay: 500
                    onClicked: root.backend.abort()
                }
            }
        }

        RowLayout {
            id: footer
            Layout.fillWidth: true
            spacing: 6

            Button {
                visible: root.backend.requiresConfiguration
                text: KI18n.i18n("Configure")
                implicitHeight: root.fieldHeight
                enabled: !root.backend.busy
                onClicked: root.backend.configure()
            }
            Button {
                visible: root.backend.log.length > 0
                text: KI18n.i18n("Show log")
                implicitHeight: root.fieldHeight
                onClicked: logDialog.open()
            }
            Item { Layout.fillWidth: true }
            Button {
                text: KI18n.i18n("Close")
                implicitHeight: root.fieldHeight
                onClicked: root.close()
            }
            Button {
                text: KI18n.i18n("Process")
                implicitHeight: root.fieldHeight
                highlighted: true
                enabled: root.backend.canProcess
                onClicked: root.backend.process(languageChoice.currentIndex, translate.checked, seamless.checked && seamless.enabled,
                                                seamlessInput.currentIndex, seamlessOutput.currentIndex, limitWidth.checked ? lineWidth.value : 0)
            }
        }
    }

    EditorDialog {
        id: logDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        modal: true
        width: root.width - 28
        height: root.height - 28
        title: KI18n.i18n("Speech Recognition log")
        standardButtons: Dialog.Close

        contentItem: ScrollView {
            clip: true
            rightPadding: root.scrollGutter
            TextArea {
                readOnly: true
                selectByMouse: true
                wrapMode: TextEdit.Wrap
                text: root.backend.log
                Accessible.name: logDialog.title
            }
        }
    }
}
