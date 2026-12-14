/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Window {
    id: root
    required property var backend
    readonly property int fieldHeight: 34
    readonly property var fontFamilies: Qt.fontFamilies()
    property var draft: backend.settings
    property bool showPreview: true
    property string validationError: ""

    title: KI18n.i18n("Subtitle Style Editor")
    width: 878
    height: 595
    minimumWidth: 674
    minimumHeight: 415
    flags: Qt.Dialog | Qt.WindowCloseButtonHint
    color: colors.window

    SystemPalette { id: colors }
    Shortcut { sequence: "Escape"; enabled: !colorDialog.visible && !fonts.popup.visible && !alignment.popup.visible && !border.popup.visible; onActivated: root.close() }
    onVisibleChanged: {
        if (visible)
            previewTimer.restart()
    }
    onShowPreviewChanged: {
        if (showPreview)
            previewTimer.restart()
    }

    function change(key, value) {
        if (draft[key] === value)
            return
        const edited = Object.assign({}, draft)
        edited[key] = value
        draft = edited
        validationError = ""
        if (showPreview && key !== "name")
            previewTimer.restart()
    }

    function save() {
        validationError = backend.save(draft)
        if (validationError === "")
            close()
    }

    Timer {
        id: previewTimer
        interval: 120
        onTriggered: {
            if (root.showPreview)
                root.backend.renderPreview(root.draft, sample.text)
        }
    }

    component FieldLabel: Label {
        Layout.alignment: Qt.AlignLeft | Qt.AlignVCenter
    }

    component StyleTextField: TextField {
        id: input
        implicitHeight: root.fieldHeight
        leftPadding: 8
        selectByMouse: true
        background: Rectangle {
            radius: 4
            color: colors.alternateBase
            border.color: input.activeFocus ? input.palette.link : colors.mid
        }
    }

    component NumberField: SpinBox {
        id: number
        required property string field
        required property int minimum
        required property int maximum
        property int decimals: 0
        readonly property int factor: decimals ? 100 : 1
        Layout.fillWidth: true
        implicitHeight: root.fieldHeight
        editable: true
        from: minimum * factor
        to: maximum * factor
        stepSize: factor
        value: Math.round(root.draft[field] * factor)
        validator: DoubleValidator {
            bottom: number.minimum
            top: number.maximum
            decimals: number.decimals
            notation: DoubleValidator.StandardNotation
            locale: number.locale.name
        }
        Binding { target: number.contentItem; property: "leftPadding"; value: 6 }
        textFromValue: (value, locale) => Number(value / number.factor).toLocaleString(locale, 'f', number.decimals)
        valueFromText: (text, locale) => Math.round(Number.fromLocaleString(locale, text) * number.factor)
        onValueModified: root.change(field, value / factor)
        Rectangle {
            anchors.fill: parent
            radius: 4
            color: "transparent"
            border.color: number.activeFocus ? number.palette.link : colors.mid
        }
    }

    component StyleChoice: ComboBox {
        required property string field
        Layout.fillWidth: true
        implicitHeight: root.fieldHeight
        textRole: "label"
        valueRole: "value"
        currentIndex: model.findIndex(choice => choice.value === root.draft[field])
        onActivated: root.change(field, currentValue)
    }

    component TextStyle: CheckBox {
        required property string field
        checked: root.draft[field]
        onToggled: root.change(field, checked)
    }

    component ColorField: Button {
        id: colorButton
        required property string field
        required property string label
        property string helpText: ""
        implicitWidth: 104
        leftPadding: 8
        rightPadding: 8
        implicitHeight: root.fieldHeight
        Accessible.name: label
        ToolTip.text: helpText || String(root.draft[field])
        ToolTip.visible: hovered
        ToolTip.delay: 550
        contentItem: RowLayout {
            spacing: 6
            Rectangle {
                Layout.preferredWidth: 16
                Layout.preferredHeight: 16
                radius: 3
                color: colors.alternateBase
                border.color: colors.mid
                Rectangle { anchors.fill: parent; anchors.margins: 1; radius: 2; color: root.draft[colorButton.field] }
            }
            Label {
                text: colorButton.label
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
        }
        onClicked: {
            colorDialog.field = field
            colorDialog.title = label
            colorDialog.selectedColor = root.draft[field]
            colorDialog.open()
        }
    }

    Dialogs.ColorDialog {
        id: colorDialog
        property string field: "primary"
        options: Dialogs.ColorDialog.ShowAlphaChannel | Dialogs.ColorDialog.DontUseNativeDialog
        onAccepted: root.change(field, selectedColor)
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 14

            Rectangle {
                id: form
                Layout.preferredWidth: root.showPreview ? 376 : 800
                Layout.fillWidth: true
                Layout.fillHeight: true
                color: colors.base
                border.color: colors.mid
                radius: 5

                Flickable {
                    id: formScroll
                    anchors.fill: parent
                    anchors.margins: 10
                    anchors.rightMargin: formBar.implicitWidth + 15
                    contentWidth: width
                    contentHeight: fields.implicitHeight
                    flickableDirection: Flickable.VerticalFlick
                    boundsBehavior: Flickable.StopAtBounds
                    clip: true
                    ScrollBar.vertical: ScrollBar {
                        id: formBar
                        parent: form
                        x: form.width - width - 4
                        y: 4
                        height: form.height - 8
                        policy: ScrollBar.AsNeeded
                    }

                    GridLayout {
                        id: fields
                        width: formScroll.width
                        columns: 2
                        columnSpacing: 10
                        rowSpacing: 6

                        FieldLabel { text: KI18n.i18n("Style name") }
                        StyleTextField {
                            Layout.fillWidth: true
                            Accessible.name: KI18n.i18n("Style name")
                            text: root.draft.name
                            readOnly: root.backend.fixedName
                            onTextEdited: root.change("name", text)
                            onAccepted: root.save()
                        }

                        FieldLabel { text: KI18n.i18n("Font family") }
                        ComboBox {
                            id: fonts
                            Layout.fillWidth: true
                            implicitHeight: root.fieldHeight
                            Accessible.name: KI18n.i18n("Font family")
                            model: root.fontFamilies.includes(root.backend.settings.font) ? root.fontFamilies
                                : [root.backend.settings.font].concat(root.fontFamilies)
                            currentIndex: model.indexOf(root.draft.font)
                            onActivated: index => root.change("font", model[index])
                        }
                        FieldLabel { text: KI18n.i18n("Font size") }
                        NumberField { field: "size"; minimum: 0; maximum: 10000; decimals: 2; Accessible.name: KI18n.i18n("Font size") }

                        Flow {
                            Layout.columnSpan: 2
                            Layout.fillWidth: true
                            spacing: 4
                            TextStyle { field: "bold"; text: KI18n.i18n("Bold") }
                            TextStyle { field: "italic"; text: KI18n.i18n("Italic") }
                            TextStyle { field: "underline"; text: KI18n.i18n("Underline") }
                            TextStyle { field: "strikeout"; text: KI18n.i18n("Strikeout") }
                        }

                        ColorField { field: "primary"; label: KI18n.i18n("Text color"); Layout.fillWidth: true }
                        ColorField {
                            field: "secondary"
                            label: KI18n.i18n("Secondary")
                            helpText: KI18n.i18n("The secondary color might be used in case of subtitle collision to help distinguish both subtitles")
                            Layout.fillWidth: true
                        }

                        ColorField { field: "outlineColor"; label: KI18n.i18n("Outline color"); Layout.fillWidth: true }
                        ColorField { field: "shadowColor"; label: KI18n.i18n("Background color"); Layout.fillWidth: true }

                        FieldLabel { text: KI18n.i18n("Outline") }
                        NumberField { field: "outline"; minimum: 0; maximum: 100000; decimals: 2; Accessible.name: KI18n.i18n("Outline") }
                        FieldLabel { text: KI18n.i18n("Shadow") }
                        NumberField { field: "shadow"; minimum: 0; maximum: 100000; decimals: 2; Accessible.name: KI18n.i18n("Shadow") }

                        FieldLabel { text: KI18n.i18n("Border style") }
                        StyleChoice {
                            id: border
                            field: "border"
                            Accessible.name: KI18n.i18n("Border style")
                            model: [
                                { label: KI18n.i18n("Default"), value: 1 },
                                { label: KI18n.i18n("Box as Outline"), value: 3 },
                                { label: KI18n.i18n("Box as Shadow"), value: 4 }
                            ]
                        }
                        FieldLabel { text: KI18n.i18n("Alignment") }
                        StyleChoice {
                            id: alignment
                            field: "alignment"
                            Accessible.name: KI18n.i18n("Alignment")
                            model: [
                                { label: KI18n.i18n("Top Left"), value: 7 }, { label: KI18n.i18n("Top"), value: 8 },
                                { label: KI18n.i18n("Top Right"), value: 9 }, { label: KI18n.i18n("Left"), value: 4 },
                                { label: KI18n.i18n("Center"), value: 5 }, { label: KI18n.i18n("Right"), value: 6 },
                                { label: KI18n.i18n("Bottom Left"), value: 1 }, { label: KI18n.i18n("Bottom"), value: 2 },
                                { label: KI18n.i18n("Bottom Right"), value: 3 }
                            ]
                        }
                        FieldLabel { text: KI18n.i18n("Left margin") }
                        NumberField { field: "left"; minimum: -100000; maximum: 100000; Accessible.name: KI18n.i18n("Left margin") }
                        FieldLabel { text: KI18n.i18n("Right margin") }
                        NumberField { field: "right"; minimum: -100000; maximum: 100000; Accessible.name: KI18n.i18n("Right margin") }
                        FieldLabel { text: KI18n.i18n("Vertical margin") }
                        NumberField { field: "vertical"; minimum: -100000; maximum: 100000; Accessible.name: KI18n.i18n("Vertical margin") }
                        FieldLabel { text: KI18n.i18n("Scale X") }
                        NumberField { field: "scaleX"; minimum: 0; maximum: 1000000; decimals: 2; Accessible.name: KI18n.i18n("Scale X") }
                        FieldLabel { text: KI18n.i18n("Scale Y") }
                        NumberField { field: "scaleY"; minimum: 0; maximum: 1000000; decimals: 2; Accessible.name: KI18n.i18n("Scale Y") }
                        FieldLabel { text: KI18n.i18n("Character spacing") }
                        NumberField { field: "spacing"; minimum: 0; maximum: 1000000; decimals: 2; Accessible.name: KI18n.i18n("Character spacing") }
                        FieldLabel { text: KI18n.i18n("Rotation") }
                        NumberField { field: "rotation"; minimum: -360; maximum: 360; decimals: 2; Accessible.name: KI18n.i18n("Rotation") }
                    }
                }
            }

            ColumnLayout {
                visible: root.showPreview
                Layout.preferredWidth: 460
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 6
                Rectangle {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    color: colors.base
                    border.color: colors.mid
                    radius: 5
                    Image {
                        id: previewImage
                        anchors.fill: parent
                        anchors.margins: 10
                        source: root.backend.previewSource
                        fillMode: Image.PreserveAspectFit
                        cache: false
                        Accessible.name: KI18n.i18n("Subtitle style preview")
                    }
                    Label {
                        anchors.centerIn: parent
                        visible: !previewTimer.running && previewImage.status === Image.Null
                        text: KI18n.i18n("Preview unavailable")
                    }
                }
                StyleTextField {
                    id: sample
                    Layout.fillWidth: true
                    text: KI18n.i18n("Add Text")
                    placeholderText: KI18n.i18n("Preview text")
                    Accessible.name: placeholderText
                    onTextEdited: previewTimer.restart()
                    onAccepted: root.save()
                }
            }
        }

        Label {
            Layout.fillWidth: true
            visible: root.validationError.length > 0
            text: root.validationError
            textFormat: Text.PlainText
            wrapMode: Text.WordWrap
            color: Kirigami.Theme.negativeTextColor
        }
        RowLayout {
            Layout.fillWidth: true
            Button {
                text: root.showPreview ? KI18n.i18n("Hide Preview") : KI18n.i18n("Show Preview")
                implicitHeight: root.fieldHeight
                onClicked: root.showPreview = !root.showPreview
            }
            Item { Layout.fillWidth: true }
            Button { text: KI18n.i18n("Cancel"); implicitHeight: root.fieldHeight; onClicked: root.close() }
            Button { text: KI18n.i18n("OK"); implicitHeight: root.fieldHeight; onClicked: root.save() }
        }
    }
}
