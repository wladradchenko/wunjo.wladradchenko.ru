// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import org.kde.ki18n
import org.kde.kirigami as Kirigami

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    property color selectedColor: backend.initialColor
    title: KI18n.i18nc("@title:window", "Color Clip")
    modality: Qt.ApplicationModal
    minimumWidth: Math.max(320, form.implicitWidth + 32)
    width: Math.max(minimumWidth, 400)
    minimumHeight: form.implicitHeight + 32
    height: minimumHeight
    color: colors.window
    SystemPalette { id: colors }

    function confirm() {
        duration.commit()
        if (backend.accept(name.text, selectedColor, duration.frame))
            close()
    }

    Shortcut {
        sequences: [StandardKey.Cancel]
        enabled: !swatches.visible && !delta.visible && !picker.visible
        onActivated: root.close()
    }
    onVisibleChanged: if (visible) {
        name.forceActiveFocus()
        name.selectAll()
    }

    GridLayout {
        id: form
        anchors.fill: parent
        anchors.margins: 16
        columns: 2
        columnSpacing: 14
        rowSpacing: 8

        Label { text: KI18n.i18n("Name:") }
        SettingsField {
            id: name
            objectName: "clipName"
            Layout.preferredWidth: 180
            Accessible.name: KI18n.i18n("Clip Name")
            text: KI18n.i18n("Color Clip")
            onAccepted: root.confirm()
        }

        Label { id: colorLabel; text: KI18n.i18n("Clip color:") }
        Button {
            id: paletteBox
            horizontalPadding: 8
            verticalPadding: 6
            objectName: "clipColor"
            Layout.fillWidth: true
            Layout.preferredWidth: 180
            implicitHeight: 32
            Accessible.name: colorLabel.text
            Accessible.description: root.selectedColor.toString()
            readonly property var presets: ["#ffffff", "#c0c0c0", "#a0a0a0", "#808080", "#000000",
                    "#ff8080", "#ffc080", "#ffff80", "#80ff80", "#80ffff", "#8080ff", "#ff80ff",
                    "#ff0000", "#ff8000", "#ffff00", "#00ff00", "#00ffff", "#0000ff", "#ff00ff",
                    "#800000", "#804000", "#808000", "#008000", "#008080", "#000080", "#800080"]
            onClicked: swatches.open()
            contentItem: RowLayout {
                spacing: 8
                Rectangle {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    color: root.selectedColor
                    border.color: colors.mid
                    radius: 2
                }
                Kirigami.Icon {
                    Layout.preferredWidth: 14
                    Layout.preferredHeight: 14
                    source: "go-down"
                    isMask: true
                    color: colors.buttonText
                }
            }
            EditorPopup {
                id: swatches
                objectName: "swatches"
                width: 240
                x: paletteBox.width - width
                y: paletteBox.height
                margins: 6
                padding: 8
                focus: true
                onOpened: grid.forceActiveFocus()
                contentItem: ColumnLayout {
                    GridView {
                        id: grid
                        Layout.fillWidth: true
                        Layout.preferredHeight: cellHeight * 4
                        cellWidth: width / 7
                        cellHeight: 24
                        interactive: false
                        keyNavigationEnabled: true
                        model: paletteBox.presets
                        currentIndex: Math.max(0, model.indexOf(root.selectedColor.toString()))
                        function selectColor(index: int) {
                            if (index < 0 || index >= count) return
                            root.selectedColor = model[index]
                            swatches.close()
                        }
                        Keys.onReturnPressed: selectColor(currentIndex)
                        Keys.onEnterPressed: selectColor(currentIndex)
                        Keys.onSpacePressed: selectColor(currentIndex)
                        delegate: Button {
                            id: swatch
                            required property string modelData
                            required property int index
                            width: grid.cellWidth
                            height: grid.cellHeight
                            Accessible.name: modelData
                            focusPolicy: Qt.NoFocus
                            ToolTip.visible: hovered
                            ToolTip.text: modelData
                            background: Rectangle {
                                anchors.fill: parent
                                anchors.margins: 1
                                radius: 3
                                color: swatch.modelData
                                border.color: swatch.hovered || swatch.GridView.isCurrentItem ? colors.highlightedText : colors.mid
                                border.width: swatch.hovered || swatch.GridView.isCurrentItem ? 2 : 1
                            }
                            onClicked: grid.selectColor(index)
                        }
                    }
                    SettingsActionButton {
                        Layout.fillWidth: true
                        objectName: "customColor"
                        text: KI18n.i18n("Custom…")
                        onClicked: {
                            swatches.close()
                            picker.selectedColor = root.selectedColor
                            picker.open()
                        }
                    }
                }
            }
        }

        Label { id: durationLabel; text: KI18n.i18n("Duration:") }
        ClipTimeField {
            id: duration
            objectName: "clipDuration"
            Accessible.name: durationLabel.text
            Layout.fillWidth: true
            Layout.preferredWidth: 180
            backend: root.backend
            frame: backend.initialDuration
            onFrameEdited: value => frame = value
            onSubmitted: root.confirm()
            Keys.onPressed: event => {
                if (event.key === Qt.Key_Plus || event.key === Qt.Key_Minus) {
                    event.accepted = true
                    deltaInput.text = event.key === Qt.Key_Plus ? "+" : "-"
                    delta.open()
                    deltaInput.forceActiveFocus()
                    deltaInput.cursorPosition = 1
                }
            }
            EditorPopup {
                id: delta
                y: duration.height
                width: duration.width
                focus: true
                padding: 4
                contentItem: SettingsField {
                    id: deltaInput
                    objectName: "frameOffset"
                    Accessible.name: KI18n.i18n("Frames")
                    validator: IntValidator {}
                    onAccepted: {
                        duration.adjust(duration.frame + Number(text))
                        delta.close()
                    }
                }
            }
        }

        RowLayout {
            Layout.columnSpan: 2
            Layout.topMargin: 6
            Layout.alignment: Qt.AlignRight | Qt.AlignBottom
            SettingsActionButton { objectName: "confirm"; text: KI18n.i18n("OK"); onClicked: root.confirm() }
            SettingsActionButton { objectName: "cancel"; text: KI18n.i18n("Cancel"); onClicked: root.close() }
        }
    }

    Dialogs.ColorDialog {
        id: picker
        objectName: "customPicker"
        title: colorLabel.text
        options: Dialogs.ColorDialog.DontUseNativeDialog
        onAccepted: root.selectedColor = selectedColor
    }
}
