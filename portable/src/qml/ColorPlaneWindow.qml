// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    property string path: backend.defaultPath
    property string errorMessage
    onPathChanged: errorMessage = ""
    readonly property int mode: space.currentIndex
    readonly property bool rgb: mode === 4
    readonly property bool hue: mode === 5
    readonly property bool saturation: mode === 6
    readonly property int pixelsX: Number(resX.text)
    readonly property int pixelsY: Number(resY.text)
    readonly property bool valid: resX.acceptableInput && resY.acceptableInput && path.trim().length > 0
    title: KI18n.i18n("Export color plane")
    modality: Qt.ApplicationModal
    color: palette.window
    minimumWidth: 420
    width: 548
    minimumHeight: body.implicitHeight + 32
    height: minimumHeight

    function updatePlane() {
        backend.configure(mode, colorSlider.value, scaleSlider.value, variant.currentIndex)
        errorMessage = ""
    }
    function switchMode() {
        colorSlider.value = hue || saturation ? 200 : Math.min(colorSlider.value, colorSlider.to)
        if (rgb || hue)
            scaleSlider.value = rgb ? 255 : 200
        updatePlane()
    }
    function writeFile(overwrite) {
        errorMessage = backend.save(path, pixelsX, pixelsY, overwrite)
        if (!errorMessage)
            close()
    }
    function confirmPath() {
        if (backend.exists(path))
            replaceDialog.open()
        else
            writeFile(false)
    }
    function submit() {
        if (!valid)
            return
        if (backend.knownExtension(path))
            confirmPath()
        else
            extension.open()
    }
    Component.onCompleted: {
        backend.parent = preview
        backend.anchors.fill = preview
        updatePlane()
    }

    Shortcut {
        sequence: "Escape"
        enabled: !extension.visible && !replaceDialog.visible
        onActivated: root.close()
    }

    ColumnLayout {
        id: body
        anchors.fill: parent
        anchors.margins: 16
        spacing: 12
        focus: true
        Keys.onReturnPressed: root.submit()
        GridLayout {
            Layout.fillWidth: true
            columns: 2
            rowSpacing: 8
            columnSpacing: 12
            Label { text: KI18n.i18n("Color space") }
            EditorComboBox {
                id: space
                objectName: "space"
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                implicitHeight: 32
                model: [KI18n.i18n("YUV UV plane"), KI18n.i18n("YUV Y plane"), KI18n.i18n("Modified YUV (Chroma)"),
                        KI18n.i18n("YCbCr CbCr plane"), KI18n.i18n("RGB plane, one component varying"),
                        KI18n.i18n("HSV Hue Shift"), KI18n.i18n("HSV Saturation")]
                onActivated: root.switchMode()
            }
            Label {
                id: colorLabel
                text: root.rgb ? KI18n.i18n("Variant") : root.hue ? KI18n.i18n("HSV Saturation") :
                      root.saturation ? KI18n.i18n("HSV Value") : root.mode === 1 ? KI18n.i18n("UV angle") : KI18n.i18n("Y value")
            }
            RowLayout {
                Layout.fillWidth: true
                Layout.rowSpan: 2
                spacing: 12
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    EditorComboBox {
                        id: variant
                        visible: root.rgb
                        Layout.fillWidth: true
                        implicitHeight: 32
                        model: [KI18n.i18n("Red"), KI18n.i18n("Green"), KI18n.i18n("Blue"), KI18n.i18n("Luma")]
                        onActivated: root.updatePlane()
                    }
                    RowLayout {
                        visible: !root.rgb
                        Layout.preferredHeight: 32
                        ScopeSlider {
                            id: colorSlider
                            Layout.fillWidth: true
                            Layout.minimumWidth: 36
                            Accessible.name: colorLabel.text
                            to: root.mode === 1 ? 179 : 255
                            stepSize: 1
                            value: 99
                            onMoved: root.updatePlane()
                            ToolTip.visible: hovered && root.mode < 4
                            ToolTip.text: root.mode === 1 ? KI18n.i18n("Angle through the UV plane, with all possible Y values.")
                                                         : KI18n.i18n("The Y value describes the brightness of the colors.")
                        }
                        Label {
                            Layout.preferredWidth: 62
                            text: colorSlider.value + (root.mode === 1 ? "°" : "")
                        }
                    }
                    RowLayout {
                        Layout.preferredHeight: 32
                        visible: !root.saturation
                        ScopeSlider {
                            id: scaleSlider
                            Layout.fillWidth: true
                            Layout.minimumWidth: 36
                            Accessible.name: scaleLabel.text
                            from: root.rgb ? 1 : 0
                            to: root.hue || root.rgb ? 255 : 80
                            LayoutMirroring.enabled: !root.hue
                            stepSize: 1
                            value: 50
                            onMoved: root.updatePlane()
                            ToolTip.visible: hovered && root.mode < 4
                            ToolTip.text: KI18n.i18n("How much to zoom in.")
                        }
                        Label {
                            Layout.preferredWidth: 62
                            text: root.hue ? scaleSlider.value : root.rgb ? "±" + scaleSlider.value : "0..." + (1 - scaleSlider.value / 100).toFixed(2)
                        }
                    }
                }
                Item {
                    id: preview
                    Layout.preferredWidth: 72
                    Layout.preferredHeight: 72
                }
            }
            Label {
                id: scaleLabel
                text: root.saturation ? "" : root.hue ? KI18n.i18n("HSV Value") : KI18n.i18n("Scaling")
            }
            Label { text: KI18n.i18n("Resolution") }
            RowLayout {
                Layout.fillWidth: true
                SettingsField { id: resX; text: "800"; validator: IntValidator { bottom: 1 } Accessible.name: KI18n.i18n("Width") }
                Label { text: "×" }
                SettingsField { id: resY; text: "800"; validator: IntValidator { bottom: 1 } Accessible.name: KI18n.i18n("Height") }
                Label {
                    Layout.leftMargin: 6
                    text: KI18n.i18n("%1 px", String(root.pixelsX * root.pixelsY))
                }
            }
            Label { text: KI18n.i18n("Filename") }
            JobPathField {
                objectName: "destination"
                backend: root.backend
                label: KI18n.i18n("Filename")
                text: root.path
                save: true
                onEdited: path => root.path = path
            }
        }
        SettingsNotice {
            text: root.errorMessage
            visible: text.length > 0
            showIcon: false
            warning: true
        }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            SettingsActionButton { text: KI18n.i18n("Export"); enabled: root.valid; onClicked: root.submit() }
            SettingsActionButton { text: KI18n.i18n("Cancel"); onClicked: root.close() }
        }
    }

    EditorDialog {
        id: extension
        anchors.centerIn: parent
        width: parent.width - 32
        modal: true
        focus: true
        title: KI18n.i18n("File Extension")
        contentItem: Label {
            wrapMode: Text.Wrap
            text: KI18n.i18n("File has no valid extension. Add extension (%1)?", ".png")
        }
        footer: DialogButtonBox {
            SettingsActionButton {
                text: KI18n.i18n("Add")
                onClicked: {
                    extension.close()
                    root.path += ".png"
                    root.confirmPath()
                }
            }
            SettingsActionButton {
                text: KI18n.i18n("Continue without")
                onClicked: {
                    extension.close()
                    root.confirmPath()
                }
            }
            SettingsActionButton { text: KI18n.i18n("Cancel"); onClicked: extension.close() }
        }
    }
    EditorDialog {
        id: replaceDialog
        anchors.centerIn: parent
        width: parent.width - 32
        modal: true
        focus: true
        title: KI18n.i18n("File already exists")
        contentItem: Label {
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
            text: KI18n.i18n("File %1 already exists. Overwrite it or cancel to choose another name.", root.path)
        }
        standardButtons: Dialog.Ok | Dialog.Cancel
        onOpened: standardButton(Dialog.Ok).text = KI18n.i18n("Overwrite")
        onAccepted: root.writeFile(true)
    }
}
