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
    readonly property int fieldHeight: Math.max(34, Math.ceil(metrics.height) + 10)
    readonly property int labelWidth: Math.min(156, Math.round(width * 0.28))

    FontMetrics { id: metrics; font: root.font }
    SystemPalette { id: colors }
    background: Rectangle { color: colors.window }

    RowLayout {
        Layout.fillWidth: true
        spacing: 8
        Label {
            text: KI18n.i18n("Theme")
            Layout.preferredWidth: root.labelWidth
            wrapMode: Text.Wrap
        }
        EditorComboBox {
            Layout.preferredWidth: 236
            Layout.minimumWidth: 115
            implicitHeight: root.fieldHeight
            model: [KI18n.i18n("Dark (default)"), KI18n.i18n("Light")]
            currentIndex: root.backend.theme
            wheelEnabled: false
            Accessible.name: KI18n.i18n("Theme")
            onActivated: root.backend.theme = currentIndex
        }
        Item { Layout.fillWidth: true }
    }

    RowLayout {
        Layout.fillWidth: true
        spacing: 8
        Label {
            text: KI18n.i18n("Primary color")
            Layout.preferredWidth: root.labelWidth
            wrapMode: Text.Wrap
        }
        Flow {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            spacing: 5
            Repeater {
                model: [
                    {name: KI18n.i18n("Mint"), color: "#C8EDD2"},
                    {name: KI18n.i18n("Blue"), color: "#3B82F6"},
                    {name: KI18n.i18n("Purple"), color: "#8B5CF6"},
                    {name: KI18n.i18n("Pink"), color: "#EC4899"},
                    {name: KI18n.i18n("Green"), color: "#12AA61"},
                    {name: KI18n.i18n("Orange"), color: "#F97316"},
                    {name: KI18n.i18n("Red"), color: "#FF3049"}
                ]
                delegate: AbstractButton {
                    id: swatch
                    required property var modelData
                    readonly property color swatchColor: modelData.color
                    implicitWidth: root.fieldHeight
                    implicitHeight: root.fieldHeight
                    hoverEnabled: true
                    activeFocusOnTab: true
                    checkable: true
                    autoExclusive: true
                    checked: root.backend.primaryColor.toString() === swatchColor.toString()
                    Accessible.name: modelData.name
                    ToolTip.visible: hovered
                    ToolTip.text: modelData.name
                    onClicked: root.backend.primaryColor = swatchColor
                    background: Rectangle {
                        radius: width / 2
                        color: "transparent"
                        border.width: 2
                        border.color: swatch.checked || swatch.activeFocus ? colors.text : swatch.hovered ? colors.mid : "transparent"
                    }
                    contentItem: Item {
                        Rectangle {
                            anchors.centerIn: parent
                            width: 24
                            height: width
                            radius: width / 2
                            color: swatch.swatchColor
                        }
                    }
                }
            }
        }
    }

    RowLayout {
        Layout.fillWidth: true
        spacing: 8
        Item { Layout.preferredWidth: root.labelWidth }
        Rectangle {
            Layout.preferredWidth: 26
            Layout.preferredHeight: 26
            radius: 4
            border.color: colors.mid
            color: root.backend.primaryColor
            Accessible.name: KI18n.i18n("Selected color")
        }
        Label {
            text: root.backend.primaryColor.toString().toUpperCase()
            Layout.preferredWidth: 76
        }
        SettingsActionButton {
            text: KI18n.i18n("Custom color…")
            onClicked: {
                colorPicker.selectedColor = root.backend.primaryColor
                colorPicker.open()
            }
        }
        Item { Layout.fillWidth: true }
    }

    Dialogs.ColorDialog {
        id: colorPicker
        title: KI18n.i18n("Choose primary color")
        options: Dialogs.ColorDialog.DontUseNativeDialog
        onAccepted: root.backend.primaryColor = selectedColor
    }
}
