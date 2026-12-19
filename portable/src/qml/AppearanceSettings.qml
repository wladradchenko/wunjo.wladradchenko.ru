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
        AccentSwatches {
            diameter: root.fieldHeight
            selected: root.backend.primaryColor
            onPicked: choice => root.backend.primaryColor = choice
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
