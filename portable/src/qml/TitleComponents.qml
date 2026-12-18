// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

ColumnLayout {
    id: root
    required property var fonts
    required property var item
    property bool simple: false
    signal edited(var changes)
    signal unicode
    spacing: 6
    EditorComboBox {
        id: family
        Layout.fillWidth: true
        Layout.minimumWidth: 100
        model: root.fonts
        currentIndex: root.fonts.indexOf(root.item.family)
        displayText: root.item.family || ""
        font.family: root.item.family || ""
        onActivated: root.edited({
            family: currentText
        })
        Accessible.name: KI18n.i18n("Font")
    }
    RowLayout {
        spacing: 4
        Wunjo.SettingsSpinBox {
            number: Number(root.item.size || 1)
            from: root.simple ? 6 : 8
            to: root.simple ? 1000 : 10000
            Layout.preferredWidth: 84
            Accessible.name: KI18n.i18n("Font size")
            onNumberEdited: n => root.edited({
                    size: n
                })
        }
        Label {
            visible: root.simple
            text: KI18n.i18n("Weight")
        }
        Wunjo.SettingsSpinBox {
            visible: root.simple
            number: Number(root.item.weight || 400)
            from: 100
            to: 1000
            Layout.preferredWidth: 90
            Accessible.name: KI18n.i18n("Weight")
            onNumberEdited: n => root.edited({
                    weight: n
                })
        }
        Item {
            visible: root.simple
            Layout.fillWidth: true
        }
        EditorComboBox {
            visible: !root.simple
            Layout.fillWidth: true
            Layout.minimumWidth: 80
            model: [KI18n.i18n("Thin"), KI18n.i18n("Extra Light"), KI18n.i18n("Light"), KI18n.i18n("Normal"), KI18n.i18n("Medium"), KI18n.i18n("Demi Bold"), KI18n.i18n("Bold"), KI18n.i18n("Extra Bold"), KI18n.i18n("Black")]
            currentIndex: Math.round(Number(root.item.weight || 400) / 100) - 1
            onActivated: root.edited({
                weight: (currentIndex + 1) * 100
            })
        }
        Wunjo.SettingsIconButton {
            symbol: "format-text-italic"
            label: KI18n.i18n("Italic")
            checked: root.simple ? root.item.style === "italic" : !!root.item.italic
            onClicked: root.edited(root.simple ? {
                style: checked ? "normal" : "italic"
            } : {
                italic: !checked
            })
        }
        Wunjo.SettingsIconButton {
            visible: !root.simple
            symbol: "format-text-underline"
            label: KI18n.i18n("Underline")
            checked: !!root.item.underline
            onClicked: root.edited({
                underline: !checked
            })
        }
        Wunjo.SettingsIconButton {
            symbol: "wunjo-insert-unicode"
            label: KI18n.i18n("Insert Unicode character")
            onClicked: root.unicode()
        }
    }
}
