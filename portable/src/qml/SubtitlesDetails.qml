/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Item {
    id: root
    required property var backend
    required property var subtitle
    required property int fieldHeight

    function updateScroll(enabled) {
        backend.setScrollEffect(enabled, direction.currentIndex, speed.value, upper.value, lower.value)
    }

    component ValueField: NumberInput {
        Layout.fillWidth: true
        implicitHeight: root.fieldHeight
        editable: true
    }

    Flickable {
        anchors.fill: parent
        anchors.rightMargin: bar.implicitWidth + 5
        contentWidth: width
        contentHeight: fields.implicitHeight
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        enabled: root.subtitle.active

        GridLayout {
            id: fields
            width: parent.width
            columns: 2
            columnSpacing: 9
            rowSpacing: 5

            CheckBox {
                Layout.columnSpan: 2
                text: KI18n.i18n("Comment")
                checked: root.subtitle.comment
                onToggled: root.backend.setComment(checked)
            }
            Label { text: KI18n.i18n("Actor") }
            TextField {
                Layout.fillWidth: true
                implicitHeight: root.fieldHeight
                text: root.subtitle.actor
                Accessible.name: KI18n.i18n("Actor")
                selectByMouse: true
                onEditingFinished: {
                    if (text !== root.subtitle.actor)
                        root.backend.setActor(text)
                }
            }

            Label { text: KI18n.i18n("Left margin") }
            ValueField {
                from: -999999999
                to: 999999999
                value: root.subtitle.left
                Accessible.name: KI18n.i18n("Left margin")
                onValueModified: root.backend.setMargin(0, value)
            }
            Label { text: KI18n.i18n("Right margin") }
            ValueField {
                from: -999999999
                to: 999999999
                value: root.subtitle.right
                Accessible.name: KI18n.i18n("Right margin")
                onValueModified: root.backend.setMargin(1, value)
            }
            Label { text: KI18n.i18n("Vertical margin") }
            ValueField {
                from: -999999999
                to: 999999999
                value: root.subtitle.vertical
                Accessible.name: KI18n.i18n("Vertical margin")
                onValueModified: root.backend.setMargin(2, value)
            }

            CheckBox {
                Layout.columnSpan: 2
                text: KI18n.i18n("Scroll")
                enabled: root.subtitle.scroll.enabled || !root.subtitle.effect.length
                checked: root.subtitle.scroll.enabled
                onToggled: root.updateScroll(checked)
            }
            Label { text: KI18n.i18n("Direction"); visible: root.subtitle.scroll.enabled }
            EditorComboBox {
                id: direction
                Layout.fillWidth: true
                implicitHeight: root.fieldHeight
                visible: root.subtitle.scroll.enabled
                model: [KI18n.i18n("Right To Left"), KI18n.i18n("Left To Right"), KI18n.i18n("Top To Bottom"), KI18n.i18n("Bottom To Top")]
                currentIndex: root.subtitle.scroll.direction
                Accessible.name: KI18n.i18n("Direction")
                onActivated: root.updateScroll(true)
            }
            Label { text: KI18n.i18n("Speed"); visible: root.subtitle.scroll.enabled }
            ValueField {
                id: speed
                visible: root.subtitle.scroll.enabled
                from: 1
                to: 100
                value: root.subtitle.scroll.speed
                Accessible.name: KI18n.i18n("Speed")
                onValueModified: root.updateScroll(true)
            }
            Label { text: KI18n.i18n("Upper limit"); visible: upper.visible }
            ValueField {
                id: upper
                visible: root.subtitle.scroll.enabled && direction.currentIndex >= 2
                from: -99999
                to: 99999
                value: root.subtitle.scroll.upper
                Accessible.name: KI18n.i18n("Upper limit")
                onValueModified: root.updateScroll(true)
            }
            Label { text: KI18n.i18n("Lower limit"); visible: lower.visible }
            ValueField {
                id: lower
                visible: upper.visible
                from: -99999
                to: 99999
                value: root.subtitle.scroll.lower
                Accessible.name: KI18n.i18n("Lower limit")
                onValueModified: root.updateScroll(true)
            }

            Label { text: KI18n.i18n("Effect") }
            TextField {
                Layout.fillWidth: true
                implicitHeight: root.fieldHeight
                readOnly: root.subtitle.scroll.enabled
                selectByMouse: true
                text: root.subtitle.effect
                Accessible.name: KI18n.i18n("Effect")
                onEditingFinished: {
                    if (!readOnly && text !== root.subtitle.effect)
                        root.backend.setEffects(text)
                }
            }
        }

        ScrollBar.vertical: ScrollBar {
            id: bar
            parent: root
            width: implicitWidth
            height: root.height
            x: root.width - width - 2
            policy: ScrollBar.AsNeeded
        }
    }
}
