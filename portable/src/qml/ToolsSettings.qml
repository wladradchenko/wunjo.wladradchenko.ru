// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

SettingsScrollView {
    id: root

    required property var backend
    property string searchQuery
    readonly property string query: searchQuery.trim().toLowerCase()
    readonly property string searchText: [razor.text, modeLabel.text, ...mode.model, keyframes.text, intervalLabel.text].join("\n")
    readonly property int fieldHeight: Math.max(32, Math.ceil(metrics.height) + 8)

    leftPadding: 16
    FontMetrics { id: metrics; font: root.font }
    SystemPalette { id: colors }
    background: Rectangle { color: colors.window }

    component SearchLabel: Label {
        id: label
        wrapMode: Text.WordWrap
        background: Rectangle {
            visible: root.query.length > 0 && label.text.toLowerCase().includes(root.query)
            color: colors.highlight
            opacity: 0.28
            radius: 3
        }
    }

    GridLayout {
        id: grid
        Layout.fillWidth: true
        Layout.maximumWidth: Math.ceil(Math.max(modeLabel.implicitWidth, intervalLabel.implicitWidth) + columnSpacing + mode.implicitWidth)
        columns: width < Layout.maximumWidth ? 1 : 2
        columnSpacing: 14
        rowSpacing: 6

        SearchLabel {
            id: razor
            Layout.columnSpan: grid.columns
            font.weight: Font.DemiBold
            text: KI18n.i18n("Razor")
        }
        SearchLabel {
            id: modeLabel
            Layout.fillWidth: true
            text: KI18n.i18n("When cutting subtitles:")
        }
        ComboBox {
            id: mode
            implicitHeight: root.fieldHeight
            implicitContentWidthPolicy: ComboBox.WidestText
            model: [KI18n.i18n("Duplicate text"), KI18n.i18n("Split after first line")]
            enabled: root.backend.razorModeEditable
            currentIndex: root.backend.razorMode
            focusPolicy: Qt.StrongFocus
            popup.focus: false
            Accessible.name: modeLabel.text
            wheelEnabled: false
            onActivated: root.backend.razorMode = currentIndex
        }

        SearchLabel {
            id: keyframes
            Layout.columnSpan: grid.columns
            Layout.topMargin: 12
            font.weight: Font.DemiBold
            text: KI18n.i18n("Keyframes")
        }
        SearchLabel {
            id: intervalLabel
            Layout.fillWidth: true
            text: KI18n.i18n("Minimum frame interval for automatic keyframes:")
        }
        RowLayout {
            spacing: 4
            SettingsSpinBox {
                id: interval
                Layout.preferredWidth: 84
                implicitHeight: root.fieldHeight
                leftPadding: 7
                Rectangle {
                    anchors.fill: parent
                    color: "transparent"
                    border.color: interval.activeFocus ? colors.highlight : colors.mid
                    radius: 4
                }
                from: 2
                to: 99
                enabled: root.backend.intervalEditable
                number: root.backend.keyframeInterval
                Accessible.name: intervalLabel.text
                Accessible.description: helpText.text
                onNumberEdited: newValue => root.backend.keyframeInterval = newValue
            }
            ToolButton {
                id: help
                Layout.preferredWidth: root.fieldHeight
                implicitHeight: root.fieldHeight
                checkable: true
                Accessible.name: KI18n.i18n("About %1", keyframes.text)
                ToolTip.visible: hovered && !checked
                ToolTip.text: Accessible.name
                contentItem: Item {
                    Kirigami.Icon {
                        anchors.centerIn: parent
                        width: 16
                        height: 16
                        source: "dialog-information"
                        color: colors.text
                        isMask: true
                    }
                }
            }
        }
        Label {
            id: helpText
            Layout.columnSpan: grid.columns
            Layout.fillWidth: true
            visible: help.checked
            wrapMode: Text.WordWrap
            text: KI18n.i18n("When adding automatic keyframes (for example in the Transform effect) while the monitor is playing, this is the minimum frame interval between 2 keyframes.")
        }
    }
}
