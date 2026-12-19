/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Flow {
    id: swatches
    required property color selected
    property int diameter: 34
    signal picked(color choice)
    SystemPalette { id: colors }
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
            implicitWidth: swatches.diameter
            implicitHeight: swatches.diameter
            hoverEnabled: true
            activeFocusOnTab: true
            checked: swatches.selected.toString() === swatchColor.toString()
            Accessible.name: modelData.name
            ToolTip.visible: hovered
            ToolTip.text: modelData.name
            onClicked: swatches.picked(swatchColor)
            background: Rectangle {
                radius: width / 2
                color: "transparent"
                border.width: 2
                border.color: swatch.checked || swatch.activeFocus ? colors.text : swatch.hovered ? colors.mid : "transparent"
            }
            contentItem: Item {
                Rectangle {
                    anchors.centerIn: parent
                    width: swatches.diameter - 9
                    height: width
                    radius: width / 2
                    color: swatch.swatchColor
                }
            }
        }
    }
}
