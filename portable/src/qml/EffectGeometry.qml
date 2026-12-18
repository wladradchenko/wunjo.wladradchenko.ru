// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

ColumnLayout {
    id: root
    required property var host
    required property var lower
    required property var upper
    required property var defaults
    required property bool hasOpacity
    property var numbers: defaults
    property string title
    property int formLabelWidth
    property bool useSource
    readonly property var labels: [KI18n.i18nc("x axis position", "Position X"), KI18n.i18nc("y axis position", "Y"),
                                   KI18n.i18nc("Image Size (Width)", "Size W"), KI18n.i18nc("Image Height", "H"),
                                   KI18n.i18n("Scale"), KI18n.i18n("Opacity")]
    readonly property var variables: ({x: numbers[0], y: numbers[1], w: numbers[2], h: numbers[3],
                                       s: numbers[4] / 100, o: hasOpacity ? numbers[5] / 100 : undefined})
    readonly property int leftColumn: Math.max(formLabelWidth, metrics.advanceWidth + 8)
    readonly property int middleColumn: Math.max(44, hasOpacity ? opacityMetrics.advanceWidth + 10 : 0)
    readonly property bool stacked: width < leftColumn + middleColumn + 132
    readonly property int labelWidth: Math.min(leftColumn, Math.max(0, width - 92))
    readonly property int fieldWidth: Math.max(0, Math.min(84, stacked ? width - labelWidth
                                                                     : Math.floor((width - labelWidth - middleColumn) / 2)))
    spacing: 2

    TextMetrics {
        id: metrics
        text: root.labels[0]
        font: heading.font
    }
    TextMetrics {
        id: opacityMetrics
        text: root.labels[5]
        font: heading.font
    }

    component Caption: Label {
        font.pixelSize: 13
        rightPadding: 6
        elide: Text.ElideRight
        horizontalAlignment: Text.AlignRight
        verticalAlignment: Text.AlignVCenter
        textFormat: Text.PlainText
        ToolTip.visible: truncated && hover.hovered
        ToolTip.text: text
        HoverHandler { id: hover }
    }
    component NumberField: Wunjo.EffectNumber {
        required property int field
        host: root.host
        implicitWidth: root.fieldWidth
        implicitHeight: 27
        compact: true
        stretch: true
        label: root.labels[field]
        number: root.numbers[field]
        minimum: root.lower[field]
        maximum: root.upper[field]
        reset: root.defaults[field]
        decimals: field === 4 ? 2 : 0
        stepOverride: field === 4 ? 5 : 0
        suffix: field >= 4 ? "%" : ""
        references: root.variables
        restorePreview: () => root.host.command("restore", true)
        onEdited: (value, undo) => root.host.command("edit", {field: field, number: value, undo: undo})
    }
    component FieldPair: Item {
        id: pair
        required property int first
        readonly property bool second: first !== 4 || root.hasOpacity
        Layout.fillWidth: true
        implicitHeight: root.stacked && second ? 56 : 27
        Caption { width: root.labelWidth; height: 27; text: root.labels[pair.first] }
        NumberField {
            x: root.labelWidth
            field: pair.first
        }
        Caption {
            id: secondLabel
            height: 27
            visible: pair.second
            text: root.labels[pair.first + 1]
            x: root.stacked ? 0 : root.labelWidth + root.fieldWidth
            y: root.stacked ? 29 : 0
            width: root.stacked ? root.labelWidth : root.middleColumn
            Wunjo.SettingsIconButton {
                visible: pair.first === 2
                x: secondLabel.width - secondLabel.contentWidth - 34
                width: 27
                height: 27
                symbol: "link"
                label: KI18n.i18n("Lock aspect ratio")
                checkable: true
                onClicked: root.host.command("lock", checked)
            }
        }
        NumberField {
            visible: pair.second
            x: secondLabel.x + secondLabel.width
            y: secondLabel.y
            field: pair.first + 1
        }
    }

    Label {
        visible: root.title.length > 0
        text: root.title
        font.pixelSize: 13
        textFormat: Text.PlainText
        Layout.leftMargin: 2
        Layout.fillWidth: true
        elide: Text.ElideRight
    }
    FieldPair { first: 0 }
    FieldPair { first: 2 }
    RowLayout {
        Layout.fillWidth: true
        spacing: 0
        Caption {
            id: heading
            Layout.preferredWidth: root.labelWidth
            Layout.preferredHeight: 27
            text: KI18n.i18n("Align")
        }
        Grid {
            id: tools
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            columns: width >= 200 ? 10 : width >= 120 ? 6 : 4
            readonly property int buttonSize: Math.min(26, Math.floor(width / columns))
            Repeater {
                model: [
                    ["left", "align-horizontal-left", KI18n.i18n("Align left")],
                    ["centerX", "align-horizontal-center", KI18n.i18n("Center horizontally")],
                    ["right", "align-horizontal-right", KI18n.i18n("Align right")],
                    ["top", "align-vertical-top", KI18n.i18n("Align top")],
                    ["centerY", "align-vertical-center", KI18n.i18n("Center vertically")],
                    ["bottom", "align-vertical-bottom", KI18n.i18n("Align bottom")],
                    ["original", "zoom-original", KI18n.i18n("Adjust to original size")],
                    ["fit", "zoom-fit-best", KI18n.i18n("Adjust and center in frame")],
                    ["width", "zoom-fit-width", KI18n.i18n("Fit to width")],
                    ["height", "zoom-fit-height", KI18n.i18n("Fit to height")]
                ]
                Wunjo.SettingsIconButton {
                    required property var modelData
                    width: tools.buttonSize
                    height: 27
                    symbol: modelData[1]
                    label: modelData[2]
                    checked: modelData[0] === "original" && root.useSource
                    onClicked: root.host.command("action", modelData[0])
                }
            }
        }
    }
    FieldPair { first: 4 }
}
