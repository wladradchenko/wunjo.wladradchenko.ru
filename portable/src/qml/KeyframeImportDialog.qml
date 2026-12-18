// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

Window {
    id: dialog
    palette: EditorPalette {}
    required property var backend
    required property var timecode
    readonly property var dataSet: backend.options
    readonly property bool valid: dataSet.sources.length > 0
    readonly property int fieldHeight: Math.max(30, Math.ceil(metrics.height) + 10)
    readonly property int labelWidth: Math.ceil(Math.max(metrics.advanceWidth(KI18n.i18n("Horizontal offset:")),
                                                        metrics.advanceWidth(KI18n.i18n("Data to import:")), 138))
    readonly property int numberWidth: Math.max(132, Math.ceil(metrics.advanceWidth("00:00:00:000")) + 40)
    readonly property var anchorsList: [KI18n.i18n("Top left"), KI18n.i18n("Top center"), KI18n.i18n("Top right"),
                                        KI18n.i18n("Left center"), KI18n.i18n("Center"), KI18n.i18n("Right center"),
                                        KI18n.i18n("Bottom left"), KI18n.i18n("Bottom center"), KI18n.i18n("Bottom right")]
    title: KI18n.i18n("Import keyframes from clipboard")
    flags: Qt.Dialog
    color: palette.window
    minimumWidth: valid ? labelWidth + 390 : 370
    width: valid ? Math.max(minimumWidth, 620) : 400
    minimumHeight: valid ? 290 : 120
    height: Math.min(Screen.desktopAvailableHeight - 50, Math.max(minimumHeight, fields.implicitHeight + footer.height + 48))
    FontMetrics { id: metrics; font: fontSample.font }
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: dialog.close() }

    component Caption: Label {
        Layout.preferredWidth: dialog.labelWidth
        elide: Text.ElideRight
        ToolTip.visible: truncated && captionHover.hovered
        ToolTip.text: text
        HoverHandler { id: captionHover }
    }

    component Choice: EditorComboBox {
        required property string option
        Layout.fillWidth: true
        Layout.preferredWidth: 1
        Layout.preferredHeight: dialog.fieldHeight
        currentIndex: dialog.dataSet[option]
        onActivated: index => dialog.backend.setOption(option, index)
    }

    component Adjustment: RowLayout {
        id: row
        required property string option
        required property string label
        required property int minimum
        required property int maximum
        property bool frames: false
        readonly property int current: dialog.dataSet[option]
        Layout.fillWidth: true
        spacing: 10
        Caption { text: row.label }
        Slider {
            Layout.fillWidth: true
            Layout.preferredHeight: dialog.fieldHeight
            Accessible.name: row.label
            from: row.minimum
            to: row.maximum
            enabled: to > from
            Keys.onLeftPressed: dialog.backend.setOption(row.option, row.current - 1)
            Keys.onRightPressed: dialog.backend.setOption(row.option, row.current + 1)
            value: row.current
            onMoved: if (Math.round(value) !== row.current) dialog.backend.setOption(row.option, Math.round(value))
        }
        Wunjo.MarkerTimecodeField {
            visible: row.frames
            Layout.preferredWidth: dialog.numberWidth
            Layout.preferredHeight: dialog.fieldHeight
            Accessible.name: row.label
            backend: dialog.timecode
            minimumFrame: row.minimum
            maximumFrame: row.maximum
            frame: Math.max(0, row.current)
            onFrameEdited: value => dialog.backend.setOption(row.option, value)
        }
        Wunjo.SettingsSpinBox {
            visible: !row.frames
            Layout.preferredWidth: dialog.numberWidth
            Layout.preferredHeight: dialog.fieldHeight
            Accessible.name: row.label
            from: row.minimum
            to: row.maximum
            number: row.current
            onNumberEdited: value => dialog.backend.setOption(row.option, value)
        }
    }

    component BoundField: TextField {
        required property string option
        Layout.fillWidth: true
        Layout.preferredWidth: 1
        Layout.preferredHeight: dialog.fieldHeight
        horizontalAlignment: TextInput.AlignRight
        selectByMouse: true
        text: Number(dialog.dataSet[option]).toLocaleString(Qt.locale(), "g", 8)
        validator: DoubleValidator {}
        onEditingFinished: {
            const number = Number.fromLocaleString(Qt.locale(), text)
            if (isFinite(number))
                dialog.backend.setOption(option, number)
        }
    }

    component SourceChart: ColumnLayout {
        id: chart
        property int focusedChannel: -1
        readonly property var curves: dialog.dataSet.plots
        readonly property var inks: ["#579ce2", "#31a77a", "#d78d38", "#a577db"]
        readonly property bool multiple: curves.length > 1
        Layout.fillWidth: true
        spacing: 4
        onCurvesChanged: {
            if (focusedChannel >= curves.length)
                focusedChannel = -1
            graph.requestPaint()
        }
        onFocusedChannelChanged: graph.requestPaint()

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 112
            color: dialog.palette.base
            radius: 4
            border.color: Qt.alpha(dialog.palette.text, 0.13)
            Canvas {
                id: graph
                anchors.fill: parent
                anchors.margins: 8
                function plotX(point) { return 4 + point.x * (width - 8) }
                function plotY(point) { return 4 + (1 - point.y) * (height - 8) }

                function drawCurve(ctx, index, fillArea) {
                    const points = chart.curves[index].points
                    if (!points.length)
                        return
                    ctx.beginPath()
                    ctx.moveTo(plotX(points[0]), plotY(points[0]))
                    for (let i = 1; i < points.length; ++i)
                        ctx.lineTo(plotX(points[i]), plotY(points[i]))

                    if (fillArea) {
                        ctx.lineTo(plotX(points[points.length - 1]), height - 4)
                        ctx.lineTo(plotX(points[0]), height - 4)
                        ctx.closePath()
                        ctx.fillStyle = Qt.alpha(chart.inks[index], chart.multiple && chart.focusedChannel < 0 ? 0.19 : 0.36)
                        ctx.fill()
                        return
                    }

                    ctx.strokeStyle = chart.inks[index]
                    ctx.fillStyle = chart.inks[index]
                    ctx.lineWidth = chart.focusedChannel === index ? 2.4 : 1.7
                    ctx.setLineDash(chart.focusedChannel < 0 && index % 2 ? [5, 5] : [])
                    ctx.stroke()
                    if (points.length <= width / 7) {
                        for (const point of points) {
                            const x = plotX(point)
                            const y = plotY(point)
                            ctx.beginPath()
                            ctx.moveTo(x, y - 3.5)
                            ctx.lineTo(x + 3.5, y)
                            ctx.lineTo(x, y + 3.5)
                            ctx.lineTo(x - 3.5, y)
                            ctx.closePath()
                            ctx.fill()
                        }
                    }
                }
                onPaint: {
                    const ctx = getContext("2d")
                    ctx.reset()
                    ctx.clearRect(0, 0, width, height)
                    ctx.strokeStyle = Qt.alpha(dialog.palette.text, 0.12)
                    ctx.lineWidth = 1
                    ctx.beginPath()
                    for (let i = 1; i < 4; ++i) {
                        ctx.moveTo(0, i * height / 4)
                        ctx.lineTo(width, i * height / 4)
                        ctx.moveTo(i * width / 4, 0)
                        ctx.lineTo(i * width / 4, height)
                    }
                    ctx.stroke()
                    // Paint all fills first so no channel covers another channel's line or keyframes.
                    const first = Math.max(0, chart.focusedChannel)
                    const end = chart.focusedChannel < 0 ? chart.curves.length : first + 1
                    for (let i = first; i < end; ++i)
                        drawCurve(ctx, i, true)
                    for (let i = first; i < end; ++i)
                        drawCurve(ctx, i, false)
                }
            }
        }
        RowLayout {
            Layout.fillWidth: true
            spacing: 2
            Repeater {
                model: chart.curves
                ToolButton {
                    id: channel
                    required property var modelData
                    required property int index
                    Layout.fillWidth: true
                    Layout.preferredHeight: 28
                    Layout.minimumWidth: 0
                    leftPadding: 5
                    rightPadding: 5
                    hoverEnabled: true
                    checked: chart.focusedChannel === index
                    function format(value) { return Number(value).toLocaleString(Qt.locale(), "g", 5) }
                    readonly property string caption: modelData.label + "  " + format(modelData.low) + " – " + format(modelData.high)
                    Accessible.name: caption
                    ToolTip.delay: 650
                    ToolTip.visible: hovered && chart.multiple
                    ToolTip.text: checked ? KI18n.i18n("Show all channels") : KI18n.i18n("Show only %1", modelData.label)
                    onClicked: if (chart.multiple) chart.focusedChannel = checked ? -1 : index
                    contentItem: RowLayout {
                        spacing: 5
                        Rectangle { implicitWidth: 12; implicitHeight: 3; radius: 1; color: chart.inks[channel.index] }
                        Label {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            text: channel.caption
                            opacity: chart.focusedChannel < 0 || channel.checked ? 1 : 0.55
                            font.bold: channel.checked
                            elide: Text.ElideRight
                            font.pixelSize: Math.max(11, dialog.fieldHeight - 18)
                        }
                    }
                }
            }
        }
    }
    ScrollView {
        id: scroll
        anchors { top: parent.top; bottom: footer.top; left: parent.left; right: parent.right; margins: 16 }
        contentWidth: availableWidth
        clip: true
        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
        ColumnLayout {
            id: fields
            width: scroll.availableWidth - (scroll.ScrollBar.vertical.visible ? scroll.ScrollBar.vertical.width + 6 : 0)
            spacing: 8
            Loader {
                Layout.fillWidth: true
                active: dialog.valid
                sourceComponent: ColumnLayout {
                    spacing: 7
                    RowLayout {
                        spacing: 10
                        Caption { text: KI18n.i18n("Data to import:") }
                        Choice { option: "source"; model: dialog.dataSet.sources }
                    }
                    SourceChart {
                        visible: dialog.dataSet.multiple && dialog.dataSet.plots.length > 0
                    }
                    RowLayout {
                        visible: dialog.dataSet.plots.length > 0
                        Layout.fillWidth: true
                        CheckBox {
                            text: KI18n.i18n("Actual range only")
                            checked: dialog.dataSet.actual
                            onToggled: dialog.backend.setOption("actual", checked)
                            ToolTip.delay: 650
                            ToolTip.visible: hovered
                            ToolTip.text: KI18n.i18n("Use the minimum and maximum of the selected keyframes for each channel.")
                        }
                        Item { Layout.fillWidth: true }
                        CheckBox {
                            visible: dialog.dataSet.scalar
                            text: KI18n.i18n("Map to destination range")
                            checked: dialog.dataSet.remap
                            onToggled: dialog.backend.setOption("remap", checked)
                        }
                    }
                    Adjustment {
                        visible: dialog.dataSet.multiple
                        label: KI18n.i18n("In")
                        option: "inFrame"
                        minimum: dialog.dataSet.first
                        maximum: dialog.dataSet.last
                        frames: true
                    }
                    Adjustment {
                        visible: dialog.dataSet.multiple
                        label: KI18n.i18n("Duration")
                        option: "duration"
                        minimum: 1
                        maximum: dialog.dataSet.maxDuration
                        frames: true
                    }
                    Adjustment {
                        label: KI18n.i18n("Time offset:")
                        option: "offset"
                        minimum: dialog.dataSet.start
                        maximum: dialog.dataSet.end
                        frames: true
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10
                        Caption { text: KI18n.i18n("Map") }
                        Choice { option: "mode"; visible: dialog.dataSet.rectangle; model: dialog.dataSet.modes }
                        Label { visible: dialog.dataSet.rectangle; text: KI18n.i18n("to") }
                        Choice { option: "target"; model: dialog.dataSet.targets }
                    }
                    RowLayout {
                        visible: dialog.dataSet.aligned
                        Layout.fillWidth: true
                        spacing: 10
                        Caption { text: KI18n.i18n("Alignment") }
                        Choice { option: "sourceAnchor"; model: dialog.anchorsList }
                        Label { text: KI18n.i18n("to") }
                        Choice { option: "targetAnchor"; model: dialog.anchorsList }
                    }
                    Adjustment {
                        visible: dialog.dataSet.horizontal
                        label: KI18n.i18n("Horizontal offset:")
                        option: "dx"
                        minimum: -dialog.dataSet.width
                        maximum: dialog.dataSet.width
                    }
                    Adjustment {
                        visible: dialog.dataSet.vertical
                        label: KI18n.i18n("Vertical offset:")
                        option: "dy"
                        minimum: -dialog.dataSet.height
                        maximum: dialog.dataSet.height
                    }
                    RowLayout {
                        visible: dialog.dataSet.scalar && dialog.dataSet.remap
                        spacing: 10
                        Caption { text: KI18n.i18n("Destination range:") }
                        BoundField { option: "low" }
                        Label { text: KI18n.i18n("to") }
                        BoundField { option: "high" }
                    }
                    RowLayout {
                        visible: dialog.dataSet.multiple
                        Layout.fillWidth: true
                        CheckBox {
                            text: KI18n.i18n("Limit keyframe number")
                            checked: dialog.dataSet.limited
                            onToggled: dialog.backend.setOption("limited", checked)
                        }
                        Item { Layout.fillWidth: true }
                        Wunjo.SettingsSpinBox {
                            Layout.preferredHeight: dialog.fieldHeight
                            Layout.preferredWidth: dialog.numberWidth
                            enabled: dialog.dataSet.limited
                            number: dialog.dataSet.limit
                            from: 1
                            to: 99
                            onNumberEdited: value => dialog.backend.setOption("limit", value)
                        }
                    }
                }
            }
            Label {
                Layout.fillWidth: true
                visible: text.length > 0
                text: dialog.dataSet.error
                wrapMode: Text.Wrap
            }
        }
    }

    RowLayout {
        id: footer
        anchors { left: parent.left; right: parent.right; bottom: parent.bottom; margins: 16 }
        spacing: 8
        Label {
            id: fontSample
            visible: dialog.dataSet.count > 0
            text: KI18n.i18np("%1 keyframe", "%1 keyframes", dialog.dataSet.count)
        }
        Item { Layout.fillWidth: true }
        Wunjo.SettingsActionButton {
            icon.name: "dialog-cancel"
            text: dialog.valid ? KI18n.i18n("Cancel") : KI18n.i18n("Close")
            onClicked: dialog.close()
        }
        Wunjo.SettingsActionButton {
            visible: dialog.valid
            enabled: dialog.dataSet.count > 0
            icon.name: "dialog-ok"
            text: KI18n.i18n("OK")
            onClicked: if (dialog.backend.accept()) dialog.close()
        }
    }
}
