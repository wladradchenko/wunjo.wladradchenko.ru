// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import online.wunjo.make as Wunjo

Column {
    id: form
    required property var host
    property var rows: []
    property var controls: null
    readonly property int gap: 7
    readonly property int labelWidth: {
        let size = 0
        for (const row of rows)
            size = Math.max(size, metrics.advanceWidth(row.label))
        return Math.min(Math.ceil(size), Math.floor(width * 0.42))
    }
    spacing: 5
    topPadding: 4
    bottomPadding: 4
    leftPadding: 5
    rightPadding: 5
    readonly property real bodyWidth: Math.max(0, width - leftPadding - rightPadding)
    FontMetrics { id: metrics; font.pixelSize: 13 }

    component TrackControls: Wunjo.StackSlot {
        id: trackSlot
        width: form.bodyWidth
        Binding {
            target: trackSlot.editor
            property: "labelWidth"
            value: Math.max(form.labelWidth, 76)
            when: !!trackSlot.editor
        }
    }

    TrackControls { controller: form.controls?.item?.mix === false ? form.controls : null }
    Repeater {
        model: form.rows
        delegate: Item {
            id: row
            required property var modelData
            readonly property string caption: modelData.label
            readonly property bool stacked: !!caption && (width < 230 || metrics.advanceWidth(caption) > form.labelWidth * 1.6)
            visible: !!modelData.controller?.shown
            width: form.bodyWidth
            implicitHeight: stacked ? label.implicitHeight + 4 + control.implicitHeight
                                   : Math.max(control.implicitHeight, label.visible ? label.implicitHeight : 0)
            Label {
                id: label
                visible: !!row.caption
                text: row.caption
                textFormat: Text.PlainText
                width: row.stacked ? row.width : form.labelWidth
                height: row.stacked ? implicitHeight : Math.max(implicitHeight, Math.min(row.height, 28))
                font: metrics.font
                wrapMode: Text.Wrap
                horizontalAlignment: Text.AlignLeft
                verticalAlignment: Text.AlignVCenter
                ToolTip.visible: hover.hovered && !!ToolTip.text
                ToolTip.text: row.modelData.controller?.hint || (truncated ? text : "")
                HoverHandler { id: hover }
            }
            Wunjo.StackSlot {
                id: control
                controller: row.modelData.controller
                x: row.caption && !row.stacked ? form.labelWidth + form.gap : 0
                y: row.stacked ? label.implicitHeight + 4 : 0
                width: Math.max(0, row.width - x)
                Binding {
                    target: control.editor
                    property: "formLabelWidth"
                    value: row.stacked ? 0 : form.labelWidth + form.gap
                    when: !!control.editor && "formLabelWidth" in control.editor
                }
            }
        }
    }
    TrackControls { controller: form.controls?.item?.mix ? form.controls : null }
}
