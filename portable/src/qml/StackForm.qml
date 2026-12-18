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
    spacing: 2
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
            visible: !!modelData.controller?.shown
            width: form.bodyWidth
            implicitHeight: Math.max(control.implicitHeight, label.visible ? label.implicitHeight : 0)
            Label {
                id: label
                visible: !!row.caption
                text: row.caption
                textFormat: Text.PlainText
                width: form.labelWidth
                height: Math.min(row.height, 27)
                font: metrics.font
                elide: Text.ElideRight
                horizontalAlignment: Text.AlignRight
                verticalAlignment: Text.AlignVCenter
                ToolTip.visible: hover.hovered && !!ToolTip.text
                ToolTip.text: row.modelData.controller?.hint || (truncated ? text : "")
                HoverHandler { id: hover }
            }
            Wunjo.StackSlot {
                id: control
                controller: row.modelData.controller
                x: row.caption ? form.labelWidth + form.gap : 0
                width: Math.max(0, row.width - x)
                Binding {
                    target: control.editor
                    property: "formLabelWidth"
                    value: form.labelWidth + form.gap
                    when: !!control.editor && "formLabelWidth" in control.editor
                }
            }
        }
    }
    TrackControls { controller: form.controls?.item?.mix ? form.controls : null }
}
