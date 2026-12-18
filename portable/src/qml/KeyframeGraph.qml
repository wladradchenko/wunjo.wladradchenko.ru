// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls

Rectangle {
    id: root
    required property var controller
    required property int lastFrame
    required property int frame
    signal seek(int position)

    property var plot: ({})
    readonly property real span: Math.max(1, lastFrame)
    color: palette.base
    clip: true

    function refresh() {
        if (visible && width > 10 && controller) {
            plot = controller.plot(Math.floor(width))
            path.requestPaint()
        }
    }
    function xFor(frameNumber) { return 5 + frameNumber * (width - 10) / span }
    function frameFor(x) { return Math.round((x - 5) * span / (width - 10)) }
    function yFor(value) { return (1 - value) * height }

    onVisibleChanged: refresh()
    onWidthChanged: Qt.callLater(refresh)
    Connections {
        target: root.controller
        function onChanged() { Qt.callLater(root.refresh) }
    }
    Canvas {
        id: path
        anchors.fill: parent
        onPaint: {
            const ctx = getContext("2d")
            ctx.reset()
            ctx.strokeStyle = root.palette.text
            ctx.globalAlpha = 0.16
            ctx.beginPath()
            for (let i = 1; i < 10; ++i) {
                const y = Math.round(i * height / 10) + 0.5
                ctx.moveTo(0, y)
                ctx.lineTo(width, y)
            }
            ctx.stroke()
            const samples = root.plot.samples
            if (!samples || samples.length < 2)
                return
            ctx.globalAlpha = 0.9
            ctx.lineWidth = 1.4
            ctx.beginPath()
            ctx.moveTo(root.xFor(samples[0].x), root.yFor(samples[0].y))
            for (let j = 1; j < samples.length; ++j)
                ctx.lineTo(root.xFor(samples[j].x), root.yFor(samples[j].y))
            ctx.stroke()
        }
    }
    Rectangle {
        x: Math.round(root.xFor(root.frame))
        height: parent.height
        width: 1
        color: root.palette.highlight
    }
    component Limit: Label {
        x: 9
        font.pixelSize: 11
        background: Rectangle { color: root.palette.base; opacity: 0.8 }
    }
    Limit { text: root.plot.high ?? ""; anchors.top: parent.top }
    Limit { text: root.plot.low ?? ""; anchors.bottom: parent.bottom }
    Repeater {
        model: root.plot.points ?? []
        Rectangle {
            required property point modelData
            x: root.xFor(modelData.x) - radius
            y: root.yFor(modelData.y) - radius
            radius: modelData.x === root.frame ? 5 : 4
            width: radius * 2
            height: width
            color: "#e34141"
            border.color: modelData.x === root.frame ? root.palette.text : root.palette.base
        }
    }
    MouseArea {
        id: mouseArea
        anchors.fill: parent
        hoverEnabled: true
        property int row: -1
        property real dx
        property real dy
        property bool dragging: false
        property point origin
        function nearest(x, y) {
            const points = root.plot.points ?? []
            let best = 100
            let found = -1
            for (let i = 0; i < points.length; ++i) {
                const d = (x - root.xFor(points[i].x)) ** 2 + (y - root.yFor(points[i].y)) ** 2
                if (d < best) {
                    found = i
                    best = d
                }
            }
            return found
        }
        onPressed: event => {
            forceActiveFocus()
            origin = Qt.point(event.x, event.y)
            row = nearest(event.x, event.y)
            if (row < 0) {
                root.seek(root.frameFor(event.x))
                return
            }
            const p = root.plot.points[row]
            dx = root.xFor(p.x) - event.x
            dy = root.yFor(p.y) - event.y
            root.controller.begin(row)
        }
        onPositionChanged: event => {
            if (!pressed) {
                cursorShape = nearest(event.x, event.y) >= 0 ? Qt.CrossCursor : Qt.ArrowCursor
                return
            }
            if (row < 0)
                return
            if (!dragging && Math.abs(event.x - origin.x) + Math.abs(event.y - origin.y) < 3)
                return
            dragging = true
            root.controller.drag(root.frameFor(event.x + dx), 1 - (event.y + dy) / height,
                                 (event.modifiers & Qt.ControlModifier) !== 0)
        }
        function finish(commit) {
            if (row >= 0)
                root.controller.finish(commit)
            row = -1
            dragging = false
        }
        onReleased: finish(true)
        onCanceled: finish(false)
        Keys.onEscapePressed: finish(false)
        onDoubleClicked: event => {
            finish(false)
            root.controller.toggle(nearest(event.x, event.y), root.frameFor(event.x), 1 - event.y / height)
        }
    }
}
