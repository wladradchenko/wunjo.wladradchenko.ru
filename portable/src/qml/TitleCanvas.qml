// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import org.kde.ki18n

Item {
    id: root
    required property var editor
    readonly property var backend: editor.backend
    readonly property var doc: editor.doc
    readonly property var item: doc.current
    readonly property real fit: Math.min((width - 24) / doc.width, (height - 24) / doc.height)
    property real zoom: 0
    readonly property real ratio: Math.max(0.01, zoom || fit)
    property real panX: 0
    property real panY: 0
    property int typing: -1
    property int savedCursor: 0
    property string viewport: ""
    property bool lockStart: true
    property bool lockEnd: true
    readonly property bool lockView: viewport === "start" ? lockStart : lockEnd
    function toggleAspect() {
        if (viewport === "start")
            lockStart = !lockStart;
        else
            lockEnd = !lockEnd;
    }
    function moveViewport(dx, dy) {
        updateViewport(Qt.rect(viewRect.x + dx, viewRect.y + dy, viewRect.width, viewRect.height));
    }
    function alignViewport(edge) {
        const v = viewRect;
        const spareX = doc.width - v.width;
        const spareY = doc.height - v.height;
        const x = edge === "left" ? 0 : edge === "center" ? spareX / 2 : edge === "right" ? spareX : v.x;
        const y = edge === "top" ? 0 : edge === "middle" ? spareY / 2 : edge === "bottom" ? spareY : v.y;
        updateViewport(Qt.rect(x, y, v.width, v.height));
    }
    readonly property rect viewRect: viewport ? doc[viewport] : Qt.rect(0, 0, 0, 0)
    clip: true
    focus: true
    Keys.onShortcutOverride: event => {
        if (event.key === Qt.Key_Delete)
            event.accepted = true;
    }
    function scaleTo(amount) {
        zoom = amount ? Math.min(10, Math.max(.01, amount)) : 0;
        panX = 0;
        panY = 0;
    }
    function stopTyping() {
        typing = -1;
        backend.action("commit");
        forceActiveFocus();
    }
    function editText(all) {
        if (item.type !== "text")
            return;
        typing = doc.index;
        input.text = item.text;
        input.forceActiveFocus();
        if (all)
            input.selectAll();
        else
            input.cursorPosition = input.length;
    }
    function insertCharacter(c) {
        if (item.type !== "text")
            return;
        const cursor = typing === doc.index ? savedCursor : item.text.length;
        editText(false);
        input.insert(cursor, c);
        input.cursorPosition = cursor + c.length;
    }
    function point(x, y, precise = false) {
        const step = !precise && editor.options.grid ? editor.options.gridSize : 1;
        return Qt.point(Math.round((x - paper.x) / ratio / step) * step, Math.round((y - paper.y) / ratio / step) * step);
    }
    function resizeItem(w, h, vertical) {
        if (viewport) {
            const ratio = doc.width / doc.height;
            updateViewport(Qt.rect(viewRect.x, viewRect.y, lockView && vertical ? h * ratio : w, lockView && !vertical ? w / ratio : h));
            return;
        }
        const v = doc.current;
        if (!v.type)
            return;
        const factor = (vertical ? h / v.h : w / v.w) * 100 / (v.zoom || 100);
        if (v.type === "image" || v.type === "svg") {
            const sx = w / v.w;
            const sy = h / v.h;
            backend.change({
                zoom: 100 * (v.linked && vertical ? sy : sx),
                stretch: v.linked ? 1 : sy / sx
            });
        } else if (v.type === "text")
            backend.change({
                size: Math.max(1, Math.round(v.size * factor))
            });
        else
            backend.change({
                w: Math.max(1, editor.linked ? Math.round(v.w * factor) : w * 100 / v.zoom),
                h: Math.max(1, editor.linked ? Math.round(v.h * factor) : h * 100 / v.zoom)
            });
    }
    function updateViewport(rect) {
        const patch = {};
        patch[viewport] = rect;
        backend.change(patch);
    }
    Connections {
        target: root.backend
        function onChanged() {
            refresh.restart();
            if (root.typing !== root.doc.index || root.item.type !== "text")
                root.typing = -1;
        }
    }
    Timer {
        id: refresh
        interval: 32
        running: true
        onTriggered: if (root.doc.items.length)
            preview.source = root.backend.preview(Math.round(paper.width))
        else
            preview.source = ""
    }
    Rectangle {
        anchors.fill: parent
        color: "#111213"
    }
    Item {
        id: paper
        width: root.doc.width * root.ratio
        height: root.doc.height * root.ratio
        x: Math.round((root.width - width) / 2 + root.panX)
        y: Math.round((root.height - height) / 2 + root.panY)
        onWidthChanged: refresh.restart()
        Rectangle {
            anchors.fill: parent
            color: root.editor.options.backdrop === 2 ? "white" : root.editor.options.backdrop === 1 ? "black" : "#66686a"
        }
        Canvas {
            anchors.fill: parent
            visible: root.editor.options.backdrop === 0
            onPaint: {
                const ctx = getContext("2d");
                ctx.fillStyle = "#77797b";
                for (let y = 0; y < height; y += 10)
                    for (let x = (y % 20 === 0 ? 0 : 10); x < width; x += 20)
                        ctx.fillRect(x, y, 10, 10);
            }
        }
        Image {
            anchors.fill: parent
            visible: root.editor.live
            source: visible ? root.backend.timelineImage : ""
            cache: false
        }
        Rectangle {
            anchors.fill: parent
            visible: !root.doc.items.length
            color: root.doc.background
        }
        Image {
            id: preview
            anchors.fill: parent
            cache: false
        }
        Canvas {
            id: guides
            anchors.fill: parent
            property var options: root.editor.options
            onOptionsChanged: requestPaint()
            onPaint: {
                const ctx = getContext("2d");
                ctx.clearRect(0, 0, width, height);
                if (options.grid) {
                    const step = options.gridSize * root.ratio;
                    ctx.fillStyle = "#70ffffff";
                    if (step >= 5)
                        for (let x = step; x < width; x += step)
                            for (let y = step; y < height; y += step)
                                ctx.fillRect(Math.round(x), Math.round(y), 1, 1);
                }
                ctx.strokeStyle = options.guideColor;
                ctx.lineWidth = 1;
                if (options.guides) {
                    ctx.beginPath();
                    for (let i = 1; i <= options.guideX; i++) {
                        let x = Math.round(i * width / (options.guideX + 1)) + .5;
                        ctx.moveTo(x, 0);
                        ctx.lineTo(x, height);
                    }
                    for (let j = 1; j <= options.guideY; j++) {
                        let y = Math.round(j * height / (options.guideY + 1)) + .5;
                        ctx.moveTo(0, y);
                        ctx.lineTo(width, y);
                    }
                    ctx.stroke();
                }
                if (options.safe)
                    for (let inset of [.05, .1])
                        ctx.strokeRect(width * inset, height * inset, width * (1 - 2 * inset), height * (1 - 2 * inset));
            }
        }
        Repeater {
            model: root.doc.items
            Rectangle {
                required property var modelData
                visible: !root.viewport && (modelData.selected || modelData.missing)
                x: modelData.bounds.x * root.ratio - 2
                y: modelData.bounds.y * root.ratio - 2
                width: modelData.bounds.width * root.ratio + 4
                height: modelData.bounds.height * root.ratio + 4
                color: modelData.missing ? "#805c221f" : "transparent"
                border.color: modelData.missing ? "#eb826b" : root.editor.palette.highlight
                Label {
                    visible: parent.modelData.missing
                    anchors.fill: parent
                    padding: 4
                    text: parent.modelData.label || ""
                    elide: Text.ElideLeft
                }
            }
        }
        Rectangle {
            visible: root.viewport !== ""
            x: root.viewRect.x * root.ratio
            y: root.viewRect.y * root.ratio
            width: root.viewRect.width * root.ratio
            height: root.viewRect.height * root.ratio
            color: "#184489cc"
            border.width: 2
            border.color: root.editor.palette.highlight
        }
    }
    Rectangle {
        visible: mouse.dragging === "marquee" || mouse.dragging === "draw"
        x: paper.x + mouse.area.x * root.ratio
        y: paper.y + mouse.area.y * root.ratio
        width: mouse.area.width * root.ratio
        height: mouse.area.height * root.ratio
        color: "#223ba28a"
        border.color: root.editor.palette.highlight
    }
    MouseArea {
        id: mouse
        anchors.fill: parent
        acceptedButtons: Qt.LeftButton | Qt.MiddleButton | Qt.RightButton
        cursorShape: dragging === "pan" ? Qt.ClosedHandCursor : root.editor.tool === "text" ? Qt.IBeamCursor : root.editor.tool === "select" ? Qt.ArrowCursor : Qt.CrossCursor
        property string dragging: ""
        property point start
        property point last
        readonly property rect area: Qt.rect(Math.min(start.x, last.x), Math.min(start.y, last.y), Math.abs(start.x - last.x), Math.abs(start.y - last.y))
        onPressed: event => {
            root.stopTyping();
            if (event.button === Qt.MiddleButton) {
                dragging = "pan";
                last = Qt.point(event.x, event.y);
                return;
            }
            const local = root.point(event.x, event.y, true);
            const i = root.backend.hit(local.x, local.y);
            const ctrl = !!(event.modifiers & Qt.ControlModifier);
            if (ctrl && i < 0) {
                dragging = "pan";
                last = Qt.point(event.x, event.y);
                return;
            }
            start = root.point(event.x, event.y, ctrl);
            last = start;
            if (root.viewport) {
                dragging = "viewport";
                return;
            }
            if ((event.modifiers & Qt.AltModifier) && !(event.modifiers & Qt.ShiftModifier) && i >= 0) {
                root.backend.action("cycle", local);
                return;
            }
            if (event.button === Qt.RightButton) {
                if (i >= 0 && !root.doc.items[i].selected)
                    root.backend.select(i);
                context.popup();
                return;
            }
            if (root.editor.tool === "text") {
                root.backend.insert("text", Qt.rect(start.x, start.y, 0, 0), KI18n.i18n("Text"));
                root.editor.tool = "select";
                root.editText(true);
            } else if (root.editor.tool !== "select")
                dragging = "draw";
            else if (i < 0) {
                root.backend.select(-1);
                dragging = "marquee";
            } else {
                const toggle = ctrl || (!!(event.modifiers & Qt.ShiftModifier) && !root.doc.items[i].selected);
                if (toggle || !root.doc.items[i].selected)
                    root.backend.select(i, toggle);
                if (!toggle)
                    dragging = "move";
            }
        }
        onPositionChanged: event => {
            if (!pressed || !dragging)
                return;
            if (dragging === "pan") {
                root.panX += event.x - last.x;
                root.panY += event.y - last.y;
                last = Qt.point(event.x, event.y);
                return;
            }
            const pt = root.point(event.x, event.y, !!(event.modifiers & Qt.ControlModifier));
            if (dragging === "move" && (event.modifiers & Qt.ShiftModifier)) {
                if (event.modifiers & Qt.AltModifier)
                    pt.y = start.y;
                else
                    pt.x = start.x;
            }
            const dx = pt.x - last.x, dy = pt.y - last.y;
            last = pt;
            if (dragging === "move")
                root.backend.action("move", Qt.point(dx, dy));
            if (dragging === "viewport")
                root.moveViewport(dx, dy);
        }
        onCanceled: dragging = ""
        onReleased: {
            if (dragging === "draw") {
                root.backend.insert(root.editor.tool, area.width > 2 && area.height > 2 ? area : Qt.rect(start.x, start.y, 300, 160));
                root.editor.tool = "select";
            }
            if (dragging === "marquee" && area.width > 2 && area.height > 2)
                root.backend.action("marquee", area);
            dragging = "";
            root.backend.action("commit");
        }
        onDoubleClicked: event => {
            if (root.item.type === "text") {
                const placeholder = root.item.text === "%s";
                root.editText(placeholder);
                if (placeholder)
                    return;
                const pt = input.mapFromItem(mouse, event.x, event.y);
                input.cursorPosition = input.positionAt(pt.x, pt.y);
            }
        }
        onWheel: event => {
            if (event.modifiers & Qt.ControlModifier)
                root.scaleTo(root.ratio * (event.angleDelta.y > 0 ? 1.1 : 1 / 1.1));
            else {
                root.panY += event.angleDelta.y / 3;
                root.panX += event.angleDelta.x / 3;
            }
        }
    }
    TextEdit {
        id: input
        visible: root.typing >= 0
        horizontalAlignment: root.item.align === 2 ? TextEdit.AlignRight : root.item.align === 4 ? TextEdit.AlignHCenter : TextEdit.AlignLeft
        width: Math.max(4, root.item.w || 1)
        x: paper.x + (root.item.x || 0) * root.ratio
        y: paper.y + (root.item.y || 0) * root.ratio
        scale: root.ratio * (root.item.zoom || 100) / 100
        transformOrigin: Item.TopLeft
        rotation: root.item.rz || 0
        font.family: root.item.family || ""
        font.weight: root.item.weight || 400
        font.italic: !!root.item.italic
        font.pixelSize: root.item.size || 64
        font.letterSpacing: root.item.letter || 0
        color: "transparent"
        selectedTextColor: root.editor.palette.highlightedText
        selectionColor: root.editor.palette.highlight
        textFormat: TextEdit.PlainText
        selectByMouse: true
        cursorDelegate: Rectangle {
            width: Math.max(2, 1 / root.ratio)
            color: root.editor.palette.highlight
        }
        onCursorPositionChanged: if (activeFocus)
            root.savedCursor = cursorPosition
        onTextChanged: if (visible && text !== root.item.text)
            root.backend.change({
                text: text
            })
        Keys.onEscapePressed: root.stopTyping()
    }
    Rectangle {
        id: handle
        property rect bounds: root.viewport ? root.viewRect : root.item.bounds || Qt.rect(0, 0, 0, 0)
        visible: root.viewport !== "" || root.doc.selected === 1
        x: paper.x + (bounds.x + bounds.width) * root.ratio - width / 2
        y: paper.y + (bounds.y + bounds.height) * root.ratio - height / 2
        width: 10
        height: 10
        radius: 2
        color: root.editor.palette.highlight
        border.color: "#202020"
        MouseArea {
            anchors.fill: parent
            anchors.margins: -4
            cursorShape: Qt.SizeFDiagCursor
            property rect origin
            onPressed: {
                root.stopTyping();
                origin = handle.bounds;
            }
            onPositionChanged: event => {
                if (!pressed)
                    return;
                const pos = mapToItem(root, event.x, event.y);
                const p = root.point(pos.x, pos.y);
                const centered = !!(event.modifiers & Qt.ShiftModifier);
                const cx = origin.x + origin.width / 2, cy = origin.y + origin.height / 2;
                const w = Math.max(1, centered ? 2 * (p.x - cx) : p.x - origin.x);
                const h = Math.max(1, centered ? 2 * (p.y - cy) : p.y - origin.y);
                if (root.viewport) {
                    const height = root.lockView ? w * root.doc.height / root.doc.width : h;
                    root.updateViewport(Qt.rect(centered ? cx - w / 2 : origin.x, centered ? cy - height / 2 : origin.y, w, height));
                } else {
                    root.resizeItem(w, h, false);
                    if (centered)
                        root.backend.action("centerAt", Qt.point(cx, cy));
                }
            }
            onReleased: root.backend.action("commit")
        }
    }
    EditorMenu {
        id: context
        MenuItem {
            text: KI18n.i18n("Copy")
            enabled: root.doc.selected > 0
            onTriggered: root.backend.action("copy")
        }
        MenuItem {
            text: KI18n.i18n("Paste")
            onTriggered: root.backend.action("paste")
        }
        MenuItem {
            text: KI18n.i18n("Duplicate")
            enabled: root.doc.selected > 0
            onTriggered: root.backend.action("duplicate")
        }
        MenuItem {
            text: KI18n.i18n("Delete")
            enabled: root.doc.selected > 0
            onTriggered: root.backend.action("remove")
        }
    }
    Keys.onPressed: event => {
        const step = (event.modifiers & Qt.ShiftModifier) ? 10 : 1;
        const dx = event.key === Qt.Key_Left ? -step : event.key === Qt.Key_Right ? step : 0;
        const dy = event.key === Qt.Key_Up ? -step : event.key === Qt.Key_Down ? step : 0;
        if (root.viewport) {
            if (dx || dy)
                root.moveViewport(dx, dy);
            event.accepted = true;
            return;
        }
        if (dx || dy)
            root.backend.action("move", Qt.point(dx, dy));
        else if (event.key === Qt.Key_Delete || event.key === Qt.Key_Backspace)
            root.backend.action("remove");
        else if (event.key === Qt.Key_PageUp || event.key === Qt.Key_PageDown)
            root.backend.action("arrange", event.key === Qt.Key_PageUp ? "up" : "down");
        else
            return;
        event.accepted = true;
    }
}
