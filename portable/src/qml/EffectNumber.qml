// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Basic as Basic
import QtQuick.Layouts
import org.kde.ki18n

RowLayout {
    id: root
    required property var host
    required property real number
    required property real minimum
    required property real maximum
    required property real reset
    required property string label
    property int decimals: 0
    property string suffix
    property bool compact
    property bool odd
    property bool channel
    property bool stretch
    property var references: null
    property var restorePreview: null
    property real stepOverride: 0
    property color channelColor
    readonly property real span: maximum - minimum
    readonly property real step: stepOverride > 0 ? stepOverride : channel ? 0.01 : odd ? 2 : decimals === 0 ? 1
        : Math.max(10 ** -decimals, span / (span > 10000 ? 1000 : 100))
    readonly property real displayValue: dragActive ? draft : number
    property real draft
    property real origin
    property bool dragActive
    property bool live
    property int mode
    signal edited(real value, bool undo)
    spacing: 4

    function rounded(value: real): real {
        const bounded = Math.max(minimum, Math.min(maximum, value))
        return odd ? minimum + Math.floor((bounded - minimum) / 2) * 2 : Number(bounded.toFixed(decimals))
    }
    function submit(value: real) {
        const next = rounded(value)
        if (next !== number)
            edited(next, true)
    }
    function beginDrag() {
        origin = number
        draft = origin
        live = host.directUpdate()
        mode = host.dragMode()
        dragActive = true
    }
    function moveDrag(value: real) {
        const next = rounded(value)
        if (next === draft) return
        draft = next
        if (live) edited(next, false)
    }
    function endDrag(cancel: bool) {
        if (!dragActive) return
        dragActive = false
        // Undo must start at the original value, even after live previews.
        if (live && restorePreview) restorePreview()
        else if (live && origin !== draft) edited(origin, false)
        if (!cancel && draft !== origin) edited(draft, true)
    }
    function nudge(direction: int, modifiers: int) {
        const multiplier = modifiers & Qt.ControlModifier ? 10 : modifiers & Qt.ShiftModifier ? 0.1 : 1
        submit(number + direction * Math.max(odd ? 2 : 10 ** -decimals, step * multiplier))
    }
    function evaluate(text: string): real {
        if (references) {
            text = text.replace(/%([xywhso])\b/g, (token, key) => {
                const value = references[key]
                if (value === undefined) return token
                const decimal = Qt.locale().decimalPoint
                return "(" + String(value).replace(".", decimal) + ")"
            })
        }
        return host.evaluateNumber(text, number)
    }
    function format(value: real): string {
        const locale = Qt.locale()
        locale.numberOptions = Locale.OmitGroupSeparator
        return value.toLocaleString(locale, 'f', decimals)
    }

    component AdjustArea: MouseArea {
        required property bool track
        property real start
        property real previous
        property real running
        acceptedButtons: Qt.LeftButton | Qt.RightButton | Qt.MiddleButton
        cursorShape: track ? Qt.PointingHandCursor : Qt.SizeHorCursor
        preventStealing: true
        onPressed: mouse => {
            if (mouse.button !== Qt.LeftButton) return
            start = previous = mouse.x
            if (track) {
                slider.forceActiveFocus()
                root.beginDrag()
                if (root.mode === 0) adjust(mouse.x, mouse.modifiers)
            }
            running = root.number
        }
        function adjust(x: real, modifiers: int) {
            if (track && root.mode === 0) {
                root.moveDrag(root.minimum + root.span * (x - slider.leftPadding) / Math.max(1, slider.availableWidth))
            } else {
                let delta = x - previous
                if (modifiers & Qt.ControlModifier) delta *= 2
                if (modifiers & Qt.ShiftModifier) delta /= 2
                if (root.mode === 2) delta *= Math.abs(delta)
                running = Math.min(root.maximum, Math.max(root.minimum, running + delta * root.step))
                root.moveDrag(running)
            }
            previous = x
        }
        onPositionChanged: mouse => {
            if (!(mouse.buttons & Qt.LeftButton)) return
            if (!root.dragActive && Math.abs(mouse.x - start) >= 6)
                root.beginDrag()
            if (root.dragActive) adjust(mouse.x, mouse.modifiers)
        }
        onReleased: mouse => {
            if (mouse.button === Qt.MiddleButton) root.submit(root.reset)
            else if (mouse.button === Qt.RightButton) menu.popup()
            else if (root.dragActive) root.endDrag(false)
            else if (!track) {
                field.forceActiveFocus()
                field.selectAll()
            }
        }
        onCanceled: root.endDrag(true)
        onWheel: wheel => {
            wheel.accepted = field.activeFocus || slider.activeFocus
            if (wheel.accepted) root.nudge(Math.sign(wheel.angleDelta.y), wheel.modifiers)
        }
    }

    Slider {
        id: slider
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        visible: !root.compact && root.width >= 120
        implicitHeight: 27
        Accessible.name: root.label
        from: root.minimum
        to: root.maximum
        value: root.displayValue
        Keys.onLeftPressed: event => root.nudge(-1, event.modifiers)
        Keys.onRightPressed: event => root.nudge(1, event.modifiers)
        Keys.onUpPressed: event => root.nudge(1, event.modifiers)
        Keys.onDownPressed: event => root.nudge(-1, event.modifiers)
        wheelEnabled: false
        onMoved: root.submit(value)
        AdjustArea { anchors.fill: parent; track: true }
    }

    Basic.TextField {
        id: field
        Layout.fillWidth: root.channel || root.stretch
        Layout.minimumWidth: 0
        Layout.preferredWidth: root.channel ? 46 : Math.max(84, metrics.advanceWidth + 16)
        implicitHeight: 27
        Accessible.name: root.label
        horizontalAlignment: TextInput.AlignHCenter
        verticalAlignment: TextInput.AlignVCenter
        leftPadding: 2
        rightPadding: 2
        topPadding: 0
        bottomPadding: 0
        font.pixelSize: root.channel ? 12 : 13
        color: palette.text
        background: Rectangle {
            radius: 5
            color: field.palette.base
            border.color: field.activeFocus ? field.palette.highlight : Qt.alpha(field.palette.text, field.hovered ? 0.42 : 0.18)
        }
        selectByMouse: true
        inputMethodHints: Qt.ImhFormattedNumbersOnly
        maximumLength: 128
        readonly property string units: root.suffix ? " " + root.suffix : ""
        text: root.format(root.displayValue) + (activeFocus ? "" : units)
        Rectangle {
            visible: root.channel
            anchors.bottom: parent.bottom
            anchors.bottomMargin: 2
            anchors.horizontalCenter: parent.horizontalCenter
            width: Math.max(0, parent.width - 10)
            height: 2
            color: root.channelColor
        }
        TextMetrics {
            id: metrics
            font: field.font
            text: root.format(root.maximum) + field.units
        }
        onEditingFinished: {
            if (!activeFocus && text === root.format(root.number) + units) return
            const result = root.evaluate(text)
            if (text !== root.format(root.number)) root.submit(result)
            focus = false
        }
        Keys.onEscapePressed: {
            text = Qt.binding(() => root.format(root.displayValue) + (activeFocus ? "" : units))
            focus = false
        }
        Keys.onUpPressed: event => root.nudge(1, event.modifiers)
        Keys.onDownPressed: event => root.nudge(-1, event.modifiers)
        AdjustArea {
            track: false
            anchors.fill: parent
            acceptedButtons: Qt.RightButton | Qt.MiddleButton | (field.activeFocus ? Qt.NoButton : Qt.LeftButton)
        }
    }
    EditorMenu {
        id: menu
        popupType: Popup.Window
        onAboutToShow: {
            root.mode = root.host.dragMode()
            root.live = root.host.directUpdate()
        }
        EditorMenu {
            title: KI18n.i18n("Scaling")
            popupType: Popup.Window
            Repeater {
                model: [KI18n.i18n("Normal scale"), KI18n.i18n("Pixel scale"), KI18n.i18n("Nonlinear scale")]
                MenuItem {
                    required property string modelData
                    required property int index
                    text: modelData
                    checkable: true
                    checked: root.mode === index
                    onTriggered: root.host.setDragMode(index)
                }
            }
        }
        MenuItem {
            text: KI18n.i18n("Direct update")
            checkable: true
            checked: root.live
            onTriggered: root.host.setDirectUpdate(checked)
        }
        MenuItem {
            text: KI18n.i18n("Reset value")
            icon.name: "edit-undo"
            onTriggered: root.submit(root.reset)
        }
    }
}
