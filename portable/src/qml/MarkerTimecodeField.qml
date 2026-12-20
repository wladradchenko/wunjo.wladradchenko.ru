/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import org.kde.ki18n
import org.kde.kirigami as Kirigami

TextField {
    id: field
    required property var backend
    required property int frame
    property int offset: 0
    property int minimumFrame: 0
    property int maximumFrame: 2147483647
    signal frameEdited(int value)
    signal submitted()

    selectByMouse: true
    rightPadding: 28
    horizontalAlignment: TextInput.AlignRight
    validator: RegularExpressionValidator {
        regularExpression: field.backend?.frameDisplay ? /[0-9]{1,10}/ : /[0-9]{2}:[0-5][0-9]:[0-5][0-9][:;][0-9]{2,3}/
    }

    function refresh() {
        if (backend)
            text = backend.formatFrame(frame, offset)
    }

    function adjust(value) {
        if (readOnly)
            return
        const limited = Math.max(minimumFrame, Math.min(maximumFrame, value))
        if (limited !== frame)
            frameEdited(limited)
        refresh()
    }

    function commit() {
        if (backend && acceptableInput && text !== backend.formatFrame(frame, offset))
            adjust(backend.parseFrame(text, offset))
        else
            refresh()
    }

    Component.onCompleted: refresh()
    onFrameChanged: refresh()
    onActiveFocusChanged: {
        if (!activeFocus)
            commit()
    }
    onAccepted: {
        commit()
        submitted()
    }
    Keys.onUpPressed: event => adjust(frame + (event.modifiers & Qt.ControlModifier ? 5 : 1))
    Keys.onDownPressed: event => adjust(frame - (event.modifiers & Qt.ControlModifier ? 5 : 1))
    Column {
        anchors.right: parent.right
        anchors.rightMargin: 4
        anchors.verticalCenter: parent.verticalCenter

        StepButton {
            direction: 1
            symbol: "go-up"
            Accessible.name: KI18n.i18n("Increase by one frame")
            enabled: !field.readOnly && field.frame < field.maximumFrame
        }
        StepButton {
            direction: -1
            symbol: "go-down"
            Accessible.name: KI18n.i18n("Decrease by one frame")
            enabled: !field.readOnly && field.frame > field.minimumFrame
        }
    }

    component StepButton: ToolButton {
        id: step
        required property int direction
        required property string symbol
        width: 20
        height: Math.floor(field.height / 2) - 2
        // The regular button's 6 px padding leaves only 2 px for the chevron.
        padding: 0
        horizontalPadding: 2
        focusPolicy: Qt.NoFocus
        autoRepeat: true
        onClicked: field.adjust(field.frame + direction)
        contentItem: Kirigami.Icon {
            source: step.symbol
            color: step.palette.buttonText
            isMask: true
        }
    }

    WheelHandler {
        enabled: field.activeFocus && !field.readOnly
        onWheel: event => {
            if (event.angleDelta.y !== 0)
                field.adjust(field.frame + Math.sign(event.angleDelta.y))
        }
    }
}
