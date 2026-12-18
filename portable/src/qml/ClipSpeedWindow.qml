// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: initial.single ? KI18n.i18n("Clip Speed") : KI18n.i18n("Clips Speed")
    preferredWidth: 490
    readonly property int fieldWidth: initial.duration > 0 ? 154 : Math.max(96, Math.ceil(speedField.contentWidth) + 54)
    property real speed: initial.speed
    readonly property real sourceFrames: initial.duration * initial.speed
    readonly property int duration: Math.max(1, Math.round(sourceFrames / speed))
    property string warningText: ""
    property bool dismissed: false
    canSubmit: speed > 0 && speedField.acceptableInput
    onSubmitted: {
        speedField.commit()
        backend.accept({speed: reverse.checked ? -speed : speed, pitch: pitch.checked})
        close()
    }

    function setSpeed(value) {
        const low = initial.minimum
        const high = initial.maximum
        warningText = value < low ? KI18n.i18n("Minimum speed is %1", low)
                    : value > high ? KI18n.i18n("Maximum speed is %1", high) : ""
        speed = Math.min(high, Math.max(low, value))
    }

    GridLayout {
        columns: 3
        columnSpacing: 10
        rowSpacing: 8
        Layout.fillWidth: true
        Label { text: KI18n.i18n("Speed") }
        ScopeSlider {
            Layout.fillWidth: true
            from: 0
            to: 100
            stepSize: 1
            value: Math.floor(Math.log(root.speed) * 12)
            onMoved: root.setSpeed(Math.exp(value / 12))
        }
        SpeedField {
            id: speedField
            objectName: "speedField"
            Layout.preferredWidth: root.fieldWidth
            Layout.maximumWidth: root.fieldWidth
            speed: root.speed
            onEdited: n => root.setSpeed(n)
        }
        Label {
            Layout.columnSpan: 2
            visible: root.initial.duration > 0
            text: KI18n.i18n("Duration")
        }
        ClipTimeField {
            relativeEditing: true
            objectName: "durationField"
            visible: root.initial.duration > 0
            Layout.preferredWidth: root.fieldWidth
            Layout.maximumWidth: root.fieldWidth
            backend: root.backend
            frame: root.duration
            minimumFrame: 1
            onFrameEdited: n => root.setSpeed(root.sourceFrames / n)
            onSubmitted: root.submit()
        }
    }
    Flow {
        Layout.fillWidth: true
        spacing: 12
        CheckBox {
            id: pitch
            text: KI18n.i18n("Pitch compensation")
            checked: root.initial.pitch
            enabled: root.initial.pitchAvailable
            ToolTip.visible: !enabled && hover.hovered
            ToolTip.text: KI18n.i18n("MLT must be compiled with rubberband library to enable pitch correction")
            HoverHandler { id: hover; enabled: true }
        }
        CheckBox { id: reverse; text: KI18n.i18n("Reverse clip"); checked: root.initial.reverse }
    }
    SettingsNotice {
        visible: warning || (root.initial.playlist && !root.dismissed)
        showIcon: false
        warning: root.warningText.length > 0
        text: warning ? root.warningText : KI18n.i18n("Speed effect will render better when used on single high fps clips")
        actionText: warning ? "" : KI18n.i18n("Close")
        onActionTriggered: root.dismissed = true
    }
}
