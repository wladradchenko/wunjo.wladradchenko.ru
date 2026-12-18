// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls.Basic as Basic
import org.kde.kirigami as Kirigami

Basic.SpinBox {
    id: control

    // Side-by-side buttons can consume the entire numeric field at compact widths.
    leftPadding: mirrored ? 26 : 8
    rightPadding: mirrored ? 8 : 26
    component Step: Rectangle {
        id: step
        required property bool increment
        readonly property bool pressed: increment ? control.up.pressed : control.down.pressed
        readonly property bool hovered: increment ? control.up.hovered : control.down.hovered
        implicitWidth: 24
        implicitHeight: 15
        height: control.height / 2
        x: control.mirrored ? 0 : control.width - width
        y: increment ? 0 : height
        color: pressed ? control.palette.mid : hovered ? control.palette.button : "transparent"
        Kirigami.Icon {
            anchors.centerIn: parent
            width: 14
            height: 14
            source: step.increment ? "go-up" : "go-down"
            isMask: true
            color: control.palette.text
            opacity: enabled ? 0.8 : 0.35
        }
    }
    up.indicator: Step { increment: true }
    down.indicator: Step { increment: false }
}
