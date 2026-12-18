// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.Slider {
    id: slider
    property bool resettable: false
    signal resetRequested()
    padding: 0
    implicitWidth: vertical ? 22 : 96
    implicitHeight: vertical ? 120 : 22
    opacity: enabled ? 1 : 0.5
    background: Rectangle {
        x: slider.vertical ? (slider.width - width) / 2 : slider.handle.width / 2
        y: slider.vertical ? slider.handle.height / 2 : (slider.height - height) / 2
        width: slider.vertical ? 4 : slider.width - slider.handle.width
        height: slider.vertical ? slider.height - slider.handle.height : 4
        radius: 2
        color: Qt.alpha(slider.palette.windowText, 0.2)
    }
    handle: Rectangle {
        width: slider.vertical ? 16 : 10
        height: slider.vertical ? 18 : 14
        x: (slider.vertical ? 0.5 : slider.visualPosition) * (slider.width - width)
        y: (slider.vertical ? slider.visualPosition : 0.5) * (slider.height - height)
        radius: 3
        color: slider.hovered || slider.pressed || slider.visualFocus ? slider.palette.link : Qt.alpha(slider.palette.windowText, 0.8)
        Rectangle {
            anchors.centerIn: parent
            width: slider.vertical ? parent.width - 4 : 1
            height: slider.vertical ? 1 : parent.height - 4
            color: slider.palette.window
        }
    }
    MouseArea {
        anchors.fill: parent
        enabled: slider.resettable
        acceptedButtons: Qt.RightButton | Qt.MiddleButton
        onPressed: slider.resetRequested()
    }
}
