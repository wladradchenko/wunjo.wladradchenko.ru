// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.Slider {
    id: slider
    padding: 4
    implicitWidth: vertical ? 22 : 128
    implicitHeight: vertical ? 128 : 22
    background: Rectangle {
        x: slider.vertical ? (slider.width - width) / 2 : slider.handle.width / 2
        y: slider.vertical ? slider.handle.height / 2 : (slider.height - height) / 2
        width: slider.vertical ? 4 : Math.max(0, slider.width - slider.handle.width)
        height: slider.vertical ? Math.max(0, slider.height - slider.handle.height) : 4
        radius: 2
        color: Qt.alpha(slider.palette.windowText, 0.2)
        Rectangle {
            anchors.bottom: parent.bottom
            width: slider.vertical ? parent.width : parent.width * slider.position
            height: slider.vertical ? parent.height * (1 - slider.visualPosition) : parent.height
            x: !slider.vertical && slider.mirrored ? parent.width - width : 0
            color: slider.palette.link
            radius: 2
        }
    }
    handle: Rectangle {
        implicitWidth: 14
        implicitHeight: 14
        x: (slider.vertical ? 0.5 : slider.visualPosition) * (slider.width - width)
        y: (slider.vertical ? slider.visualPosition : 0.5) * (slider.height - height)
        radius: 7
        color: slider.hovered || slider.pressed || slider.visualFocus ? slider.palette.link : slider.palette.windowText
    }
}
