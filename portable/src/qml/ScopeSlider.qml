// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls

Slider {
    id: slider
    property bool resettable: false
    signal resetRequested()
    padding: 0
    implicitWidth: vertical ? 22 : 96
    implicitHeight: vertical ? 120 : 22
    opacity: enabled ? 1 : 0.5
    MouseArea {
        anchors.fill: parent
        enabled: slider.resettable
        acceptedButtons: Qt.RightButton | Qt.MiddleButton
        onPressed: slider.resetRequested()
    }
}
