// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Effects

Rectangle {
    id: surface
    property bool floating: true
    property bool stacked: false
    readonly property bool dark: colors.window.hslLightness < 0.5
    implicitHeight: stacked ? 76 : 48
    SystemPalette { id: colors }
    color: floating ? Qt.alpha(colors.window, 0.98) : colors.window
    radius: floating ? 10 : 0
    RectangularShadow {
        anchors.fill: parent
        z: -1
        visible: surface.floating
        radius: surface.radius
        offset: Qt.vector2d(0, 2)
        blur: surface.dark ? 20 : 12
        spread: surface.dark ? 2 : 0
        color: surface.dark ? "#b0000000" : "#18000000"
    }
    // Gaps between buttons must not trigger playback or place a mask point.
    MouseArea { anchors.fill: parent; enabled: surface.floating; acceptedButtons: Qt.AllButtons }
}
