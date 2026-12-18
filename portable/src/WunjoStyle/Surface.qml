// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick

Rectangle {
    required property var control
    property bool flat: false
    property bool field: false
    property bool selected: false
    property bool pressed: false
    readonly property bool focusRing: field ? control.activeFocus : control.visualFocus
    readonly property color ink: control.palette.link
    readonly property color fill: field ? control.palette.base : control.palette.button
    radius: 6
    color: pressed ? Qt.tint(fill, Qt.alpha(ink, 0.26))
         : selected ? Qt.tint(fill, Qt.alpha(ink, 0.16))
         : control.hovered ? Qt.tint(flat ? "transparent" : fill, Qt.alpha(control.palette.text, 0.08))
         : flat ? "transparent" : fill
    border.color: focusRing ? ink : selected ? Qt.alpha(ink, 0.35)
                : flat ? "transparent" : Qt.alpha(control.palette.text, control.hovered ? 0.19 : 0.065)
    opacity: control.enabled ? 1 : 0.56
}
