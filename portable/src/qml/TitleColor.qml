// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls

import QtQuick.Dialogs as Dialogs

Button {
    id: root
    required property color value
    required property string label
    signal edited(string color)
    implicitWidth: 68
    implicitHeight: 32
    Accessible.name: label
    ToolTip.visible: hovered
    ToolTip.text: label + "  " + value.toString()
    contentItem: Item {
        Rectangle {
            anchors.fill: parent
            color: "white"
            radius: 2
        }
        Rectangle {
            width: parent.width / 2
            height: parent.height
            color: "#505050"
            radius: 2
        }
        Rectangle {
            anchors.fill: parent
            color: root.value
            radius: 2
            border.color: root.palette.mid
        }
    }
    onClicked: {
        picker.selectedColor = value;
        picker.open();
    }
    Dialogs.ColorDialog {
        id: picker
        title: root.label
        options: Dialogs.ColorDialog.ShowAlphaChannel | Dialogs.ColorDialog.DontUseNativeDialog
        onAccepted: root.edited(selectedColor.toString())
    }
}
