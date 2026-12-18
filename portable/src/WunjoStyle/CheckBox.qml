// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic
import org.kde.kirigami as Kirigami

Basic.CheckBox {
    id: control
    spacing: 7
    indicator: Rectangle {
        implicitWidth: 17
        implicitHeight: 17
        x: control.mirrored ? control.width - width - control.rightPadding : control.leftPadding
        y: Math.round((control.height - height) / 2)
        radius: 5
        color: control.checked ? control.palette.highlight : control.palette.base
        border.color: control.checked || control.visualFocus || control.hovered
                      ? control.palette.link : Qt.alpha(control.palette.text, 0.32)
        Rectangle {
            anchors.centerIn: parent
            width: 9
            height: 2
            visible: control.checkState === Qt.PartiallyChecked
            color: control.palette.text
        }
        Kirigami.Icon {
            anchors.centerIn: parent
            visible: control.checkState === Qt.Checked
            source: "dialog-ok"
            isMask: true
            width: 14
            height: 14
            color: control.palette.highlightedText
        }
    }
    contentItem: Text {
        text: control.text
        color: control.palette.windowText
        font: control.font
        leftPadding: control.mirrored ? 0 : control.indicator.width + control.spacing
        rightPadding: control.mirrored ? control.indicator.width + control.spacing : 0
        wrapMode: Text.Wrap
        verticalAlignment: Text.AlignVCenter
    }
}
