// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import org.kde.kirigami as Kirigami

Column {
    id: hint
    required property string symbol
    required property string message
    width: Math.max(0, Math.min(246, parent.width - 24))
    anchors.horizontalCenter: parent.horizontalCenter
    y: Math.max(0, (parent.height - height) * 0.35)
    spacing: 10
    Kirigami.Icon {
        visible: hint.parent.height >= caption.implicitHeight + 50
        anchors.horizontalCenter: parent.horizontalCenter
        width: 25
        height: 25
        source: hint.symbol
        color: hint.palette.link
        opacity: 0.72
        isMask: true
    }
    Label {
        id: caption
        width: parent.width
        text: hint.message
        color: Qt.tint(hint.palette.window, Qt.alpha(hint.palette.windowText, 0.72))
        wrapMode: Text.Wrap
        horizontalAlignment: Text.AlignHCenter
    }
}
