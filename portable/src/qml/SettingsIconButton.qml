// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import org.kde.kirigami as Kirigami

ToolButton {
    id: button
    required property string symbol
    required property string label
    property int symbolSize: 16
    implicitWidth: 32
    implicitHeight: 32
    Accessible.name: label
    ToolTip.visible: hovered
    ToolTip.delay: 450
    ToolTip.text: label
    contentItem: Item {
        Kirigami.Icon {
            anchors.centerIn: parent
            width: button.symbolSize
            height: button.symbolSize
            source: button.symbol
            color: button.checked ? button.palette.link : button.palette.windowText
            isMask: true
        }
    }
}
