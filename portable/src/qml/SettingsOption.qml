// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
CheckBox {
    id: option
    required property var backend
    required property string setting
    property bool available: true
    Layout.fillWidth: true
    enabled: available && backend.editable(setting)
    checked: backend.values[setting]
    topPadding: 0
    bottomPadding: 0
    implicitHeight: Math.max(26, implicitContentHeight)
    contentItem: Label {
        text: option.text
        font: option.font
        leftPadding: option.mirrored ? 0 : option.indicator.width + option.spacing
        rightPadding: option.mirrored ? option.indicator.width + option.spacing : 0
        wrapMode: Text.WordWrap
        verticalAlignment: Text.AlignVCenter
    }
    onToggled: backend.setValue(setting, checked)
}
