// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Layouts

SettingsSpinBox {
    id: field
    required property var backend
    required property string setting
    Layout.preferredWidth: 100
    implicitHeight: 32
    leftPadding: 7
    enabled: backend.editable(setting)
    number: backend.values[setting]
    onNumberEdited: newValue => backend.setValue(setting, newValue)
    Rectangle {
        anchors.fill: parent
        color: "transparent"
        border.color: field.activeFocus ? field.palette.highlight : field.palette.mid
        radius: 4
    }
}
