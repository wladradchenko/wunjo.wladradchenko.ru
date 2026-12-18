// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
EditorComboBox {
    id: field
    required property var backend
    required property string setting
    property bool available: true
    property bool named: false
    Layout.fillWidth: true
    Layout.minimumWidth: 80
    Layout.maximumWidth: 410
    implicitHeight: 32
    wheelEnabled: false
    focusPolicy: Qt.StrongFocus
    popup.focus: false
    enabled: available && backend.editable(setting) && count > 0
    textRole: named ? "name" : ""
    valueRole: named ? "value" : ""
    currentIndex: {
        const selected = backend.values[setting]
        if (!count)
            return -1
        const index = named ? model.findIndex(item => item.value === selected) : selected
        return index >= 0 && index < count ? index : 0
    }
    onActivated: backend.setValue(setting, named ? currentValue : currentIndex)
}
