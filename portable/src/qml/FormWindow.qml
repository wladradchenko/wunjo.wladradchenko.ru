// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ClipJobWindow {
    id: root
    title: initial.title
    readonly property bool choose: initial.choices.length > 0
    canSubmit: choose ? choices.currentIndex >= 0 : input.text.trim().length > 0
    onSubmitted: {
        backend.accept({value: choose ? choices.currentText : input.text})
        close()
    }
    Label { id: label; text: root.initial.label; Layout.fillWidth: true; wrapMode: Text.Wrap }
    SettingsField {
        id: input
        objectName: "value"
        visible: !root.choose
        Accessible.name: label.text
        text: root.initial.value
        onAccepted: root.submit()
    }
    EditorComboBox {
        id: choices
        Layout.fillWidth: true
        Layout.minimumWidth: 100
        visible: root.choose
        Accessible.name: label.text
        model: root.initial.choices
    }
    onVisibleChanged: if (visible) {
        if (choose) choices.forceActiveFocus()
        else {
            input.forceActiveFocus()
            input.selectAll()
        }
    }
}
