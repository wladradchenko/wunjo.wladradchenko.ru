// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ClipJobWindow {
    id: root
    readonly property int minimum: initial.streams > initial.missing ? 0 : 1
    property int count: minimum
    title: KI18n.i18n("Missing Audio Tracks")
    preferredWidth: 490
    onSubmitted: {
        backend.accept({count: initial.mirror + (custom.checked ? count : initial.missing)})
        close()
    }
    Label {
        Layout.fillWidth: true
        wrapMode: Text.Wrap
        visible: root.initial.mirror > 0
        text: KI18n.i18np("The video track needs %1 additional track before creating mirror track.",
                          "The video track needs %1 additional tracks before creating mirror track.", root.initial.mirror)
    }
    Label {
        Layout.fillWidth: true
        wrapMode: Text.Wrap
        text: KI18n.i18np("The selected clip needs %1 additional audio track for %2 audio stream.",
                          "The selected clip needs %1 additional audio tracks for %2 audio streams.", root.initial.missing, root.initial.streams)
    }
    ButtonGroup { id: options }
    RadioButton {
        ButtonGroup.group: options
        checked: true
        text: KI18n.i18n("Create all required tracks (%1)", root.initial.missing)
    }
    RowLayout {
        RadioButton {
            id: custom
            objectName: "custom"
            ButtonGroup.group: options
            Layout.fillWidth: true
            text: KI18n.i18n("Create custom number of tracks:")
        }
        SettingsSpinBox {
            Layout.preferredWidth: 90
            from: root.minimum
            to: Math.max(1, root.initial.missing)
            enabled: custom.checked
            number: root.count
            onNumberEdited: n => root.count = n
        }
    }
}
