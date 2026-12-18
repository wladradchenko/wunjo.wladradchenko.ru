// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
SettingsScrollView {
    id: root
    required property var backend
    readonly property string searchText: [toggle.text, heading.text, device.text, path.text].join("\n")
    leftPadding: 16
    Label {
        Layout.fillWidth: true
        visible: !root.backend.supported
        text: Qt.platform.os === "windows"
            ? KI18n.i18n("For device configuration see <a href=\"https://docs.wunjo.online/make/getting_started/configure_wunjo/configuration_jogshuttle.html#windows\">our documentation</a>.")
            : KI18n.i18n("Jog Shuttle device disabled.")
        wrapMode: Text.WordWrap
        onLinkActivated: link => Qt.openUrlExternally(link)
    }
    CheckBox {
        id: toggle
        visible: root.backend.supported
        text: KI18n.i18n("Enable Jog Shuttle device")
        enabled: root.backend.editable("enableshuttle")
        checked: !!root.backend.values.enableshuttle
        onToggled: {
            root.backend.setValue("enableshuttle", checked)
            if (checked)
                root.backend.refresh()
        }
    }
    Label { id: heading; visible: root.backend.supported; text: KI18n.i18n("Device Configuration"); font.weight: Font.DemiBold }
    GridLayout {
        Layout.fillWidth: true
        visible: root.backend.supported
        enabled: toggle.checked
        columns: 2
        columnSpacing: 14
        rowSpacing: 7
        Label { id: device; text: KI18n.i18n("Device name:") }
        RowLayout {
            Layout.fillWidth: true
            EditorComboBox {
                Layout.fillWidth: true
                Layout.maximumWidth: 410
                implicitHeight: 32
                model: root.backend.devices
                textRole: "name"
                valueRole: "value"
                currentIndex: model.findIndex(entry => entry.value === root.backend.values.shuttledevice)
                enabled: count > 0 && root.backend.editable("shuttledevice")
                displayText: count ? currentText : KI18n.i18n("No devices found")
                Accessible.name: device.text
                onActivated: root.backend.selectDevice(currentValue)
            }
            SettingsIconButton { label: KI18n.i18n("Refresh devices"); symbol: "view-refresh"; onClicked: root.backend.refresh() }
        }
        Label { id: path; text: KI18n.i18n("Device:") }
        SettingsField {
            Layout.maximumWidth: 410
            enabled: root.backend.editable("shuttledevice")
            text: root.backend.values.shuttledevice ?? ""
            Accessible.name: path.text
            onEditingFinished: if (text !== root.backend.values.shuttledevice) root.backend.selectDevice(text)
        }
    }
    Repeater {
        model: toggle.checked ? root.backend.buttonCount : 0
        delegate: RowLayout {
            id: mapping
            required property int index
            Layout.fillWidth: true
            Label { id: keyLabel; Layout.preferredWidth: 115; text: KI18n.i18n("Button %1", mapping.index + 1) }
            EditorComboBox {
                Layout.fillWidth: true
                Layout.maximumWidth: 410
                implicitHeight: 32
                wheelEnabled: false
                enabled: root.backend.editable("shuttlebuttons")
                model: root.backend.actions
                textRole: "name"
                valueRole: "value"
                currentIndex: model.findIndex(entry => entry.value === root.backend.buttons[mapping.index + 1])
                Accessible.name: keyLabel.text
                onActivated: root.backend.assign(mapping.index + 1, currentValue)
            }
        }
    }
}
