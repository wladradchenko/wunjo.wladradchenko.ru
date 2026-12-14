// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
SettingsScrollView {
    id: root
    required property var backend
    required property var encodingProfiles
    property string searchQuery
    property alias tab: tabs.currentIndex
    readonly property var values: backend.values
    readonly property var titles: [KI18n.i18n("Screen Grab"), KI18n.i18n("Blackmagic"), KI18n.i18n("Audio")]
    readonly property var tabTexts: [
        [titles[0], regionLabel.text, follow.text, frame.text, offset.text, sizeLabel.text, cursor.text, fpsLabel.text, profile.text].join(" "),
        [titles[1], devices.text, fileName.text, profile.text].join(" "),
        [titles[2], device.text, volume.text, channels.text, rate.text, format.text, countdown.text, defaults.text].join(" ")
    ]
    readonly property string searchText: tabTexts.join("\n")
    readonly property bool hasAudio: backend.inputs.length > 0
    onSearchQueryChanged: {
        const index = tabTexts.findIndex(text => text.toLowerCase().includes(searchQuery))
        if (searchQuery && index >= 0)
            tab = index
    }
    leftPadding: 16
    component Caption: Label {
        Layout.preferredWidth: root.width < 620 ? 130 : 178
        wrapMode: Text.WordWrap
    }
    component RegionField: SettingsNumber {
        backend: root.backend
        to: 5000
        Layout.preferredWidth: 90
    }
    component AudioChoice: SettingsChoice {
        backend: root.backend
        named: true
        available: root.hasAudio
        model: root.backend.formats[setting] ?? []
    }
    component ProfileChoice: ColumnLayout {
        id: choice
        required property int category
        required property string setting
        property var profiles: root.encodingProfiles.encodingProfiles(category)
        Layout.fillWidth: true
        Connections {
            target: root.encodingProfiles
            function onProfilesChanged(type, previous, replacement) {
                if (type === choice.category)
                    choice.profiles = root.encodingProfiles.encodingProfiles(type)
            }
        }
        RowLayout {
            Layout.fillWidth: true
            ComboBox {
                id: presets
                Layout.fillWidth: true
                Layout.minimumWidth: 72
                Layout.maximumWidth: 365
                implicitHeight: 32
                enabled: count > 0 && root.backend.editable(choice.setting)
                textRole: "name"
                model: choice.profiles
                currentIndex: count ? Math.max(0, Math.min(count - 1, root.values[choice.setting])) : -1
                wheelEnabled: false
                Accessible.name: profile.text
                onActivated: root.backend.selectProfile(choice.category, currentIndex)
            }
            SettingsIconButton { symbol: "configure"; label: KI18n.i18n("Manage Encoding Profiles"); onClicked: manager.openFor(choice.category) }
            SettingsIconButton {
                id: info
                enabled: presets.count > 0
                checkable: true
                symbol: "dialog-information"
                label: KI18n.i18n("Show Profile Parameters")
            }
        }
        TextArea {
            Layout.fillWidth: true
            visible: info.checked
            readOnly: true
            selectByMouse: true
            wrapMode: TextEdit.Wrap
            text: choice.profiles[presets.currentIndex]?.params ?? ""
        }
    }
    TabBar {
        id: tabs
        Layout.fillWidth: true
        implicitHeight: 34
        currentIndex: root.backend.captureTab
        background: Item {}
        Repeater {
            model: root.titles
            delegate: UnderlineTabButton {
                required property string modelData
                text: modelData
            }
        }
    }
    GridLayout {
        visible: root.tab === 0
        columns: 2
        Layout.fillWidth: true
        columnSpacing: 12
        rowSpacing: 8
        Caption { id: regionLabel; text: KI18n.i18n("Region to capture:") }
        SettingsChoice {
            backend: root.backend
            setting: "grab_capture_type"
            model: [KI18n.i18n("Full Screen"), KI18n.i18n("Rectangular Region")]
            Accessible.name: regionLabel.text
        }
        Caption { id: offset; visible: root.values.grab_capture_type === 1; text: KI18n.i18n("Offset") }
        RowLayout {
            visible: offset.visible
            RegionField { setting: "grab_offsetx"; Accessible.name: offset.text + " X" }
            Label { text: "×" }
            RegionField { setting: "grab_offsety"; Accessible.name: offset.text + " Y" }
        }
        Caption { id: sizeLabel; visible: offset.visible; text: KI18n.i18n("Size") }
        RowLayout {
            visible: offset.visible
            RegionField { setting: "grab_width"; from: 1; Accessible.name: KI18n.i18n("Width") }
            Label { text: "×" }
            RegionField { setting: "grab_height"; from: 1; Accessible.name: KI18n.i18n("Height") }
        }
        SettingsOption { id: follow; visible: offset.visible; backend: root.backend; setting: "grab_follow_mouse"; text: KI18n.i18n("Follow mouse") }
        SettingsOption { id: frame; visible: offset.visible; backend: root.backend; setting: "grab_hide_frame"; text: KI18n.i18n("Hide frame") }
        Caption { id: cursor; text: KI18n.i18n("Mouse cursor:") }
        SettingsOption { backend: root.backend; setting: "grab_hide_mouse"; text: KI18n.i18n("Hide") }
        Caption { id: fpsLabel; text: KI18n.i18n("Frame rate:") }
        SettingsSpinBox {
            Layout.preferredWidth: 110
            implicitHeight: 32
            from: 100
            to: 100000
            stepSize: 100
            decimals: 2
            leftPadding: 7
            enabled: root.backend.editable("grab_fps")
            number: Math.round(root.values.grab_fps * 100)
            validator: DoubleValidator { bottom: 1; top: 1000; decimals: 2; notation: DoubleValidator.StandardNotation }
            onNumberEdited: newValue => root.backend.setValue("grab_fps", newValue / 100)
            Accessible.name: fpsLabel.text
        }
        Caption { id: profile; text: KI18n.i18n("Encoding profile:") }
        ProfileChoice { category: 4; setting: "grab_profile" }
    }
    GridLayout {
        visible: root.tab === 1
        Layout.fillWidth: true
        columns: 2
        columnSpacing: 12
        rowSpacing: 8
        Caption { id: devices; text: KI18n.i18n("Detected devices:") }
        RowLayout {
            Layout.fillWidth: true
            SettingsChoice {
                backend: root.backend
                setting: "decklink_capturedevice"
                model: root.backend.decklinkInputs
                displayText: count ? currentText : KI18n.i18n("No devices found")
                Accessible.name: devices.text
            }
            SettingsIconButton { symbol: "view-refresh"; label: KI18n.i18n("Refresh devices"); onClicked: root.backend.refreshDecklink() }
        }
        Caption { text: profile.text }
        ProfileChoice { category: 5; setting: "decklink_profile" }
        Caption { id: fileName; text: KI18n.i18n("Capture file name:") }
        SettingsField {
            Layout.maximumWidth: 410
            text: root.values.decklink_filename
            enabled: root.backend.editable("decklink_filename")
            onTextEdited: root.backend.setValue("decklink_filename", text)
            Accessible.name: fileName.text
        }
    }
    GridLayout {
        visible: root.tab === 2
        Layout.fillWidth: true
        columns: 2
        columnSpacing: 12
        rowSpacing: 8
        Caption { id: device; text: KI18n.i18n("Device:") }
        ComboBox {
            Layout.fillWidth: true
            Layout.maximumWidth: 410
            implicitHeight: 32
            enabled: root.hasAudio && root.backend.editable("defaultaudiocapture")
            model: root.backend.inputs
            currentIndex: count ? Math.max(0, model.indexOf(root.values.defaultaudiocapture)) : -1
            displayText: count ? currentText : KI18n.i18n("No devices found")
            onActivated: root.backend.selectInput(currentText)
            Accessible.name: device.text
        }
        Label {
            Layout.columnSpan: 2
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            visible: !root.hasAudio
            text: KI18n.i18n("Make sure you have audio plugins installed on your system")
        }
        Caption { id: volume; text: KI18n.i18n("Capture volume:") }
        RowLayout {
            Layout.fillWidth: true
            Layout.maximumWidth: 410
            Slider {
                Layout.fillWidth: true
                to: 100
                stepSize: 1
                enabled: root.backend.editable("audiocapturevolume")
                value: root.values.audiocapturevolume
                onMoved: root.backend.setValue("audiocapturevolume", Math.round(value))
                Accessible.name: volume.text
            }
            Label { text: root.values.audiocapturevolume + "%"; Layout.preferredWidth: 45 }
        }
        Caption { id: channels; text: KI18n.i18n("Channels:") }
        AudioChoice { setting: "audiocapturechannels"; Accessible.name: channels.text }
        Caption { id: rate; text: KI18n.i18n("Sample rate:") }
        AudioChoice { setting: "audiocapturesamplerate"; Accessible.name: rate.text }
        Caption { id: format; text: KI18n.i18n("Sample format:") }
        AudioChoice { setting: "audiocapturesampleformat"; Accessible.name: format.text }
        SettingsActionButton {
            id: defaults
            Layout.columnSpan: 2
            enabled: root.hasAudio
            text: KI18n.i18n("Use Device Default Settings")
            onClicked: root.backend.useDeviceDefaults()
        }
        SettingsOption {
            id: countdown
            Layout.columnSpan: 2
            backend: root.backend
            setting: "disablereccountdown"
            text: KI18n.i18n("Disable countdown before recording")
        }
    }
    EncodingProfileManager { id: manager; parent: Overlay.overlay; backend: root.encodingProfiles }
}
