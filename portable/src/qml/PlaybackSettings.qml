// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
SettingsScrollView {
    id: root
    required property var backend
    readonly property var values: backend.values
    readonly property bool sdl: (audio.currentValue ?? "").startsWith("sdl")
    readonly property string searchText: [clickLabel.text, display.text, mirror.text, gpu.text, gpuToggle.text, audioLabel.text, driver.text,
                                          device.text, external.text, output.text, ...backend.drivers.map(d => d.name)].join("\n")
    leftPadding: 16
    component Caption: Label {
        Layout.preferredWidth: root.width < 640 ? 185 : 268
        wrapMode: Text.WordWrap
    }
    component Toggle: SettingsOption {
        backend: root.backend
        text: KI18n.i18n("Enable")
    }
    GridLayout {
        Layout.fillWidth: true
        columns: 2
        columnSpacing: 12
        rowSpacing: 8
        Caption { id: clickLabel; text: KI18n.i18n("Play/pause monitor on mouse click") }
        Toggle { setting: "play_monitor_on_click"; Accessible.name: clickLabel.text }
        Caption { id: display; text: KI18n.i18n("Monitor for fullscreen output:") }
        SettingsChoice { backend: root.backend; setting: "fullscreen_monitor"; named: true; model: root.backend.screens; Accessible.name: display.text }
        Caption { id: mirror; text: KI18n.i18n("Mirror monitor on fullscreen:") }
        Toggle { setting: "mirrorMonitorOnFullscreen"; Accessible.name: mirror.text }
    }
    SettingsNotice {
        showIcon: false
        accent: "#3daee9"
        Layout.topMargin: 8
        text: KI18n.i18n("Warning: changes to the drivers and devices can make Wunjo unstable. Change only if you know what you do.")
    }
    GridLayout {
        Layout.fillWidth: true
        columns: 2
        columnSpacing: 12
        rowSpacing: 8
        Caption { id: gpu; text: KI18n.i18n("GPU processing (Movit library):") }
        SettingsOption {
            id: gpuToggle
            backend: root.backend
            setting: "gpu_accel"
            available: root.backend.gpuAllowed
            text: KI18n.i18n("Enable - restart Wunjo to apply")
            Accessible.name: gpu.text
        }
        Label {
            Layout.columnSpan: 2
            Layout.fillWidth: true
            visible: !root.backend.gpuAllowed
            wrapMode: Text.WordWrap
            text: KI18n.i18n("GPU processing needs MLT compiled with Movit and Rtaudio modules")
        }
        Caption { id: audioLabel; Layout.topMargin: 8; text: KI18n.i18n("Audio Backend:") }
        SettingsChoice {
            id: audio
            Layout.topMargin: 8
            backend: root.backend
            setting: "audiobackend"
            named: true
            model: root.backend.backends
            Accessible.name: audioLabel.text
        }
        Caption { id: driver; text: KI18n.i18n("Audio driver:") }
        SettingsChoice {
            backend: root.backend
            setting: "audiodrivername"
            model: root.backend.drivers
            named: true
            available: root.sdl
            Accessible.name: driver.text
        }
        Caption { id: device; text: KI18n.i18n("Audio device:") }
        SettingsChoice {
            backend: root.backend
            setting: "audiodevicename"
            model: root.backend.devices
            named: true
            available: root.sdl && root.values.audiodrivername === "alsa"
            Accessible.name: device.text
        }
        Caption { id: external; Layout.topMargin: 12; text: KI18n.i18n("External display (Blackmagic card):") }
        Toggle {
            Layout.topMargin: 12
            setting: "external_display"
            available: root.backend.decklinkOutputs.length > 0 || checked
            Accessible.name: external.text
        }
        Caption { id: output; text: KI18n.i18n("Output device:") }
        RowLayout {
            Layout.fillWidth: true
            SettingsChoice {
                backend: root.backend
                setting: "blackmagic_output_device"
                model: root.backend.decklinkOutputs
                displayText: count ? currentText : KI18n.i18n("No devices found")
                Accessible.name: output.text
            }
            SettingsIconButton { symbol: "view-refresh"; label: KI18n.i18n("Refresh devices"); onClicked: root.backend.refreshDecklink() }
        }
    }
}
