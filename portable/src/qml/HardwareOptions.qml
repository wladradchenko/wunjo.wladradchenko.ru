// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ColumnLayout {
    id: root
    required property var backend
    required property var hardware
    property string decoder: hardware.decoder
    property bool testing: false
    property string status: ""
    enabled: !testing
    spacing: 5
    component DecoderOption: CheckBox {
        required property var modelData
        text: modelData.title
        checked: modelData.detected
    }

    function selectDecoder(enabled: bool) {
        const selected = []
        for (let i = 0; i < devices.count; ++i) {
            const item = devices.itemAt(i) as DecoderOption
            if (item && item.checked) selected.push(item.modelData.decoder)
        }
        decoder = backend.setDecoding(enabled, selected)
        decode.checked = !!decoder
        status = enabled && !decoder ? KI18n.i18n("No hardware encoders found.") : ""
    }

    function checkCodecs() {
        testing = true
        Qt.callLater(function() {
            hardware = backend.checkHardware(!!decoder)
            decoder = hardware.decoder
            decode.checked = !!decoder
            status = hardware.codec ? KI18n.i18n("hardware encoders found and enabled (%1).", hardware.codec)
                                    : KI18n.i18n("No hardware encoders found.")
            testing = false
            clearStatus.restart()
        })
    }

    Timer { id: clearStatus; interval: 3000; onTriggered: root.status = "" }
    Repeater {
        id: devices
        model: root.hardware.options
        delegate: DecoderOption {}
    }
    CheckBox {
        id: decode
        objectName: "decoding"
        text: root.decoder ? KI18n.i18n("Enable hardware decoding: %1", root.decoder) : KI18n.i18n("Enable hardware decoding")
        checked: !!root.decoder
        onToggled: root.selectDecoder(checked)
    }
    SettingsActionButton {
        objectName: "checkHardware"
        text: KI18n.i18n("Check hardware acceleration")
        icon.name: "view-refresh"
        onClicked: root.checkCodecs()
    }
    SettingsNotice { visible: !!root.status; text: root.status; positive: !!root.hardware.codec }
}
