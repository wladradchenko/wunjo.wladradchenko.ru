// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    readonly property var initial: backend.initial
    property var hardware: initial.hardware
    property string decoder: hardware.decoder
    property bool testing: false
    property string status: ""
    title: KI18n.i18nc("@title:window", "Welcome to Wunjo")
    modality: Qt.ApplicationModal
    minimumWidth: 380
    minimumHeight: 285
    width: 550
    height: Math.min(Screen.desktopAvailableHeight - 50, Math.max(340, body.implicitHeight + 100))
    color: palette.window
    Shortcut { sequences: [StandardKey.Cancel]; enabled: !root.testing; onActivated: root.close() }
    onClosing: event => event.accepted = !root.testing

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
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 12
        ScrollView {
            id: scroll
            Layout.fillHeight: true
            Layout.fillWidth: true
            contentWidth: availableWidth
            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
            clip: true
            ColumnLayout {
                id: body
                width: scroll.availableWidth - 14
                spacing: 8
                Label { text: root.initial.title; font.bold: true; font.pixelSize: 18 }
                Label { text: root.initial.version; opacity: 0.8 }
                Repeater {
                    model: [root.initial.converted ?? [], root.initial.failed ?? []]
                    delegate: SettingsNotice {
                        required property int index
                        required property var modelData
                        visible: modelData.length > 0
                        warning: index === 1
                        positive: index === 0
                        text: (index === 0 ? KI18n.i18n("Converting old custom effects successful:") : KI18n.i18n("Converting old custom effects failed:"))
                              + "\n" + modelData.join("\n")
                    }
                }
                Label {
                    visible: !!(root.initial.errors || root.initial.info || root.initial.warnings)
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    text: KI18n.i18n("Startup error or warning, check our <a href='#'>online manual</a>.")
                    onLinkActivated: root.backend.openManual()
                }
                Repeater {
                    model: [root.initial.info, root.initial.errors, root.initial.warnings]
                    delegate: Frame {
                        id: notice
                        required property int index
                        required property string modelData
                        visible: !!modelData
                        Layout.fillWidth: true
                        padding: 9
                        background: Rectangle {
                            radius: 5
                            color: Qt.alpha(notice.index === 1 ? "#e54747" : notice.index === 2 ? "#dd9a36" : root.palette.highlight, 0.18)
                        }
                        contentItem: Label {
                            textFormat: Text.RichText
                            text: notice.modelData.replace(/<li>/g, "").replace(/<\/li>\s*(?=.)/g, "<br>").replace(/<\/li>$/, "")
                            wrapMode: Text.Wrap
                        }
                    }
                }
                ColumnLayout {
                    visible: !root.initial.errors
                    enabled: !root.testing
                    Layout.fillWidth: true
                    spacing: 5
                    SettingsNotice {
                        positive: true
                        text: KI18n.i18n("Codecs have been updated, everything seems fine.") + (root.initial.gpu ? "\n" + root.initial.gpu : "")
                    }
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
            }
        }
        SettingsActionButton {
            Layout.alignment: Qt.AlignRight
            objectName: "finish"
            text: root.initial.errors ? (root.initial.firstRun ? KI18n.i18n("Abort") : KI18n.i18n("Close")) : KI18n.i18n("OK")
            enabled: !root.testing
            onClicked: {
                if (!root.initial.errors) root.backend.accept({})
                root.close()
            }
        }
    }
}
