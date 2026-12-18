// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

SettingsActionButton {
    id: root
    required property var panel
    required property string plugin
    required property string kind
    required property string selected
    property var voices: panel.backend.voices(plugin, kind)
    readonly property var current: voices.find(voice => voice.file === selected)
    property string armed
    Timer {
        id: disarm
        interval: 3000
        onTriggered: root.armed = ""
    }
    signal choose(string file)
    signal upload()

    objectName: "voicePicker"
    icon.name: current ? "audio-input-microphone" : "list-add"
    text: current ? current.name + (current.duration ? "   " + current.duration : "") : KI18n.i18n("Upload voice")
    alignToStart: true
    onClicked: voices.length ? popup.open() : upload()
    Connections {
        target: root.panel.backend
        function onVoicesChanged() { root.voices = root.panel.backend.voices(root.plugin, root.kind) }
    }
    EditorPopup {
        id: popup
        parent: Overlay.overlay
        background: Rectangle {
            radius: 12
            color: root.panel.popupColor
            border.color: root.panel.divider
        }
        modal: true
        dim: true
        Overlay.modal: Rectangle { color: "#55000000" }
        focus: true
        anchors.centerIn: parent
        width: Math.min(410, root.panel.width - 20)
        height: Math.min(root.panel.height - 20, 106 + 44 * Math.min(7, root.voices.length))
        padding: 10
        onClosed: {
            search.clear()
            root.armed = ""
        }
        contentItem: ColumnLayout {
            SettingsField {
                id: search
                objectName: "voiceSearch"
                placeholderText: KI18n.i18n("Find a voice")
                onTextChanged: root.armed = ""
            }
            ListView {
                id: list
                Layout.fillHeight: true
                Layout.fillWidth: true
                clip: true
                model: root.voices.filter(voice => voice.name.toLowerCase().includes(search.text.trim().toLowerCase()))
                ScrollBar.vertical: ScrollBar { id: bar }
                delegate: RowLayout {
                    id: row
                    required property var modelData
                    height: 44
                    width: list.width - (bar.visible ? 14 : 0)
                    spacing: 6
                    Rectangle {
                        radius: 13
                        color: Qt.alpha(root.panel.palette.link, 0.16)
                        Layout.preferredWidth: 26
                        Layout.preferredHeight: 26
                        Image {
                            id: portrait
                            anchors.fill: parent
                            source: row.modelData.thumb
                            fillMode: Image.PreserveAspectCrop
                        }
                        Label {
                            anchors.centerIn: parent
                            visible: portrait.status !== Image.Ready
                            text: row.modelData.name.trim().split(/\s+/).slice(0, 2).map(word => word.charAt(0)).join("").toUpperCase()
                            font.weight: Font.DemiBold
                        }
                    }
                    SettingsActionButton {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        flat: true
                        alignToStart: true
                        text: row.modelData.name
                        checked: root.selected === row.modelData.file
                        ToolTip.visible: hovered
                        ToolTip.text: text
                        onClicked: {
                            popup.close()
                            root.choose(row.modelData.file)
                        }
                    }
                    Label { text: row.modelData.duration }
                    SettingsIconButton {
                        symbol: root.panel.playing === row.modelData.sound ? "media-playback-stop" : "media-playback-start"
                        label: KI18n.i18n("Listen")
                        onClicked: root.panel.controller.playVoice(row.modelData.sound)
                    }
                    SettingsIconButton {
                        objectName: "removeVoice-" + row.modelData.name
                        checked: root.armed === row.modelData.file
                        symbol: checked ? "dialog-ok-apply" : "edit-delete"
                        label: checked ? KI18n.i18n("Click again to delete") : KI18n.i18n("Delete")
                        onClicked: {
                            if (!checked) {
                                root.armed = row.modelData.file
                                disarm.restart()
                                return
                            }
                            root.armed = ""
                            root.panel.controller.deleteVoice(root.plugin, row.modelData.file)
                        }
                    }
                }
            }
            SettingsActionButton {
                text: KI18n.i18n("Upload voice")
                icon.name: "list-add"
                onClicked: {
                    popup.close()
                    root.upload()
                }
            }
        }
    }
}
