// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtMultimedia
import org.kde.ki18n

ApplicationWindow {
    id: window
    palette: EditorPalette {}
    required property var backend
    objectName: "notificationSettings"
    title: KI18n.i18n("Configure Notifications")
    minimumWidth: 440
    minimumHeight: 378
    width: 680
    height: 394
    color: palette.window
    property bool dirty: false
    property string error: ""
    readonly property var selected: list.currentIndex >= 0 ? events.get(list.currentIndex) : null
    ListModel { id: events }
    Component.onCompleted: {
        for (const row of backend.events) events.append(row)
        if (!events.count) error = KI18n.i18n("The notification configuration could not be loaded.")
    }
    function change(name, value) {
        player.stop()
        events.setProperty(list.currentIndex, name, value)
        dirty = true
        error = ""
    }
    function apply() {
        if (!dirty) return true
        const rows = []
        for (let i = 0; i < events.count; ++i) {
            const row = events.get(i)
            rows.push({id: row.id, play: row.play, sound: row.sound, popup: row.popup})
        }
        if (!backend.apply(rows)) {
            error = KI18n.i18n("Could not save notification settings.")
            return false
        }
        dirty = false
        return true
    }
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: window.close() }
    MediaPlayer {
        id: player
        audioOutput: AudioOutput {}
        onErrorOccurred: (code, message) => window.error = message
    }
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 8
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            color: palette.base
            border.color: palette.mid
            radius: 4
            ListView {
                id: list
                anchors.fill: parent
                anchors.margins: 4
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                model: events
                ScrollBar.vertical: ScrollBar { width: 10 }
                onCurrentIndexChanged: {
                    player.stop()
                    window.error = ""
                }
                delegate: ItemDelegate {
                    id: entry
                    required property int index
                    required property string name
                    required property string description
                    required property bool play
                    required property bool popup
                    width: list.width - 12
                    leftPadding: 10
                    rightPadding: 8
                    implicitHeight: Math.max(36, implicitContentHeight + 10)
                    verticalPadding: 5
                    onClicked: list.currentIndex = index
                    background: Rectangle {
                        radius: 4
                        color: entry.ListView.isCurrentItem ? Qt.alpha(palette.highlight, 0.24)
                            : entry.hovered ? Qt.alpha(palette.text, 0.06) : "transparent"
                    }
                    contentItem: RowLayout {
                        Label { Layout.fillWidth: true; Layout.preferredWidth: 185; text: entry.name; wrapMode: Text.Wrap }
                        Label {
                            Layout.fillWidth: true
                            Layout.preferredWidth: 280
                            visible: list.width > 510
                            text: entry.description
                            wrapMode: Text.Wrap
                            opacity: 0.75
                        }
                        SettingsIconButton {
                            symbol: "media-playback-start"
                            label: KI18n.i18n("Play a sound")
                            opacity: entry.play ? 1 : 0.22
                            implicitHeight: 22
                            onClicked: list.currentIndex = entry.index
                        }
                        SettingsIconButton {
                            symbol: "dialog-information"
                            label: KI18n.i18n("Show a message in a popup")
                            opacity: entry.popup ? 1 : 0.22
                            implicitHeight: 22
                            onClicked: list.currentIndex = entry.index
                        }
                    }
                }
            }
        }
        Label {
            visible: list.width <= 510 && !!text
            Layout.fillWidth: true
            wrapMode: Text.Wrap
            text: window.selected?.description ?? ""
        }
        RowLayout {
            Layout.fillWidth: true
            enabled: !!window.selected
            CheckBox {
                id: play
                objectName: "playSound"
                text: KI18n.i18n("Play a sound")
                checked: window.selected?.play ?? false
                onToggled: window.change("play", checked)
            }
            SettingsIconButton {
                enabled: play.checked && !!sound.text
                symbol: player.playing ? "media-playback-stop" : "media-playback-start"
                label: KI18n.i18n("Preview sound")
                onClicked: {
                    if (player.playing) return player.stop()
                    player.source = window.backend.preview(sound.text)
                    if (!player.source.toString()) window.error = KI18n.i18n("Sound file not found.")
                    else player.play()
                }
            }
            SettingsField {
                id: sound
                enabled: play.checked
                text: window.selected?.sound ?? ""
                placeholderText: KI18n.i18n("Choose a sound")
                onTextEdited: window.change("sound", text)
            }
            SettingsIconButton {
                symbol: "folder-open"
                enabled: play.checked
                label: KI18n.i18n("Choose a sound")
                onClicked: {
                    const path = window.backend.browse(sound.text)
                    if (path) window.change("sound", path)
                }
            }
        }
        CheckBox {
            objectName: "popupEnabled"
            enabled: !!window.selected
            text: KI18n.i18n("Show a message in a popup")
            checked: window.selected?.popup ?? false
            onToggled: window.change("popup", checked)
        }
        Label { visible: !!text; text: window.error; Layout.fillWidth: true; wrapMode: Text.Wrap }
        RowLayout {
            Item { Layout.fillWidth: true }
            SettingsActionButton { text: KI18n.i18n("OK"); onClicked: if (window.apply()) window.close() }
            SettingsActionButton { text: KI18n.i18n("Cancel"); onClicked: window.close() }
            SettingsActionButton { objectName: "applyNotifications"; text: KI18n.i18n("Apply"); enabled: window.dirty; onClicked: window.apply() }
        }
    }
}
