// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtMultimedia
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Button {
    id: card
    required property var entry
    required property bool featured
    required property color divider
    readonly property var sample: entry.example || ({})
    readonly property bool plugin: !!entry.provider
    readonly property bool local: entry.kind === "local"
    readonly property string execution: local ? KI18n.i18nc("Plugin execution", "Local")
                                              : entry.kind === "api" ? KI18n.i18nc("Plugin execution", "Online") : ""
    property bool enlarged: false
    readonly property bool expanded: (featured || enlarged) && !!sample.image && width >= 175 && !hero.failed
    readonly property bool compact: !expanded && (width >= 150 || !!sample.audio)
    readonly property int tileWidth: width >= 300 ? 80 : width >= 245 ? 64 : 48
    readonly property int tileHeight: tileWidth * 9 / 16
    readonly property bool inlineStatus: width >= 325
    text: entry.label
    Accessible.description: plugin ? [entry.provider, execution].join(", ") : ""
    icon.name: entry.symbol
    enabled: !!entry.command?.enabled && !!entry.command?.visible
    hoverEnabled: true
    padding: 0
    horizontalPadding: width < 245 ? 8 : 10
    topPadding: expanded ? horizontalPadding : 0
    implicitHeight: body.implicitHeight + topPadding
    background: Rectangle {
        radius: 8
        color: card.down ? Qt.alpha(card.palette.link, 0.13)
              : card.hovered ? Qt.alpha(card.palette.windowText, 0.075)
              : card.plugin ? Qt.alpha(card.palette.windowText, 0.045) : card.palette.window
        border.color: card.visualFocus || card.hovered ? card.palette.link : card.divider
    }

    contentItem: Column {
        id: body
        PluginPreview {
            id: hero
            example: card.sample
            playing: card.hovered || card.visualFocus
            collapsible: !card.featured
            onCollapse: card.enlarged = false
            visible: card.expanded
            width: parent.width
            height: visible ? implicitHeight : 0
        }
        RowLayout {
            width: parent.width
            height: Math.max(40, implicitHeight + (card.expanded ? 20 : 16))
            spacing: card.width < 245 ? 6 : 9
            Rectangle {
                objectName: "actionTile"
                visible: card.compact && !card.sample.audio
                Layout.minimumWidth: card.tileWidth
                Layout.preferredWidth: card.tileWidth
                Layout.preferredHeight: card.tileHeight
                color: Qt.alpha(card.palette.windowText, 0.055)
                radius: 5
                PluginPreview {
                    id: thumbnail
                    objectName: "actionPreview"
                    example: card.sample
                    compact: true
                    // Built-in prompts use the entire card as one click target.
                    enabled: card.plugin
                    playing: card.hovered || card.visualFocus
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: card.enlarged = true
                    }
                    anchors.fill: parent
                    visible: !!card.sample.image && !failed
                }
                Kirigami.Icon {
                    objectName: "actionPlaceholder"
                    anchors.centerIn: parent
                    visible: !thumbnail.visible
                    width: 18
                    height: 18
                    source: card.entry.pluginIcon || card.icon.name
                    isMask: true
                    color: card.palette.windowText
                    opacity: 0.7
                }
            }
            Button {
                id: listen
                objectName: "audioTile"
                Layout.minimumWidth: card.tileWidth
                Layout.preferredWidth: card.tileWidth
                Layout.preferredHeight: card.tileHeight
                visible: !!card.sample.audio
                Accessible.name: playing ? KI18n.i18n("Stop") : KI18n.i18n("Play example")
                readonly property bool playing: !!(player.item as MediaPlayer)?.playing
                onClicked: {
                    if (playing) player.active = false
                    else if (player.active) (player.item as MediaPlayer).play()
                    else player.active = true
                }
                onVisibleChanged: if (!visible) player.active = false
                Loader {
                    id: player
                    active: false
                    sourceComponent: MediaPlayer {
                        source: card.sample.audio || ""
                        audioOutput: AudioOutput {}
                        autoPlay: true
                    }
                }
                background: Rectangle {
                    radius: 5
                    color: Qt.alpha(card.palette.link, listen.hovered ? 0.23 : 0.13)
                    Row {
                        id: waveform
                        anchors.centerIn: parent
                        visible: parent.width >= 60
                        spacing: 1
                        Repeater {
                            model: 28
                            delegate: Rectangle {
                                required property int index
                                width: 1
                                height: 4 + 26 * Math.abs(Math.sin(index * 7.4) * Math.cos(index * 0.42))
                                anchors.verticalCenter: waveform.verticalCenter
                                color: card.palette.link
                            }
                        }
                    }
                }
                contentItem: Item {
                    Rectangle {
                        anchors.centerIn: parent
                        width: 26
                        height: width
                        radius: 13
                        color: Qt.tint(card.palette.window, Qt.alpha(card.palette.link, 0.18))
                        Kirigami.Icon {
                            anchors.centerIn: parent
                            width: 14
                            height: width
                            source: listen.playing ? "media-playback-stop" : "media-playback-start"
                            isMask: true
                            color: card.palette.windowText
                        }
                    }
                }
            }
            ColumnLayout {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                spacing: 3
                Label {
                    objectName: "actionTitle"
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    text: card.text
                    color: card.palette.buttonText
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                    font.pixelSize: card.width < 245 ? 12 : 14
                    font.weight: card.plugin ? Font.DemiBold : Font.Normal
                }
                RowLayout {
                    visible: card.plugin
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    spacing: 5
                    opacity: 0.72
                    Kirigami.Icon {
                        Layout.preferredWidth: 13
                        Layout.preferredHeight: 13
                        source: card.local ? "plugins" : "internet-services"
                        isMask: true
                        color: card.palette.windowText
                    }
                    Label {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        text: card.entry.provider || ""
                        textFormat: Text.PlainText
                        wrapMode: Text.Wrap
                        font.pixelSize: 12
                    }
                }
                Label {
                    visible: card.plugin && !card.inlineStatus && !!text
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    text: card.execution
                    wrapMode: Text.Wrap
                    font.pixelSize: 11
                    opacity: 0.72
                }
            }
            Label {
                visible: card.plugin && card.inlineStatus && !!text
                Layout.maximumWidth: card.width * 0.23
                text: card.execution
                wrapMode: Text.Wrap
                horizontalAlignment: Text.AlignRight
                font.pixelSize: 12
                opacity: 0.72
            }
            Kirigami.Icon {
                visible: card.plugin && card.width >= 245
                Layout.preferredWidth: 14
                Layout.preferredHeight: 14
                source: "go-next"
                isMask: true
                color: card.palette.windowText
                opacity: 0.65
            }
        }
    }
}
