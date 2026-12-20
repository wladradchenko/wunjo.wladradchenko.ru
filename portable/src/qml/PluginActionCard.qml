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
    readonly property bool expanded: featured && !!sample.image && width >= 175 && !hero.failed
    readonly property bool compact: plugin && !expanded && width >= 171
    readonly property int tileWidth: width >= 365 ? 78 : width >= 300 ? 62 : width >= 245 ? 48 : 36
    readonly property bool inlineStatus: width >= 325
    text: entry.external ? KI18n.i18n("Learn more about %1", entry.label) : entry.label
    Accessible.description: plugin ? [entry.provider, execution].join(", ") : ""
    icon.name: entry.symbol
    enabled: !!entry.command?.enabled && !!entry.command?.visible
    hoverEnabled: true
    padding: 0
    implicitHeight: body.implicitHeight
    background: Rectangle {
        radius: 8
        color: card.down ? Qt.alpha(card.palette.link, 0.13)
              : card.hovered ? Qt.alpha(card.palette.windowText, 0.075)
              : card.plugin ? Qt.alpha(card.palette.windowText, 0.045) : card.palette.window
        border.color: card.visualFocus || card.hovered ? card.palette.link : card.divider
    }

    component Badge: Label {
        padding: 3
        leftPadding: 5
        rightPadding: 5
        font.pixelSize: 11
        color: "white"
        background: Rectangle { color: "#990b1017"; radius: 4 }
    }

    component Picture: Item {
        id: picture
        property bool large: false
        property real split: 0.49
        readonly property bool hasBefore: !!card.sample.before && originalImage.status === Image.Ready
        readonly property bool failed: resultImage.status === Image.Error
        clip: true
        Image {
            id: resultImage
            anchors.fill: parent
            source: card.sample.image || ""
            sourceSize.width: 720
            fillMode: Image.PreserveAspectCrop
            asynchronous: true
        }
        Item {
            height: parent.height
            width: Math.round(parent.width * picture.split)
            visible: picture.hasBefore
            clip: true
            Image {
                id: originalImage
                width: picture.width
                height: picture.height
                source: card.sample.before || ""
                sourceSize.width: 720
                fillMode: Image.PreserveAspectCrop
                asynchronous: true
            }
        }
        Rectangle {
            visible: picture.hasBefore
            width: 2
            color: "white"
            height: parent.height
            x: Math.round(parent.width * picture.split) - 1
            Rectangle {
                anchors.centerIn: parent
                visible: picture.large
                width: 24
                height: width
                radius: 12
                color: "white"
                Row {
                    anchors.centerIn: parent
                    spacing: 2
                    Repeater {
                        model: 3
                        delegate: Rectangle { width: 2; height: 9; radius: 1; color: "#333841" }
                    }
                }
            }
        }
        Badge {
            visible: picture.large
            x: 7
            y: 7
            text: KI18n.i18n("Example")
        }
        Badge {
            visible: picture.large && picture.hasBefore
            x: 7
            y: parent.height - height - 7
            text: KI18n.i18nc("Plugin example", "Before")
        }
        Badge {
            visible: picture.large && picture.hasBefore
            x: parent.width - width - 7
            y: parent.height - height - 7
            text: KI18n.i18nc("Plugin example", "After")
        }
        HoverHandler {
            enabled: slider.enabled
            cursorShape: Qt.SplitHCursor
        }
        DragHandler {
            id: slider
            enabled: picture.large && picture.hasBefore
            target: null
            yAxis.enabled: false
            cursorShape: Qt.SplitHCursor
            onActiveTranslationChanged: {
                if (active) picture.split = Math.min(0.94, Math.max(0.06, centroid.position.x / picture.width))
            }
        }
    }

    contentItem: Column {
        id: body
        Picture {
            id: hero
            large: true
            visible: card.expanded
            width: Math.max(0, parent.width - 2)
            x: 1
            height: visible ? Math.round(width * 0.45) : 0
        }
        RowLayout {
            width: parent.width
            height: Math.max(40, implicitHeight + (card.plugin ? 20 : 16))
            spacing: card.width < 245 ? 6 : 9
            Item { Layout.preferredWidth: 2 }
            Rectangle {
                visible: card.compact && !card.sample.audio
                Layout.preferredWidth: card.tileWidth
                Layout.preferredHeight: card.width < 245 ? 40 : 48
                color: Qt.alpha(card.palette.windowText, 0.055)
                radius: 5
                Picture {
                    id: thumbnail
                    anchors.fill: parent
                    visible: !!card.sample.image && !failed
                }
                Kirigami.Icon {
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
                Layout.preferredWidth: card.tileWidth
                Layout.preferredHeight: 48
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
                        anchors.centerIn: parent
                        visible: parent.width >= 60
                        spacing: 1
                        Repeater {
                            model: 28
                            delegate: Rectangle {
                                required property int index
                                width: 1
                                height: 4 + 26 * Math.abs(Math.sin(index * 7.4) * Math.cos(index * 0.42))
                                anchors.verticalCenter: parent.verticalCenter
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
            Kirigami.Icon {
                visible: !card.plugin && card.width >= 171
                Layout.preferredWidth: 16
                Layout.preferredHeight: 16
                source: card.icon.name
                isMask: true
                color: card.palette.windowText
            }
            ColumnLayout {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                spacing: 3
                Label {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    text: card.text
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
            Item { Layout.preferredWidth: 1 }
        }
    }
}
