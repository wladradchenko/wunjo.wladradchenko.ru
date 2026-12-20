// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtMultimedia
import org.kde.ki18n
import online.wunjo.make as Wunjo

Item {
    id: root
    required property var example
    property bool compact: false
    property bool playing: false
    property bool collapsible: false
    signal collapse()
    property int page: 0
    readonly property int pages: 1 + (example.more?.length ?? 0)
    readonly property var sample: example.more?.[page - 1] ?? example
    readonly property bool failed: poster.status === Image.Error
    readonly property bool compare: !!sample.before && original.status === Image.Ready
    readonly property bool movie: !!sample.video || (!!sample.comparison && compare)
    readonly property real split: divider.fraction
    implicitHeight: frame.height + (sources.visible ? sources.implicitHeight + 6 : 0)
    onExampleChanged: page = 0
    onPageChanged: divider.fraction = 0.5

    component Badge: Label {
        padding: 4
        leftPadding: 6
        rightPadding: 6
        font.pixelSize: 11
        color: "white"
        background: Rectangle { color: "#b30b1017"; radius: 5 }
    }

    Item {
        id: frame
        width: root.width
        height: root.compact ? root.height : Math.round(width * 9 / 16)
        clip: true
        Image {
            id: poster
            anchors.fill: parent
            source: root.sample.image || ""
            sourceSize.width: 720
            fillMode: Image.PreserveAspectFit
            asynchronous: true
        }
        Item {
            width: Math.round(frame.width * root.split)
            height: frame.height
            clip: true
            Image {
                id: original
                width: frame.width
                height: frame.height
                source: root.sample.before || ""
                sourceSize.width: 720
                fillMode: Image.PreserveAspectFit
                asynchronous: true
            }
        }
        // Each half of a comparison must fit the same bounds as its poster.
        Loader {
            id: player
            anchors.fill: parent
            active: root.visible && root.movie && (root.playing || hover.hovered || divider.pressed)
            sourceComponent: Item {
                id: playback
                readonly property bool paired: !!root.sample.comparison
                Wunjo.PreviewFrameRelay { id: relay }
                MediaPlayer {
                    id: film
                    videoOutput: output
                    loops: MediaPlayer.Infinite
                    source: root.sample.comparison || root.sample.video || ""
                    autoPlay: true
                }
                Item {
                    anchors.fill: parent
                    anchors.leftMargin: playback.paired ? Math.round(root.split * playback.width) : 0
                    clip: true
                    VideoOutput {
                        id: output
                        x: playback.paired ? -playback.width - parent.x : 0
                        width: playback.paired ? 2 * playback.width : playback.width
                        height: playback.height
                        fillMode: VideoOutput.PreserveAspectFit
                    }
                }
                Item {
                    visible: playback.paired
                    width: Math.round(root.split * playback.width)
                    height: playback.height
                    clip: true
                    VideoOutput {
                        id: input
                        width: 2 * playback.width
                        height: playback.height
                        fillMode: VideoOutput.PreserveAspectFit
                    }
                }
                Component.onCompleted: if (paired) relay.mirror(output.videoSink, input.videoSink)
                onPairedChanged: if (paired && input && output) relay.mirror(output.videoSink, input.videoSink)
            }
        }
        HoverHandler { id: hover }
        Rectangle {
            visible: root.movie && !root.compare && !player.active
            anchors.centerIn: parent
            width: root.compact ? 22 : 34
            height: width
            radius: width / 2
            color: "#ac000000"
            ToolButton {
                anchors.centerIn: parent
                enabled: false
                Accessible.ignored: true
                background: null
                padding: 0
                icon.name: "media-playback-start"
                icon.width: root.compact ? 12 : 18
                icon.height: root.compact ? 12 : 18
                icon.color: "white"
            }
        }
        Rectangle {
            visible: root.compare
            width: 2
            color: "white"
            height: parent.height
            x: Math.round(parent.width * root.split) - 1
            Rectangle {
                anchors.centerIn: parent
                visible: !root.compact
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
            visible: !root.compact && root.compare
            x: 7
            y: parent.height - height - 7
            text: KI18n.i18nc("Plugin example", "Before")
        }
        Badge {
            visible: !root.compact && root.compare
            x: parent.width - width - 7
            y: parent.height - height - 7
            text: KI18n.i18nc("Plugin example", "After")
        }
        MouseArea {
            id: divider
            objectName: "previewDivider"
            property real fraction: 0.5
            anchors.fill: parent
            enabled: root.compare && !root.compact
            preventStealing: true
            cursorShape: Qt.SplitHCursor
            function move(point: real) { fraction = Math.min(0.98, Math.max(0.02, point / width)) }
            onPressed: mouse => move(mouse.x)
            onPositionChanged: mouse => { if (pressed) move(mouse.x) }
            onDoubleClicked: fraction = 0.5
        }
        Badge {
            visible: !root.compact
            x: 7
            y: 7
            text: root.pages > 1 ? (root.page + 1) + " / " + root.pages : KI18n.i18n("Example")
        }
        component ControlButton: ToolButton {
            id: control
            implicitWidth: 28
            implicitHeight: 28
            background: Rectangle {
                color: control.hovered ? "#e8000000" : "#99000000"
                radius: 6
            }
            icon.width: 16
            icon.height: 16
            icon.color: "white"
        }
        Row {
            visible: !root.compact
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.margins: 6
            spacing: 3
            ControlButton {
                visible: root.pages > 1
                icon.name: "go-previous"
                Accessible.name: KI18n.i18n("Previous example")
                onClicked: root.page = (root.page + root.pages - 1) % root.pages
            }
            ControlButton {
                visible: root.pages > 1
                icon.name: "go-next"
                Accessible.name: KI18n.i18n("Next example")
                onClicked: root.page = (root.page + 1) % root.pages
            }
            ControlButton {
                visible: root.collapsible
                icon.name: "go-up"
                Accessible.name: KI18n.i18n("Collapse")
                onClicked: root.collapse()
            }
        }
    }
    RowLayout {
        id: sources
        y: frame.height + 6
        width: parent.width
        spacing: 4
        visible: !root.compact && !!root.sample.inputs?.length
        Label {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            text: KI18n.i18n("Source images")
            wrapMode: Text.Wrap
            font.pixelSize: 12
        }
        Repeater {
            model: sources.visible ? root.sample.inputs : []
            delegate: Image {
                required property url modelData
                objectName: "previewSource"
                source: modelData
                sourceSize.height: 144
                fillMode: Image.PreserveAspectFit
                readonly property real aspect: implicitHeight > 0 ? implicitWidth / implicitHeight : 1
                Layout.preferredHeight: 46
                Layout.preferredWidth: Math.min(46 * aspect, root.width * 0.68 / root.sample.inputs.length)
                Layout.minimumWidth: 0
                Accessible.role: Accessible.Graphic
                Accessible.name: KI18n.i18n("Source images")
            }
        }
    }
}
