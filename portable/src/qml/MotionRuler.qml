// SPDX-License-Identifier: GPL-3.0-only
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import org.kde.ki18n
import online.wunjo.make as Wunjo

Slider {
    id: ruler
    required property real fps
    required property real seconds
    property bool showProgress: false
    padding: 0
    from: 0
    stepSize: 1
    Accessible.name: KI18n.i18n("Frame")
    // Use the monitor's full clip zone and playhead without binding to the project transport.
    handle: null
    background: Rectangle {
        id: track
        color: ruler.palette.base
        clip: true
        readonly property real interval: ruler.seconds < 3 ? 1/ruler.fps
            : ruler.seconds < 30 ? 1 : ruler.seconds < 150 ? 5
            : ruler.seconds < 300 ? 10 : ruler.seconds < 900 ? 30
            : ruler.seconds < 1800 ? 60 : 300
        readonly property real tick: width * interval / ruler.seconds
        Rectangle {
            anchors.bottom: parent.bottom
            width: parent.width
            height: parent.height / 2
            color: ruler.palette.highlight
            opacity: ruler.showProgress ? .22 : .8
        }
        Rectangle {
            visible: ruler.showProgress
            anchors.bottom: parent.bottom
            width: parent.width * ruler.position
            height: parent.height / 2
            color: ruler.palette.highlight
            opacity: .8
        }
        Repeater {
            model: Math.ceil(ruler.seconds / track.interval)
            Rectangle {
                required property int index
                x: Math.round(index * track.tick)
                anchors.bottom: parent.bottom
                width: 1
                height: parent.height / (index % 5 ? 4 : 2)
                color: ruler.palette.windowText
                opacity: .5
            }
        }
        Wunjo.TimelinePlayhead {
            width: track.height
            height: track.height / 2
            x: ruler.position * track.width - width / 2
            color: ruler.palette.windowText
        }
    }
}
