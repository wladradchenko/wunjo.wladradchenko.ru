// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick

// The project monitor attaches its toolbar from C++. Motion and 3D supply it in QML.
Item {
    id: player
    readonly property var bar: children[0] ?? null
    property real rulerHeight: 0
    property bool suppressed: false
    property bool pinned: false
    readonly property bool shown: hideTimer.running || overPlayer.hovered || pinned
    anchors.horizontalCenter: parent.horizontalCenter
    anchors.bottom: parent.bottom
    anchors.bottomMargin: rulerHeight + (parent.height < 270 ? 6 : 14)
    width: Math.max(0, Math.min(parent.width - 12, bar?.implicitWidth ?? 0))
    height: bar?.implicitHeight ?? 0
    visible: !suppressed && opacity > 0
    opacity: shown ? 1 : 0
    Behavior on opacity { NumberAnimation { duration: 160 } }

    function reveal(delay: int) {
        hideTimer.interval = delay
        hideTimer.restart()
    }
    Timer { id: hideTimer }
    HoverHandler { id: overPlayer; blocking: false }
    HoverHandler {
        // Keep receiving motion over the whole preview when the bar is hidden.
        parent: player.parent
        enabled: !player.suppressed
        blocking: false
        property point lastPosition
        onPointChanged: {
            if (hovered && (lastPosition.x !== point.position.x || lastPosition.y !== point.position.y)) {
                lastPosition = point.position
                player.reveal(1800)
            }
        }
        onHoveredChanged: player.reveal(hovered ? 1800 : 300)
    }
}
