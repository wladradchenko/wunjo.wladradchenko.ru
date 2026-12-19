// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import org.kde.kirigami as Kirigami

Column {
    id: hint
    required property string symbol
    required property string message
    readonly property int lineCount: caption.lineCount
    width: Math.max(0, Math.min(246, parent.width - 24))
    anchors.horizontalCenter: parent.horizontalCenter
    readonly property var frame: Window.window
    // Use the bin's first text line as the guide. Its available space starts
    // below the toolbar and any folders, unlike the inspector's empty area.
    readonly property real captionOffset: icon.visible ? icon.height + spacing : 0
    y: {
        const room = Math.max(0, parent.height - height)
        const guide = frame?.binImportHint
        const left = frame?.topLeftGroup
        const right = frame?.topRightGroup
        if (!guide || guide === hint || !left || !right || left !== frame.binGroup
                || right !== frame.inspectorGroup || left.height !== right.height)
            return room * 0.35
        const line = parent.mapFromItem(guide.parent, 0, guide.y + guide.captionOffset).y
        return Math.max(0, Math.min(room, line - captionOffset))
    }
    spacing: 10
    Kirigami.Icon {
        id: icon
        visible: hint.parent.height >= caption.implicitHeight + 50
        anchors.horizontalCenter: parent.horizontalCenter
        width: 25
        height: 25
        source: hint.symbol
        color: hint.palette.link
        opacity: 0.72
        isMask: true
    }
    Label {
        id: caption
        width: parent.width
        text: hint.message
        color: Qt.tint(hint.palette.window, Qt.alpha(hint.palette.windowText, 0.72))
        wrapMode: Text.Wrap
        horizontalAlignment: Text.AlignHCenter
    }
}
