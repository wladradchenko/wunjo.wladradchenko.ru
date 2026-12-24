// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Control {
    id: root
    padding: 0
    property alias editor: area
    property alias text: area.text
    property alias placeholderText: area.placeholderText
    property int lines: 5
    property bool grow: false
    property bool framed: true
    signal submitted()
    implicitHeight: Math.ceil((grow ? Math.min(lines, Math.max(1, area.lineCount)) : lines) * metrics.lineSpacing) + 16
    Layout.fillWidth: true
    Layout.minimumWidth: 0
    FontMetrics { id: metrics; font: area.font }

    Rectangle {
        anchors.fill: parent
        visible: root.framed
        color: root.palette.base
        radius: 4
        border.color: area.activeFocus ? root.palette.link : root.palette.mid
    }
    Flickable {
        anchors.fill: parent
        anchors.rightMargin: bar.visible ? 12 : 0
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        TextArea.flickable: TextArea {
            id: area
            readonly property color mentionColor: palette.link
            padding: 8
            background: null
            wrapMode: TextEdit.Wrap
            textFormat: TextEdit.PlainText
            selectByMouse: true
            Keys.onTabPressed: area.nextItemInFocusChain().forceActiveFocus(Qt.TabFocusReason)
            Keys.onBacktabPressed: area.nextItemInFocusChain(false).forceActiveFocus(Qt.BacktabFocusReason)
            Keys.onPressed: event => {
                if (root.grow && (event.key === Qt.Key_Return || event.key === Qt.Key_Enter) && !(event.modifiers & Qt.ShiftModifier)) {
                    event.accepted = true
                    root.submitted()
                }
            }
        }
        ScrollBar.vertical: ScrollBar {
            id: bar
            parent: root
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            width: 10
        }
    }
}
