/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import online.wunjo.make as Wunjo

FocusScope {
    id: root
    required property Wunjo.UndoHistoryModel history
    required property string savedLabel

    SystemPalette {
        id: colors
    }

    Rectangle {
        anchors.fill: parent
        color: colors.base
    }

    ListView {
        id: list
        anchors.fill: parent
        model: root.history
        focus: true
        activeFocusOnTab: true
        clip: true
        spacing: 2
        topMargin: 4
        bottomMargin: 4
        currentIndex: root.history.currentStep
        keyNavigationEnabled: false

        function restoreCurrentRow() {
            currentIndex = Qt.binding(function() { return root.history.currentStep })
            if (currentIndex >= 0)
                positionViewAtIndex(currentIndex, ListView.Contain)
        }

        Connections {
            target: root.history
            function onModelReset() {
                list.restoreCurrentRow()
            }
        }

        function opensContextMenu(event) {
            return event.key === Qt.Key_Menu || (event.key === Qt.Key_F10 && event.modifiers === Qt.ShiftModifier)
        }

        Keys.onShortcutOverride: function(event) {
            if (opensContextMenu(event)) {
                event.accepted = true
            } else if (event.modifiers === Qt.NoModifier) {
                event.accepted = [Qt.Key_Up, Qt.Key_Down, Qt.Key_Home, Qt.Key_End,
                                  Qt.Key_PageUp, Qt.Key_PageDown].includes(event.key)
            }
        }

        Keys.onPressed: function(event) {
            if (opensContextMenu(event)) {
                actions.popup()
                event.accepted = true
                return
            }
            if (event.modifiers !== Qt.NoModifier)
                return
            const rowHeight = currentItem ? currentItem.height : 28
            const pageSize = Math.max(1, Math.floor(height / (rowHeight + spacing)))
            let step = currentIndex
            switch (event.key) {
            case Qt.Key_Up: --step; break
            case Qt.Key_Down: ++step; break
            case Qt.Key_Home: step = 0; break
            case Qt.Key_End: step = count - 1; break
            case Qt.Key_PageUp: step -= pageSize; break
            case Qt.Key_PageDown: step += pageSize; break
            default: return
            }
            if (count > 0)
                root.history.selectStep(Math.max(0, Math.min(count - 1, step)))
            event.accepted = true
        }

        ScrollBar.vertical: ScrollBar {
            id: scrollBar
        }

        delegate: ItemDelegate {
            id: row
            required property int index
            required property string label
            required property bool saved
            readonly property bool current: list.currentIndex === index

            x: 4
            width: list.width - 8
            height: Math.max(28, implicitContentHeight + 8)

            padding: 0
            leftPadding: 8
            topPadding: 0
            bottomPadding: 0
            rightPadding: scrollBar.size < 1.0 ? scrollBar.width + leftPadding : leftPadding
            leftInset: 0
            rightInset: 0
            topInset: 0
            bottomInset: 0
            hoverEnabled: true
            focusPolicy: Qt.NoFocus
            Accessible.name: saved ? label + ", " + root.savedLabel : label
            Accessible.role: Accessible.ListItem
            Accessible.selected: current

            onClicked: {
                list.forceActiveFocus(Qt.MouseFocusReason)
                root.history.selectStep(index)
            }

            background: Rectangle {
                radius: 4
                color: row.current ? colors.highlight : row.hovered ? colors.alternateBase : "transparent"
                border.width: row.current && list.activeFocus ? 1 : 0
                border.color: colors.highlightedText
            }

            contentItem: RowLayout {
                spacing: 12
                Label {
                    text: row.label
                    color: row.current ? colors.highlightedText : colors.text
                    textFormat: Text.PlainText
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
                Label {
                    visible: row.saved
                    text: root.savedLabel
                    color: row.current ? colors.highlightedText : colors.text
                    textFormat: Text.PlainText
                    font.pixelSize: 11
                }
            }
        }
    }

    TapHandler {
        acceptedButtons: Qt.RightButton
        onTapped: actions.popup()
    }

    Menu {
        id: actions

        MenuItem {
            text: root.history.clearLabel
            enabled: root.history.canClear
            onTriggered: root.history.clearHistory()
        }
    }
}
