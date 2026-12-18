// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Rectangle {
    id: root
    required property var backend
    property int sortColumn: 0
    property bool descending: true
    signal editRequested()

    radius: 4
    color: table.palette.base
    border.color: table.activeFocus ? table.palette.link : table.palette.mid

    function columnWidth(column) {
        const typeWidth = Math.min(128, Math.round(table.width * 0.15))
        const statusWidth = Math.min(174, Math.max(126, Math.round(table.width * 0.18)))
        const remaining = table.width - typeWidth - statusWidth
        const original = Math.round(remaining * 0.56)
        return [typeWidth, statusWidth, original, remaining - original][column]
    }

    HorizontalHeaderView {
        id: header
        syncView: table
        anchors.left: table.left
        anchors.top: parent.top
        anchors.topMargin: 2
        clip: true
        resizableColumns: true
        boundsBehavior: Flickable.StopAtBounds
        model: [KI18n.i18n("Type"), KI18n.i18n("Status"), KI18n.i18n("Original Path"), KI18n.i18n("New Path")]
        delegate: AbstractButton {
            id: heading
            required property int index
            required property string modelData
            implicitWidth: 120
            implicitHeight: Math.max(32, implicitContentHeight + 10)
            padding: 0
            text: modelData
            onClicked: {
                root.descending = root.sortColumn === heading.index ? !root.descending : false
                root.sortColumn = heading.index
                root.backend.sort(heading.index, root.descending)
                table.anchorRow = Math.max(0, table.currentRow)
            }
            contentItem: RowLayout {
                spacing: 4
                Label {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    Layout.leftMargin: 9
                    Layout.rightMargin: indicator.visible ? 0 : 6
                    text: heading.text
                    font.weight: Font.DemiBold
                    elide: Text.ElideRight
                }
                Kirigami.Icon {
                    id: indicator
                    Layout.preferredWidth: 14
                    Layout.preferredHeight: 14
                    Layout.rightMargin: 6
                    visible: heading.index === root.sortColumn
                    source: root.descending ? "arrow-down" : "arrow-up"
                    color: heading.palette.text
                    isMask: true
                }
            }
            background: Rectangle {
                color: heading.hovered ? table.palette.mid : table.palette.alternateBase
                Rectangle {
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    width: 1
                    height: parent.height - 12
                    color: table.palette.mid
                }
            }
        }
    }
    TableView {
        id: table
        objectName: "resources"
        anchors.fill: parent
        anchors.topMargin: header.height + 3
        anchors.leftMargin: 2
        anchors.bottomMargin: horizontal.size < 1 ? 14 : 2
        anchors.rightMargin: 14
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        model: root.backend.selection.model
        selectionModel: root.backend.selection
        selectionMode: TableView.ExtendedSelection
        editTriggers: TableView.NoEditTriggers
        selectionBehavior: TableView.SelectRows
        pointerNavigationEnabled: false
        activeFocusOnTab: true
        property int anchorRow: 0
        columnWidthProvider: column => explicitColumnWidth(column) >= 0 ? Math.max(60, explicitColumnWidth(column)) : root.columnWidth(column)
        onWidthChanged: Qt.callLater(table.forceLayout)
        Keys.onPressed: event => {
            if (event.matches(StandardKey.SelectAll)) {
                root.backend.selectRows(0, rows - 1, false)
                event.accepted = true
            } else if (event.key === Qt.Key_F2 && selectionModel.hasSelection) {
                root.editRequested()
                event.accepted = true
            }
        }
        ScrollBar.vertical: ScrollBar {
            parent: root
            anchors.top: table.top
            anchors.bottom: table.bottom
            anchors.right: parent.right
            anchors.rightMargin: 2
            width: 10
            policy: ScrollBar.AsNeeded
        }
        ScrollBar.horizontal: ScrollBar {
            id: horizontal
            parent: root
            anchors.left: table.left
            anchors.right: table.right
            anchors.bottom: parent.bottom
            anchors.bottomMargin: 2
            height: 10
            policy: ScrollBar.AsNeeded
        }
        delegate: Rectangle {
            id: cell
            objectName: "resource-" + row + "-" + column
            required property int row
            required property int column
            required property bool selected
            required property string display
            required property var decoration
            required property bool removed
            required property bool missing
            required property bool remote
            readonly property bool warning: remote || (column === 1 && missing)
            readonly property color negative: Kirigami.Theme.negativeTextColor
            implicitHeight: Math.max(28, label.implicitHeight + 10)
            implicitWidth: 120
            color: selected ? table.palette.highlight
                 : warning ? Qt.tint(table.palette.base, Qt.rgba(negative.r, negative.g, negative.b, 0.16))
                 : row % 2 ? table.palette.alternateBase : table.palette.base
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 9
                anchors.rightMargin: 6
                spacing: 6
                Kirigami.Icon {
                    visible: cell.column === 1 && !!cell.decoration
                    Layout.preferredWidth: 15
                    Layout.preferredHeight: 15
                    source: cell.decoration ?? ""
                    isMask: true
                    color: label.color
                }
                Label {
                    id: label
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    text: cell.display
                    textFormat: Text.PlainText
                    font.strikeout: cell.removed && cell.column === 2
                    opacity: cell.removed && !cell.selected ? 0.7 : 1
                    color: cell.selected ? table.palette.highlightedText : table.palette.text
                    wrapMode: cell.column === 1 ? Text.WordWrap : Text.NoWrap
                    maximumLineCount: cell.column === 1 ? 2 : 1
                    elide: cell.column >= 2 ? Text.ElideMiddle : Text.ElideRight
                    ToolTip.visible: pointer.containsMouse && (truncated || (cell.column === 2 && text.length))
                    ToolTip.delay: 450
                    ToolTip.text: text
                }
            }
            MouseArea {
                id: pointer
                anchors.fill: parent
                hoverEnabled: true
                onClicked: event => {
                    table.forceActiveFocus()
                    if (!(event.modifiers & Qt.ShiftModifier))
                        table.anchorRow = cell.row
                    root.backend.selectRows(table.anchorRow, cell.row, (event.modifiers & Qt.ControlModifier) !== 0)
                }
                onDoubleClicked: root.editRequested()
            }
        }
    }
}
