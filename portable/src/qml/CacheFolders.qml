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
    readonly property int dateWidth: Math.ceil(metrics.advanceWidth(Qt.formatDateTime(new Date(2026, 10, 28, 23, 58, 59), Locale.ShortFormat))) + 30
    readonly property int sizeWidth: Math.ceil(metrics.advanceWidth("999.9 MiB")) + 36
    function cellWidth(column) {
        if (column === 2)
            return dateWidth
        if (column === 1)
            return sizeWidth
        return Math.max(120, table.width - dateWidth - sizeWidth)
    }
    FontMetrics { id: metrics; font: emptyLabel.font }
    color: table.palette.base
    border.color: table.activeFocus ? table.palette.link : table.palette.mid
    radius: 4

    Row {
        id: header
        x: table.x
        y: 1
        Repeater {
            model: [KI18n.i18n("Folder"), KI18n.i18n("Size"), KI18n.i18n("Date")]
            delegate: AbstractButton {
                id: heading
                required property string modelData
                required property int index
                width: root.cellWidth(index)
                height: 32
                text: modelData
                onClicked: {
                    root.descending = root.sortColumn === index ? !root.descending : false
                    root.sortColumn = index
                    root.backend.sort(index, root.descending)
                    table.anchorRow = Math.max(0, table.currentRow)
                }
                contentItem: RowLayout {
                    spacing: 4
                    Label {
                        Layout.leftMargin: 10
                        Layout.fillWidth: true
                        text: heading.text
                        font.weight: Font.DemiBold
                        elide: Text.ElideRight
                    }
                    Kirigami.Icon {
                        Layout.rightMargin: 6
                        Layout.preferredWidth: 14
                        Layout.preferredHeight: 14
                        visible: root.sortColumn === heading.index
                        source: root.descending ? "arrow-down" : "arrow-up"
                        isMask: true
                        color: heading.palette.text
                    }
                }
            }
        }
    }
    Rectangle {
        anchors.top: header.bottom
        anchors.horizontalCenter: parent.horizontalCenter
        width: parent.width - 2
        height: 1
        color: table.palette.mid
    }
    TableView {
        id: table
        objectName: "cacheFolders"
        anchors.fill: parent
        anchors.topMargin: header.height + 3
        anchors.leftMargin: 2
        anchors.bottomMargin: 2
        anchors.rightMargin: 14
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        flickableDirection: Flickable.VerticalFlick
        model: root.backend.selection.model
        selectionModel: root.backend.selection
        selectionBehavior: TableView.SelectRows
        selectionMode: TableView.ExtendedSelection
        pointerNavigationEnabled: false
        property int anchorRow: 0
        Connections {
            target: root.backend
            function onChanged() { table.anchorRow = 0 }
        }
        columnWidthProvider: column => root.cellWidth(column)
        onWidthChanged: Qt.callLater(table.forceLayout)
        Keys.onReturnPressed: root.backend.openFolder(currentRow)
        Keys.onEnterPressed: root.backend.openFolder(currentRow)
        Keys.onPressed: event => {
            if (event.matches(StandardKey.SelectAll)) {
                root.backend.selectAll()
                event.accepted = true
            }
        }
        ScrollBar.vertical: ScrollBar {
            id: scroll
            parent: root
            anchors.top: parent.top
            anchors.topMargin: header.height + 3
            anchors.bottom: parent.bottom
            anchors.right: parent.right
            anchors.rightMargin: 2
            width: 10
            policy: ScrollBar.AsNeeded
        }
        delegate: Rectangle {
            id: cell
            required property int row
            required property int column
            required property bool selected
            required property string display
            required property var decoration
            implicitHeight: Math.max(32, label.implicitHeight + 10)
            implicitWidth: 110
            color: selected ? table.palette.highlight : row % 2 ? table.palette.alternateBase : table.palette.base
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 10
                anchors.rightMargin: 8
                spacing: 7
                Kirigami.Icon {
                    visible: cell.column === 0
                    Layout.preferredWidth: 16
                    Layout.preferredHeight: 16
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
                    color: cell.selected ? table.palette.highlightedText : table.palette.text
                    elide: Text.ElideRight
                    ToolTip.visible: hover.hovered && truncated
                    ToolTip.text: text
                    HoverHandler { id: hover }
                }
            }
            MouseArea {
                anchors.fill: parent
                onClicked: event => {
                    table.forceActiveFocus()
                    const extend = (event.modifiers & Qt.ShiftModifier) !== 0
                    const toggle = (event.modifiers & Qt.ControlModifier) !== 0
                    if (!extend)
                        table.anchorRow = cell.row
                    root.backend.selectRows(table.anchorRow, cell.row, toggle)
                }
                onDoubleClicked: root.backend.openFolder(cell.row)
            }
        }
    }
    Label {
        id: emptyLabel
        anchors.centerIn: table
        visible: !table.rows
        text: root.backend.scanning ? KI18n.i18n("Calculating...") : KI18n.i18n("No cache files found.")
    }
}
