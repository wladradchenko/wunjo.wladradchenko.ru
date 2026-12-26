/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami
import org.kde.ki18n
import online.wunjo.make as Wunjo

FocusScope {
    id: root
    required property Wunjo.ProjectBinViewModel entries
    property int editRow: -1
    property int editColumn: -1
    property int dropRow: -2 // -2 outside, -1 empty space, otherwise the row under the pointer
    property bool hasMedia: true
    readonly property var activeView: content.item
    readonly property real verticalGutter: activeView?.verticalGutter ?? 0
    readonly property real horizontalGutter: activeView?.horizontalGutter ?? 0
    readonly property real viewportWidth: content.width

    SystemPalette { id: colors }

    Connections {
        target: root.entries
        function onModelAboutToBeReset() { root.editRow = -1 }
    }

    function visibleColumnAt(x) {
        let start = 0
        for (const column of entries.columns) {
            const width = columnWidth(column)
            if (x >= start && x < start + width)
                return column.id
            start += width
        }
        return -1
    }

    function columnWidth(column) {
        if (column.id !== Wunjo.ProjectBinViewModel.Name)
            return column.width
        let otherWidth = 0
        for (const other of entries.columns)
            if (other.id !== Wunjo.ProjectBinViewModel.Name)
                otherWidth += other.width
        return Math.max(column.width, root.viewportWidth - otherWidth)
    }

    function inViewport(position) {
        const view = root.activeView
        if (!view)
            return false
        const point = root.mapToItem(view, position.x, position.y)
        return point.x >= 0 && point.y >= 0 && point.x < view.width && point.y < view.height
    }

    function hit(position) {
        const view = root.activeView
        if (!inViewport(position))
            return []
        const local = root.mapToItem(view.contentItem, position.x, position.y)
        const row = view.indexAt(local.x, local.y)
        if (entries.grid && row >= 0) {
            const entry = view.itemAtIndex(row)
            if (!entry || !entry.containsMedia(root.mapToItem(entry, position.x, position.y)))
                return []
        }
        const column = entries.grid ? Wunjo.ProjectBinViewModel.Name : visibleColumnAt(local.x)
        return row >= 0 && column >= 0 ? [row, column] : []
    }

    function rowRect(index, column) {
        const row = root.activeView?.itemAtIndex(index)
        if (!row)
            return Qt.rect(0, 0, 0, 0)
        return row.geometryInRoot(column)
    }

    function showRow(index) {
        root.activeView?.positionViewAtIndex(index, entries.grid ? GridView.Contain : ListView.Contain)
        return 0
    }

    function beginEdit(index, column) {
        showRow(index)
        editColumn = column
        editRow = index
        return 0
    }

    function overDisclosure(position) {
        const target = hit(position)
        const row = target.length > 0 ? root.activeView.itemAtIndex(target[0]) : null
        return row ? row.disclosureContains(position) : false
    }

    function thumbnailPosition(position) {
        const target = hit(position)
        const row = target.length > 0 ? root.activeView.itemAtIndex(target[0]) : null
        return row ? row.previewPosition(position) : -1
    }

    function mediaDragMode(position) {
        const target = hit(position)
        const row = target.length > 0 ? root.activeView.itemAtIndex(target[0]) : null
        return row ? row.dragMode(position) : 0
    }

    function dragPosition(position) {
        const view = root.activeView
        if (view) {
            const y = root.mapToItem(view, position.x, position.y).y
            if (y < 24)
                view.contentY = Math.max(view.originY, view.contentY - 14)
            else if (y >= view.height - 24)
                view.contentY = Math.min(view.originY + Math.max(0, view.contentHeight - view.height), view.contentY + 14)
        }
        const target = hit(position)
        dropRow = target.length ? target[0] : -1
        return 0
    }

    function moveSelection(key, modifiers) {
        const view = root.activeView
        if (!view || entries.rowCount() === 0)
            return
        const current = entries.currentRow
        const columns = entries.grid ? Math.max(1, Math.floor(view.width / view.cellWidth)) : 1
        const page = Math.max(1, Math.floor(view.height / (entries.grid ? view.cellHeight : 40))) * columns
        let row = current
        switch (key) {
        case Qt.Key_Up: row -= columns; break
        case Qt.Key_Down: row += columns; break
        case Qt.Key_Left:
        case Qt.Key_Right: {
            if (entries.grid) {
                row += key === Qt.Key_Left ? -1 : 1
            } else {
                const entry = view.itemAtIndex(current)
                if (entry?.hasChildren && entry.opened !== (key === Qt.Key_Right)) {
                    entries.toggleExpanded(current, false)
                    return
                }
                row = key === Qt.Key_Left ? entries.parentRow(current) : current + (entry?.opened ? 1 : 0)
            }
            break
        }
        case Qt.Key_Home: row = 0; break
        case Qt.Key_End: row = entries.rowCount() - 1; break
        case Qt.Key_PageUp: row -= page; break
        case Qt.Key_PageDown: row += page; break
        }
        row = Math.max(0, Math.min(entries.rowCount() - 1, row))
        entries.select(row, modifiers)
        showRow(row)
    }

    Rectangle {
        anchors.fill: parent
        color: colors.window
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        Item {
            id: headings
            visible: !root.entries.grid
            clip: true
            implicitHeight: 28
            Layout.fillWidth: true
            Layout.rightMargin: root.verticalGutter

            Row {
                x: -(root.activeView?.contentX ?? 0)

                Repeater {
                    model: root.entries.columns

                    ItemDelegate {
                        id: heading
                        required property var modelData
                        width: root.columnWidth(modelData)
                        height: headings.height
                        leftPadding: 8
                        rightPadding: 12
                        topPadding: 0
                        bottomPadding: 0
                        text: modelData.title + (modelData.sorted ? (modelData.descending ? "  ▾" : "  ▴") : "")
                        onClicked: root.entries.sortBy(modelData.id)

                        MouseArea {
                            width: 8
                            anchors.right: parent.right
                            anchors.top: parent.top
                            anchors.bottom: parent.bottom
                            cursorShape: Qt.SplitHCursor
                            property int startWidth
                            property real startX
                            onPressed: function(mouse) {
                                startX = mapToItem(root, mouse.x, 0).x
                                startWidth = heading.width
                            }
                            onPositionChanged: function(mouse) {
                                if (pressed)
                                    root.entries.resizeColumn(heading.modelData.id, startWidth + mapToItem(root, mouse.x, 0).x - startX)
                            }
                        }
                    }
                }
            }
        }

        Item {
            id: viewFrame
            Layout.fillWidth: true
            Layout.fillHeight: true

            Loader {
                id: content
                anchors.fill: parent
                anchors.rightMargin: root.verticalGutter
                anchors.bottomMargin: root.horizontalGutter
                focus: true

                sourceComponent: root.entries.grid ? gridView : treeView
                Keys.onShortcutOverride: function(event) {
                    if (!(event.modifiers & ~(Qt.ShiftModifier | Qt.ControlModifier)))
                        event.accepted = [Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right, Qt.Key_Home, Qt.Key_End,
                                          Qt.Key_PageUp, Qt.Key_PageDown].includes(event.key)
                }
                Keys.onPressed: function(event) {
                    if (event.accepted)
                        return
                    if ((event.key === Qt.Key_Return || event.key === Qt.Key_Enter) && root.entries.currentMotion.scene_id) {
                        event.accepted = true
                        root.entries.motionActivated(root.entries.currentMotion.scene_id)
                        return
                    }
                    if ([Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right, Qt.Key_Home, Qt.Key_End,
                         Qt.Key_PageUp, Qt.Key_PageDown].includes(event.key)) {
                        root.moveSelection(event.key, event.modifiers)
                        event.accepted = true
                    }
                }
            }
        }
    }

    // A new project can already contain folders. Reserve their rows before
    // positioning the same hint used in the properties and effects panels.
    Item {
        parent: viewFrame
        objectName: "binImportHint"
        width: content.width
        y: (root.activeView?.contentHeight ?? 0) + 12
        height: Math.max(0, content.height - y - 12)
        visible: !root.hasMedia && !root.entries.hasMotion && height > 0 && height >= importHint.implicitHeight && importHint.lineCount <= 4
        PanelHint {
            id: importHint
            symbol: "wunjo-add-clip"
            message: KI18n.i18n("Double click or drop files here to import media")
        }
        Binding {
            target: importHint.visible && importHint.frame?.binGroup?.binActive ? importHint.frame : null
            property: "binImportHint"
            when: !!target
            value: importHint
        }
    }

    Rectangle {
        anchors.fill: parent
        visible: root.dropRow >= -1
        border.color: colors.accent
        color: Qt.alpha(border.color, 0.08)
    }

    component BinVerticalScrollBar: ScrollBar {
        parent: viewFrame
        width: implicitWidth
        height: Math.max(0, content.height - 4)
        x: viewFrame.width - width - 2
        y: 2
        policy: ScrollBar.AsNeeded
    }

    Component {
        id: treeView
        ListView {
            id: list
            readonly property real verticalGutter: verticalBar.implicitWidth + 4
            readonly property real horizontalGutter: contentWidth > width ? horizontalBar.implicitHeight + 4 : 0
            clip: true
            focus: true
            model: root.entries
            contentWidth: Math.max(width, root.entries.columns.reduce((sum, col) => sum + root.columnWidth(col), 0))
            flickableDirection: Flickable.AutoFlickIfNeeded
            delegate: MediaEntry { width: list.contentWidth }
            ScrollBar.vertical: BinVerticalScrollBar { id: verticalBar }
            ScrollBar.horizontal: ScrollBar {
                id: horizontalBar
                parent: viewFrame
                width: Math.max(0, content.width - 4)
                height: implicitHeight
                x: 2
                y: viewFrame.height - height - 2
                policy: ScrollBar.AsNeeded
            }
        }
    }

    Component {
        id: gridView
        BinGrid {
            id: grid
            readonly property real verticalGutter: verticalBar.implicitWidth + 4
            readonly property real horizontalGutter: 0
            thumbnailHeight: root.entries.thumbnailSize.height
            model: root.entries
            delegate: MediaEntry {
                width: grid.cellWidth
                height: grid.cellHeight
                gridLayout: true
            }
            ScrollBar.vertical: BinVerticalScrollBar { id: verticalBar }
        }
    }

    component MediaEntry: Item {
        id: entry
        required property int index
        required property string motionId
        required property string label
        required property url thumbnail
        required property string duration
        required property int depth
        required property bool folder
        required property bool opened
        required property bool hasChildren
        required property bool selected
        required property var details
        required property var tagColors
        required property string usage
        required property string info
        required property int ratingValue
        required property bool audioVideo
        required property bool audioUsed
        required property bool videoUsed
        required property string overlay
        required property int jobProgress
        required property bool proxyClip
        required property bool missing
        required property bool waiting
        required property bool ready
        property bool gridLayout: false
        readonly property real indentation: gridLayout ? 0 : entry.depth * 16
        readonly property real nameWidth: gridLayout ? width : (root.entries.columns.length > 0 ? root.columnWidth(root.entries.columns[0]) : width)
        readonly property bool editing: root.editRow === index
        height: folder ? 25 : Math.max(40, root.entries.thumbnailSize.height + 4)
        Accessible.name: label
        Accessible.role: Accessible.ListItem
        Accessible.selected: selected

        // GridView.indexAt also returns the cell in the gap between thumbnails.
        function containsMedia(point) {
            return !gridLayout || (point.x >= thumb.x && point.x < thumb.x + thumb.width
                && point.y >= thumb.y && point.y < nameBlock.y + nameBlock.height)
        }

        function geometryInRoot(column) {
            if (column === Wunjo.ProjectBinViewModel.Name) {
                const p = entry.mapToItem(root, gridLayout ? 0 : indentation + 20, 0)
                return Qt.rect(p.x, p.y, nameWidth, height)
            }
            let offset = nameWidth
            for (const detail of root.entries.columns) {
                if (detail.id === Wunjo.ProjectBinViewModel.Name)
                    continue
                const width = root.columnWidth(detail)
                if (detail.id === column) {
                    const p = entry.mapToItem(root, offset, 0)
                    return Qt.rect(p.x, p.y, width, height)
                }
                offset += width
            }
            return Qt.rect(0, 0, 0, 0)
        }

        function disclosureContains(position) {
            const local = root.mapToItem(disclosure, position.x, position.y)
            return disclosure.visible && local.x >= 0 && local.y >= 0 && local.x < disclosure.width && local.y < disclosure.height
        }

        function previewPosition(position) {
            const local = root.mapToItem(thumb, position.x, position.y)
            return !folder && ready && local.y >= 0 && local.y < thumb.height && local.x >= 0 && local.x < thumb.width
                    ? local.x / thumb.width : -1
        }

        function dragMode(position) {
            if (!streams.visible)
                return 0
            const local = root.mapToItem(streams, position.x, position.y)
            if (local.x < 0 || local.x >= streams.width || local.y < 0 || local.y >= streams.height)
                return 0
            return local.x < streams.width / 2 ? 1 : 2
        }

        Rectangle {
            anchors.fill: parent
            anchors.margins: entry.gridLayout ? 2 : 0
            radius: entry.gridLayout ? 6 : 0
            border.width: entry.folder && root.dropRow === entry.index ? 2 : 0
            border.color: colors.accent
            color: entry.gridLayout ? Qt.alpha(colors.accent, entry.selected ? 0.15 : hover.hovered ? 0.065 : 0)
                  : entry.selected ? colors.highlight : entry.index % 2 === 0 ? colors.window : colors.alternateBase
        }

        DragHandler {
            enabled: !!entry.motionId
            target: null
            onActiveChanged: entry.Drag.active = active
        }
        Drag.dragType: Drag.Automatic
        Drag.supportedActions: Qt.CopyAction
        Drag.mimeData: ({"text/wunjo-motion": motionId})
        Drag.imageSource: motionId ? thumbnail : ""
        Drag.imageSourceSize: Qt.size(96, 54)

        TapHandler {
            id: selectionTap
            enabled: !entry.editing
            onTapped: {
                if (!entry.containsMedia(selectionTap.point.position))
                    return
                if (disclosure.visible && disclosure.contains(entry.mapToItem(disclosure, selectionTap.point.position)))
                    return
                root.entries.select(entry.index, selectionTap.point.modifiers)
                root.activeView.forceActiveFocus(Qt.MouseFocusReason)
            }
        }

        ToolButton {
            id: disclosure
            visible: !entry.gridLayout && entry.hasChildren
            x: entry.indentation
            width: 20
            height: Math.min(entry.height, 24)
            padding: 2
            text: entry.opened ? "▾" : "▸"
            focusPolicy: Qt.NoFocus
            Accessible.name: entry.opened ? KI18n.i18n("Collapse folder") : KI18n.i18n("Expand folder")
            MouseArea {
                anchors.fill: parent
                onClicked: function(mouse) {
                    root.entries.toggleExpanded(entry.index, Boolean(mouse.modifiers & Qt.ShiftModifier))
                }
            }
            onClicked: root.entries.toggleExpanded(entry.index, false)
        }

        Item {
            id: thumb
            x: entry.gridLayout ? 4 : entry.indentation + 21
            y: entry.gridLayout ? 4 : 2
            width: entry.gridLayout ? entry.width - 8 : entry.folder ? 18 : root.entries.thumbnailSize.width
            height: entry.gridLayout ? Math.max(42, Math.round(width * 9 / 16)) : entry.folder ? 18 : root.entries.thumbnailSize.height
            visible: width > 0 && height > 0

            Rectangle {
                anchors.fill: parent
                visible: entry.gridLayout
                radius: 5
                color: entry.motionId && entry.thumbnail.toString() ? "#55585e" : colors.base
            }
            Image {
                anchors.fill: parent
                source: thumb.width > 0 && thumb.height > 0 ? entry.thumbnail : ""
                fillMode: Image.PreserveAspectFit
                sourceSize: Qt.size(thumb.width, thumb.height)
                smooth: true
            }
            Kirigami.Icon {
                visible: !!entry.motionId && !entry.thumbnail.toString()
                anchors.centerIn: parent
                width: Math.min(32, parent.height)
                height: width
                source: visible ? "video-x-generic" : ""
                color: colors.windowText
                isMask: true
            }

            Rectangle {
                anchors.fill: parent
                color: "transparent"
                radius: 5
                border.width: entry.missing || entry.waiting || (entry.gridLayout && entry.selected) ? 1 : 0
                border.color: entry.missing ? "#e46767" : entry.selected ? colors.accent : colors.mid
            }
            Label {
                anchors.left: parent.left
                anchors.bottom: parent.bottom
                anchors.margins: 4
                visible: entry.gridLayout && !entry.folder && entry.duration.length > 0 && implicitWidth + 8 < parent.width && !entry.overlay
                text: entry.duration
                color: "white"
                font.pixelSize: 11
                leftPadding: 4
                rightPadding: 4
                topPadding: 1
                bottomPadding: 1
                background: Rectangle { radius: 3; color: "#c0080a0e" }
            }

            Label {
                visible: entry.proxyClip
                anchors.left: parent.left
                anchors.top: parent.top
                padding: 2
                text: KI18n.i18nc("@label The first letter of Proxy, used as abbreviation", "P")
                color: "#191919"
                background: Rectangle { color: "#dcdb49" }
            }

            Label {
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                anchors.margins: 4
                visible: entry.gridLayout && entry.usage.length > 0 && entry.usage !== "0"
                text: entry.usage
                padding: 2
                font.pixelSize: 11
                color: colors.highlightedText
                background: Rectangle { radius: 3; color: colors.highlight }
            }

            Column {
                anchors.left: parent.left
                anchors.top: parent.top
                anchors.margins: 3
                spacing: 2
                Repeater {
                    model: entry.tagColors
                    Rectangle {
                        required property string modelData
                        width: 7
                        height: 7
                        radius: 3.5
                        color: modelData
                    }
                }
            }

            ToolButton {
                visible: entry.overlay.length > 0
                anchors.left: parent.left
                anchors.bottom: parent.bottom
                width: 17
                height: 17
                padding: 1
                enabled: false
                icon.name: entry.overlay
            }

            ProgressBar {
                visible: entry.jobProgress >= 0 && entry.jobProgress < 100
                anchors.bottom: parent.bottom
                anchors.horizontalCenter: parent.horizontalCenter
                width: parent.width * .75
                from: 0
                to: 100
                value: entry.jobProgress
            }
        }

        Rectangle {
            id: streams
            readonly property real viewportRight: (root.activeView?.contentX ?? 0) + root.viewportWidth - 4
            // Keep the whole thumbnail draggable when there is no room above the duration.
            visible: entry.audioVideo && entry.ready && (!entry.gridLayout || thumb.height >= height + 28)
            width: entry.gridLayout ? 56 : 48
            height: entry.gridLayout ? 26 : 24
            x: entry.gridLayout ? thumb.x + thumb.width - width - 4
                                : Math.max(thumb.x + thumb.width, Math.min(entry.nameWidth - 3, viewportRight) - width)
            y: entry.gridLayout ? thumb.y + 4 : 1
            radius: 5
            color: entry.gridLayout ? "#c0080a0e" : "transparent"

            Row {
                Repeater {
                    model: 2
                    ToolButton {
                        id: stream
                        required property int index
                        readonly property bool audio: index === 0
                        readonly property bool used: audio ? entry.audioUsed : entry.videoUsed
                        width: streams.width / 2
                        height: streams.height
                        padding: 3
                        horizontalPadding: 3
                        focusPolicy: Qt.NoFocus
                        display: AbstractButton.IconOnly
                        icon.name: audio ? "audio-volume-medium" : "wunjo-show-video"
                        icon.width: 16
                        icon.height: 16
                        icon.color: entry.gridLayout ? "white" : entry.selected ? colors.highlightedText : colors.text
                        opacity: used || hovered ? 1 : 0.8
                        background: Rectangle {
                            radius: streams.radius
                            color: stream.hovered ? Qt.alpha(stream.icon.color, 0.22) : "transparent"
                        }
                        text: audio ? KI18n.i18n("Drag to add only audio to timeline")
                                    : KI18n.i18n("Drag to add only video to timeline")
                        ToolTip.visible: hovered && !down
                        ToolTip.delay: 450
                        ToolTip.text: text
                    }
                }
            }
            HoverHandler { id: dragHover; cursorShape: Qt.OpenHandCursor }
        }

        Column {
            id: nameBlock
            visible: !entry.editing || root.editColumn !== Wunjo.ProjectBinViewModel.Name
            x: entry.gridLayout ? 4 : thumb.x + thumb.width + 5
            y: entry.gridLayout ? thumb.y + thumb.height + 2 : 2
            width: entry.gridLayout ? entry.width - 8
                                    : Math.max(0, (streams.visible ? streams.x : entry.nameWidth) - x - 3)
            spacing: 1
            Label {
                width: parent.width
                text: entry.label
                textFormat: Text.PlainText
                color: entry.selected ? (entry.gridLayout ? colors.accent : colors.highlightedText) : colors.text
                font.weight: entry.gridLayout ? Font.Normal : Font.DemiBold
                font.pixelSize: entry.gridLayout ? 13 : 14
                maximumLineCount: entry.gridLayout ? 2 : 1
                wrapMode: entry.gridLayout ? Text.Wrap : Text.NoWrap
                elide: Text.ElideMiddle
            }
            Label {
                width: parent.width
                visible: !entry.gridLayout && !entry.folder && text.length > 0
                text: entry.duration + (entry.usage.length > 0 && entry.usage !== "0" ? "  " + entry.usage : "")
                color: entry.selected ? colors.highlightedText : colors.text
                opacity: entry.selected ? 1 : 0.75
                textFormat: Text.PlainText
                elide: Text.ElideRight
            }
        }

        Row {
            id: detailsRow
            visible: !entry.gridLayout
            x: entry.nameWidth
            height: parent.height
            Repeater {
                model: root.entries.columns.filter(column => column.id !== Wunjo.ProjectBinViewModel.Name)
                Item {
                    id: cell
                    required property var modelData
                    readonly property int columnId: modelData.id
                    width: root.columnWidth(modelData)
                    height: detailsRow.height

                    Label {
                        visible: cell.columnId !== Wunjo.ProjectBinViewModel.Rating
                                 && (!entry.editing || root.editColumn !== cell.columnId)
                        anchors.fill: parent
                        anchors.margins: 4
                        text: cell.columnId === Wunjo.ProjectBinViewModel.Date ? entry.details.date : entry.details.description
                        textFormat: Text.PlainText
                        color: entry.selected ? colors.highlightedText : colors.text
                        elide: Text.ElideRight
                        verticalAlignment: Text.AlignVCenter
                    }

                    Row {
                        visible: cell.columnId === Wunjo.ProjectBinViewModel.Rating && !entry.folder && !entry.motionId
                        anchors.centerIn: parent
                        spacing: 0
                        Repeater {
                            model: 5
                            ToolButton {
                                required property int index
                                width: Math.min(17, cell.width / 5)
                                height: 24
                                padding: 0
                                focusPolicy: Qt.NoFocus
                                text: entry.ratingValue >= 2 * (index + 1) ? "★" : "☆"
                                Accessible.name: KI18n.i18np("%1 Star", "%1 Stars", index + 1)
                                onClicked: root.entries.setRating(entry.index, entry.ratingValue === 2 * (index + 1) ? 0 : index + 1)
                            }
                        }
                    }
                }
            }
        }

        Loader {
            active: entry.editing
            width: root.editColumn === Wunjo.ProjectBinViewModel.Name ? nameBlock.width : 96
            x: root.editColumn === Wunjo.ProjectBinViewModel.Name ? nameBlock.x : entry.nameWidth
            y: nameBlock.y
            sourceComponent: TextField {
                text: root.editColumn === Wunjo.ProjectBinViewModel.Description ? entry.details.description : entry.label
                Component.onCompleted: {
                    forceActiveFocus(Qt.OtherFocusReason)
                    selectAll()
                }
                onEditingFinished: {
                    if (root.editRow === entry.index) {
                        root.editRow = -1
                        root.entries.commitEdit(text)
                    }
                }
                Keys.onEscapePressed: root.editRow = -1
            }
        }

        HoverHandler { id: hover }
        ToolTip.visible: hover.hovered && !entry.Drag.active && !dragHover.hovered && (entry.label.length > 0 || entry.info.length > 0)
        ToolTip.delay: 550
        ToolTip.text: entry.info.includes(entry.label) ? entry.info : entry.label + (entry.info ? "\n" + entry.info : "")
    }
}
