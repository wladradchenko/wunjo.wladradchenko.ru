/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Control {
    id: root
    required property var backend
    readonly property var state: backend.state
    readonly property bool listHasFocus: listing.activeFocus
    readonly property bool searchHasFocus: search.activeFocus
    readonly property int rowHeight: Math.max(32, Math.ceil(metrics.height) + 8)
    padding: 5

    FontMetrics { id: metrics; font: root.font }
    SystemPalette { id: colors }
    background: Rectangle { color: root.palette.window }

    function focusSearch() {
        search.forceActiveFocus(Qt.ShortcutFocusReason)
    }

    function focusList() {
        listing.forceActiveFocus(Qt.OtherFocusReason)
    }

    function reveal(row) {
        if (row >= 0 && row < listing.count)
            listing.positionViewAtIndex(row, ListView.Contain)
    }

    component ActionButton: ToolButton {
        id: tool
        required property string symbol
        required property string label
        implicitWidth: root.rowHeight
        implicitHeight: root.rowHeight
        display: AbstractButton.IconOnly
        Accessible.name: label
        ToolTip.delay: 600
        ToolTip.visible: hovered
        ToolTip.text: label
        contentItem: Item {
            Kirigami.Icon {
                anchors.centerIn: parent
                width: 16
                height: width
                source: tool.symbol
                isMask: true
                color: colors.text
            }
        }
    }

    component CategoryMenu: EditorMenu {
        id: chooser
        required property bool filter
        property var choices: []
        onAboutToShow: choices = root.backend.categories(filter)

        Instantiator {
            model: chooser.choices
            delegate: MenuItem {
                required property var modelData
                text: modelData.name
                checkable: true
                checked: chooser.filter ? root.state.filter.includes(modelData.id) : root.state.defaultCategory === modelData.id
                icon.name: "tag"
                icon.color: modelData.color
                onTriggered: {
                    if (chooser.filter)
                        root.backend.toggleCategory(modelData.id)
                    else
                        root.backend.setDefaultCategory(modelData.id)
                }
            }
            onObjectAdded: (index, object) => chooser.insertItem(index + (chooser.filter ? 1 : 0), object)
            onObjectRemoved: (index, object) => chooser.removeItem(object)
        }
    }

    Connections {
        target: root.backend
        function onRevealRow(row) {
            Qt.callLater(root.reveal, row)
        }
    }

    contentItem: ColumnLayout {
        spacing: 4

        RowLayout {
            Layout.fillWidth: true
            spacing: 3
            Label {
                Layout.fillWidth: true
                text: root.state.name
                textFormat: Text.PlainText
                elide: Text.ElideRight
                ToolTip.visible: nameHover.hovered && truncated
                ToolTip.text: text
                HoverHandler { id: nameHover }
            }
            ActionButton {
                symbol: "edit-select-all"
                label: KI18n.i18n("Show markers for all clips in the project")
                checkable: true
                checked: root.state.all
                onClicked: root.backend.showAllMarkers(checked)
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 3

            TextField {
                id: search
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                implicitHeight: root.rowHeight
                topPadding: 4
                bottomPadding: 4
                verticalAlignment: TextInput.AlignVCenter
                enabled: root.state.available
                placeholderText: root.state.prompt
                Accessible.name: placeholderText
                text: root.state.search
                background: Rectangle {
                    radius: 4
                    color: colors.base
                    border.color: search.activeFocus ? Kirigami.Theme.focusColor : colors.mid
                }
                onTextEdited: root.backend.filterView(text)
                onAccepted: root.backend.filterView("")
                Keys.onShortcutOverride: event => {
                    if (event.key === Qt.Key_Escape)
                        event.accepted = true
                }
                Keys.onEscapePressed: {
                    if (text.length)
                        root.backend.filterView("")
                    else
                        listing.forceActiveFocus()
                }
            }
            ActionButton {
                symbol: "edit-clear"
                label: KI18n.i18n("Clear Search")
                enabled: search.enabled && search.length > 0
                onClicked: {
                    root.backend.filterView("")
                    root.focusSearch()
                }
            }
            ActionButton {
                symbol: "view-filter"
                label: KI18n.i18n("Filter marker categories")
                enabled: root.state.available
                onClicked: filters.popup()
                Rectangle {
                    visible: root.state.filter.length > 0
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    anchors.margins: 3
                    width: 6
                    height: width
                    radius: 2
                    color: Kirigami.Theme.focusColor
                }
                CategoryMenu {
                    id: filters
                    filter: true
                    MenuItem {
                        text: KI18n.i18n("All Categories")
                        checkable: true
                        checked: root.state.filter.length === 0
                        onTriggered: root.backend.toggleCategory(-1)
                    }
                }
            }
            ActionButton {
                symbol: "view-sort"
                label: KI18n.i18n("Sort")
                enabled: root.state.available
                onClicked: sortMenu.popup()
                EditorMenu {
                    id: sortMenu
                    MenuItem {
                        text: KI18n.i18n("Sort by Time")
                        checkable: true
                        checked: root.state.sort === 1
                        onTriggered: root.backend.sortView(1)
                    }
                    MenuItem {
                        text: KI18n.i18n("Sort by Category")
                        checkable: true
                        checked: root.state.sort === 0
                        onTriggered: root.backend.sortView(0)
                    }
                    MenuItem {
                        text: KI18n.i18n("Sort by Comment")
                        checkable: true
                        checked: root.state.sort === 2
                        onTriggered: root.backend.sortView(2)
                    }
                    MenuSeparator {}
                    MenuItem {
                        text: KI18n.i18n("Descending")
                        checkable: true
                        checked: root.state.descending
                        onTriggered: root.backend.changeSortOrder(checked)
                    }
                }
            }
        }

        Rectangle {
            id: markerArea
            Layout.fillWidth: true
            Layout.fillHeight: true
            color: colors.base
            border.color: colors.mid
            radius: 4

            ListView {
                id: listing
                anchors.fill: parent
                anchors.margins: 1
                anchors.rightMargin: scrollbar.width + 5
                clip: true
                activeFocusOnTab: true
                keyNavigationEnabled: false
                boundsBehavior: Flickable.StopAtBounds
                model: root.backend.entries
                currentIndex: root.state.row
                Accessible.name: KI18n.i18n("Markers")
                delegate: MarkerRow { width: listing.width }
                ScrollBar.vertical: ScrollBar {
                    id: scrollbar
                    parent: markerArea
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    anchors.right: parent.right
                    anchors.margins: 2
                    policy: ScrollBar.AsNeeded
                }
                Keys.onShortcutOverride: event => {
                    if (event.matches(StandardKey.SelectAll) || [Qt.Key_Delete, Qt.Key_F2, Qt.Key_Up, Qt.Key_Down,
                        Qt.Key_Home, Qt.Key_End, Qt.Key_PageUp, Qt.Key_PageDown].includes(event.key))
                        event.accepted = true
                }
                Keys.onPressed: event => {
                    if (event.matches(StandardKey.SelectAll)) {
                        root.backend.selectAll()
                        event.accepted = true
                        return
                    }
                    let row = currentIndex
                    switch (event.key) {
                    case Qt.Key_Up: row--; break
                    case Qt.Key_Down: row++; break
                    case Qt.Key_Home: row = 0; break
                    case Qt.Key_End: row = count - 1; break
                    case Qt.Key_PageUp: row -= Math.max(1, Math.floor(height / root.rowHeight)); break
                    case Qt.Key_PageDown: row += Math.max(1, Math.floor(height / root.rowHeight)); break
                    case Qt.Key_Delete:
                        root.backend.removeGuide()
                        event.accepted = true
                        return
                    case Qt.Key_F2:
                    case Qt.Key_Return:
                    case Qt.Key_Enter:
                        root.backend.editGuides()
                        event.accepted = true
                        return
                    default: return
                    }
                    if (count > 0) {
                        row = Math.max(0, Math.min(count - 1, row))
                        root.backend.pick(row, !!(event.modifiers & Qt.ShiftModifier), !!(event.modifiers & Qt.ControlModifier))
                        positionViewAtIndex(row, ListView.Contain)
                    }
                    event.accepted = true
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 3
            ActionButton {
                symbol: "list-add"
                label: KI18n.i18n("Add new marker")
                enabled: root.state.available
                onClicked: root.backend.addGuide()
            }
            ActionButton {
                symbol: "document-edit"
                label: KI18n.i18n("Edit selected marker")
                enabled: root.state.selected.length > 0
                onClicked: root.backend.editGuides()
            }
            ActionButton {
                symbol: "edit-delete"
                label: KI18n.i18n("Delete selected markers")
                enabled: root.state.selected.length > 0
                onClicked: root.backend.removeGuide()
            }
            ActionButton {
                symbol: "tag"
                label: KI18n.i18n("Default marker category")
                onClicked: defaultCategory.popup()
                Rectangle {
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    anchors.margins: 3
                    width: 6
                    height: width
                    radius: 2
                    color: root.state.defaultColor
                }
                CategoryMenu {
                    id: defaultCategory
                    filter: false
                }
            }
            ActionButton {
                symbol: root.state.locked ? "lock" : "unlock"
                label: KI18n.i18n("Lock Timeline Markers")
                visible: root.state.timeline
                enabled: root.state.canLock
                checkable: true
                checked: root.state.locked
                onClicked: root.backend.toggleLock()
            }
            ActionButton {
                symbol: "view-refresh"
                label: KI18n.i18n("Refresh All Thumbnails")
                visible: root.state.timeline && root.state.thumbs
                enabled: root.state.available
                onClicked: root.backend.rebuildThumbs()
            }
            Item { Layout.fillWidth: true }
            ActionButton {
                symbol: "application-menu"
                label: KI18n.i18n("Marker Settings")
                onClicked: settings.popup()
                EditorMenu {
                    id: settings
                    MenuItem {
                        text: KI18n.i18n("Show Thumbnails")
                        checkable: true
                        checked: root.state.thumbs
                        onTriggered: root.backend.slotShowThumbs(checked)
                    }
                    MenuItem {
                        text: KI18n.i18n("Select Zone For Range Markers")
                        checkable: true
                        checked: root.state.selectZone
                        onTriggered: root.backend.setSelectZone(checked)
                    }
                    MenuSeparator {}
                    MenuItem {
                        text: KI18n.i18n("Import…")
                        enabled: root.state.available && !root.state.all
                        onTriggered: root.backend.importGuides()
                    }
                    MenuItem {
                        text: KI18n.i18n("Export…")
                        enabled: root.state.available && !root.state.all
                        onTriggered: root.backend.saveGuides()
                    }
                    MenuItem {
                        text: KI18n.i18n("Configure Categories")
                        onTriggered: root.backend.configureGuides()
                    }
                }
            }
        }
    }

    component MarkerRow: Item {
        id: entry
        required property int index
        required property string comment
        required property int frame
        required property color markerColor
        required property string clipId
        required property bool hasRange
        required property string markerTime
        required property string rangeDuration
        readonly property bool selected: root.state.selected.includes(index)
        readonly property color ink: selected ? colors.highlightedText : colors.text
        height: root.state.thumbs ? Math.max(root.rowHeight, 52) : root.rowHeight
        Accessible.name: markerTime + " " + comment
        Accessible.role: Accessible.ListItem
        Accessible.selected: selected

        Rectangle {
            anchors.fill: parent
            anchors.margins: 1
            radius: 3
            color: entry.selected ? colors.highlight : (entry.index % 2 || hovered.hovered ? colors.alternateBase : colors.base)
        }

        RowLayout {
            anchors.fill: parent
            anchors.margins: 5
            spacing: 7
            Rectangle {
                Layout.preferredWidth: 3
                Layout.preferredHeight: Math.min(entry.height - 10, 22)
                radius: 1
                color: entry.markerColor
            }
            Image {
                Layout.preferredHeight: 38
                Layout.preferredWidth: Math.min(entry.width * .27, 38 * root.state.dar)
                visible: root.state.thumbs
                fillMode: Image.PreserveAspectFit
                cache: false
                sourceSize: Qt.size(144, 76)
                source: visible && entry.clipId.length
                    ? root.backend.imagePrefix + entry.clipId + "/" + entry.frame + "/" + root.state.revision : ""
            }
            Label {
                text: entry.markerTime
                color: entry.ink
            }
            Label {
                Layout.fillWidth: true
                text: entry.comment
                textFormat: Text.PlainText
                color: entry.ink
                elide: Text.ElideRight
            }
            Label {
                visible: entry.hasRange && entry.width >= 240
                text: entry.rangeDuration
                color: entry.ink
                opacity: .75
            }
        }
        MouseArea {
            anchors.fill: parent
            onClicked: mouse => {
                root.focusList()
                root.backend.pick(entry.index, !!(mouse.modifiers & Qt.ShiftModifier), !!(mouse.modifiers & Qt.ControlModifier))
            }
            onDoubleClicked: root.backend.editRow(entry.index)
        }
        DragHandler {
            enabled: entry.hasRange
            target: null
            onActiveChanged: {
                if (active)
                    root.backend.dragRow(entry.index)
            }
        }
        HoverHandler { id: hovered }
        ToolTip.delay: 650
        ToolTip.visible: hovered.hovered
        ToolTip.text: markerTime + " " + comment + (hasRange ? ", " + rangeDuration : "")
    }
}
