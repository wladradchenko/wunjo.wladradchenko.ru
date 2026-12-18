/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */

pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Control {
    id: root
    required property var library
    readonly property var state: library.state
    property int dropRow: -2
    property point dropPosition
    padding: 4

    background: Rectangle { color: root.palette.window }
    SystemPalette { id: colors }

    function rowAt(position) {
        const point = root.mapToItem(listing, position.x, position.y)
        if (point.x < 0 || point.x >= listing.width || point.y < 0 || point.y >= listing.height)
            return -2
        const contentPoint = listing.mapToItem(listing.contentItem, point.x, point.y)
        return listing.indexAt(contentPoint.x, contentPoint.y)
    }

    function editName(rename) {
        nameDialog.rename = rename
        nameField.text = rename ? state.selectionName : ""
        nameDialog.open()
    }

    function openMenu(row, point) {
        library.select(row)
        listing.forceActiveFocus(Qt.MouseFocusReason)
        actions.popup(point)
    }

    Timer {
        interval: 60
        repeat: true
        running: root.dropRow >= -1 && listing.contentHeight > listing.height
        onTriggered: {
            const point = root.mapToItem(listing, root.dropPosition.x, root.dropPosition.y)
            const direction = point.y < 20 ? -1 : (point.y > listing.height - 20 ? 1 : 0)
            if (direction) {
                const bottom = listing.originY + listing.contentHeight - listing.height
                listing.contentY = Math.max(listing.originY, Math.min(bottom, listing.contentY + direction * 14))
                root.dropRow = root.rowAt(root.dropPosition)
            }
        }
    }

    component LibraryIconButton: ToolButton {
        id: button
        required property string iconName
        property int iconSize: 16
        display: AbstractButton.IconOnly

        contentItem: Item {
            Kirigami.Icon {
                anchors.centerIn: parent
                width: button.iconSize
                height: width
                source: button.iconName
                isMask: true
                color: colors.text
            }
        }
    }

    component LibraryButton: LibraryIconButton {
        required property string label
        implicitWidth: 30
        implicitHeight: 30
        padding: 3
        Accessible.name: label
        ToolTip.delay: 500
        ToolTip.visible: hovered
        ToolTip.text: label
    }

    component LibraryMenuItem: MenuItem {
        icon.color: colors.text
    }

    Connections {
        target: root.library
        function onCurrentRowChanged(row) {
            listing.currentIndex = row
            if (row >= 0)
                listing.positionViewAtIndex(row, ListView.Contain)
        }
        function onDeleteConfirmationRequested(message) {
            confirmText.text = message
            deleteDialog.open()
        }
    }

    contentItem: ColumnLayout {
        spacing: 3

        Rectangle {
            id: fileArea
            Layout.fillWidth: true
            Layout.fillHeight: true
            color: colors.base
            border.color: root.dropRow === -1 ? colors.highlight : colors.mid
            radius: 3

            ListView {
                id: listing
                readonly property var currentEntry: currentItem
                anchors.fill: parent
                anchors.margins: 1
                anchors.rightMargin: verticalScroll.width + 6
                model: root.library.entries
                visible: root.state.available
                currentIndex: -1
                clip: true
                keyNavigationEnabled: false
                activeFocusOnTab: true
                boundsBehavior: Flickable.StopAtBounds
                delegate: LibraryRow { width: listing.width }
                ScrollBar.vertical: ScrollBar {
                    id: verticalScroll
                    parent: fileArea
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    anchors.right: parent.right
                    anchors.margins: 2
                    policy: ScrollBar.AsNeeded
                }
                Keys.onShortcutOverride: function(event) {
                    event.accepted = event.modifiers === Qt.NoModifier
                        && [Qt.Key_Delete, Qt.Key_F2, Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right,
                            Qt.Key_Home, Qt.Key_End, Qt.Key_PageUp, Qt.Key_PageDown, Qt.Key_Menu].includes(event.key)
                }
                Keys.onPressed: function(event) {
                    const row = currentIndex
                    let target = row
                    switch (event.key) {
                    case Qt.Key_Up: target--; break
                    case Qt.Key_Down: target++; break
                    case Qt.Key_Home: target = 0; break
                    case Qt.Key_End: target = count - 1; break
                    case Qt.Key_PageUp: target -= Math.max(1, Math.floor(height / 46)); break
                    case Qt.Key_PageDown: target += Math.max(1, Math.floor(height / 46)); break
                    case Qt.Key_Delete:
                        root.library.requestDelete()
                        event.accepted = true
                        return
                    case Qt.Key_F2:
                        if (root.state.hasSelection)
                            root.editName(true)
                        event.accepted = true
                        return
                    case Qt.Key_Left:
                    case Qt.Key_Right:
                        if (currentEntry?.folder && currentEntry.expanded !== (event.key === Qt.Key_Right))
                            root.library.toggleExpanded(row)
                        else if (event.key === Qt.Key_Left)
                            root.library.selectParent()
                        event.accepted = true
                        return
                    case Qt.Key_Menu:
                        actions.popup(root.mapFromItem(listing, 24, 20))
                        event.accepted = true
                        return
                    default: return
                    }
                    if (count > 0)
                        root.library.select(Math.max(0, Math.min(count - 1, target)))
                    event.accepted = true
                }
            }
            TapHandler {
                acceptedButtons: Qt.LeftButton | Qt.RightButton
                onTapped: (point, button) => {
                    const p = root.mapFromItem(fileArea, point.position.x, point.position.y)
                    if (root.rowAt(p) !== -1)
                        return
                    if (button === Qt.RightButton)
                        root.openMenu(-1, p)
                    else {
                        root.library.select(-1)
                        listing.forceActiveFocus(Qt.MouseFocusReason)
                    }
                }
            }
            Label {
                anchors.centerIn: parent
                width: parent.width - 28
                wrapMode: Text.WordWrap
                horizontalAlignment: Text.AlignHCenter
                color: colors.text
                opacity: .75
                visible: root.state.available && listing.count === 0
                text: KI18n.i18n("Drop media here or add a selection from the timeline.")
            }
        }

        Label {
            Layout.fillWidth: true
            visible: root.state.message.length > 0
            text: root.state.message
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
            color: root.state.warning ? palette.brightText : palette.text
            padding: 5
            background: Rectangle { color: root.state.warning ? "#6a4025" : colors.alternateBase; radius: 3 }
        }
        RowLayout {
            Layout.fillWidth: true
            visible: root.state.progress >= 0
            ProgressBar {
                Layout.fillWidth: true
                from: 0
                to: 100
                value: Math.max(0, root.state.progress)
                Accessible.name: KI18n.i18n("Copying files to Library")
            }
            Label {
                text: KI18n.i18nc("%1 is the percent value", "%1%", Math.max(0, root.state.progress))
            }
        }
        RowLayout {
            Layout.fillWidth: true
            spacing: 2
            LibraryButton {
                label: KI18n.i18n("Add Clip to Project")
                iconName: "wunjo-add-clip"
                enabled: root.state.available && root.state.hasSelection
                onClicked: root.library.addToProject()
            }
            LibraryButton {
                label: KI18n.i18n("Create Library Folder")
                iconName: "folder-new"
                enabled: root.state.available
                onClicked: root.editName(false)
            }
            LibraryButton {
                label: KI18n.i18n("Add Timeline Selection to Library")
                iconName: "bookmark-new"
                enabled: root.state.canSave
                onClicked: root.library.slotAddToLibrary()
            }
            Item { Layout.fillWidth: true }
            LibraryButton {
                label: KI18n.i18n("Delete Clip from Library")
                iconName: "edit-delete"
                enabled: root.state.available && root.state.hasSelection
                onClicked: root.library.requestDelete()
            }
        }
    }

    EditorMenu {
        id: actions
        LibraryMenuItem {
            text: KI18n.i18n("Add Clip to Project")
            icon.name: "wunjo-add-clip"
            enabled: root.state.available && root.state.hasSelection
            onTriggered: root.library.addToProject()
        }
        LibraryMenuItem {
            text: KI18n.i18n("Create Library Folder")
            icon.name: "folder-new"
            enabled: root.state.available
            onTriggered: root.editName(false)
        }
        LibraryMenuItem {
            text: KI18n.i18n("Rename Library Clip")
            icon.name: "document-edit"
            enabled: root.state.available && root.state.hasSelection
            onTriggered: root.editName(true)
        }
        LibraryMenuItem {
            text: KI18n.i18n("Delete Clip from Library")
            icon.name: "edit-delete"
            enabled: root.state.available && root.state.hasSelection
            onTriggered: root.library.requestDelete()
        }
        MenuSeparator {}
        LibraryMenuItem {
            text: KI18n.i18n("Add Timeline Selection to Library")
            icon.name: "bookmark-new"
            enabled: root.state.canSave
            onTriggered: root.library.slotAddToLibrary()
        }
        LibraryMenuItem {
            text: KI18n.i18n("Open Containing Folder")
            icon.name: "folder-open"
            enabled: root.state.available
            onTriggered: root.library.openContainingFolder()
        }
    }

    EditorDialog {
        id: nameDialog
        property bool rename: false
        anchors.centerIn: parent
        width: Math.min(root.width - 12, 345)
        modal: true
        title: rename ? KI18n.i18n("Rename Library Clip") : KI18n.i18nc("@title:window", "Add Folder to Library")
        standardButtons: Dialog.Ok | Dialog.Cancel
        onOpened: {
            nameField.forceActiveFocus()
            nameField.selectAll()
        }
        onAccepted: {
            if (rename)
                root.library.renameItem(nameField.text)
            else
                root.library.createFolder(nameField.text)
        }
        contentItem: TextField {
            id: nameField
            placeholderText: nameDialog.rename ? KI18n.i18n("Enter a new name") : KI18n.i18n("Enter a folder name")
            Accessible.name: placeholderText
            onAccepted: nameDialog.accept()
        }
    }

    EditorDialog {
        id: deleteDialog
        anchors.centerIn: parent
        width: Math.min(root.width - 12, 345)
        modal: true
        title: KI18n.i18n("Delete Clip from Library")
        standardButtons: Dialog.Yes | Dialog.Cancel
        onAccepted: root.library.confirmDelete(true)
        onRejected: root.library.confirmDelete(false)
        contentItem: Label {
            id: confirmText
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
        }
    }

    component LibraryRow: Item {
        id: entry
        required property int index
        required property string entryName
        required property string entryTimestamp
        required property bool folder
        required property int depth
        required property bool expanded
        required property bool selected
        required property string imageKey
        required property int revision

        height: 45
        Accessible.name: entryName
        Accessible.role: Accessible.ListItem
        Accessible.selected: selected

        Rectangle {
            anchors.fill: parent
            anchors.margins: 1
            radius: 3
            border.width: root.dropRow === entry.index ? 1 : 0
            border.color: entry.palette.highlight
            color: entry.selected ? entry.palette.highlight : (entry.index % 2 || rowHover.hovered ? entry.palette.alternateBase : entry.palette.base)
        }
        MouseArea {
            anchors.fill: parent
            acceptedButtons: Qt.LeftButton | Qt.RightButton
            onClicked: mouse => {
                if (mouse.button === Qt.RightButton)
                    root.openMenu(entry.index, mapToItem(root, mouse.x, mouse.y))
                else {
                    root.library.select(entry.index)
                    listing.forceActiveFocus(Qt.MouseFocusReason)
                }
            }
            onDoubleClicked: mouse => {
                if (mouse.button === Qt.LeftButton)
                    root.editName(true)
            }
        }
        HoverHandler { id: rowHover }
        DragHandler {
            target: null
            onActiveChanged: {
                if (active)
                    root.library.startDrag(entry.index)
            }
        }
        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 3 + Math.min(entry.width * .25, entry.depth * 14)
            anchors.rightMargin: 6
            spacing: 4
            Item {
                Layout.preferredWidth: 18
                Layout.fillHeight: true
                LibraryIconButton {
                    anchors.centerIn: parent
                    visible: entry.folder
                    width: 18
                    height: 26
                    padding: 0
                    iconName: entry.expanded ? "go-down" : "go-next"
                    iconSize: 12
                    Accessible.name: entry.expanded ? KI18n.i18n("Collapse folder") : KI18n.i18n("Expand folder")
                    onClicked: root.library.toggleExpanded(entry.index)
                }
            }
            Image {
                Layout.preferredWidth: 64
                Layout.preferredHeight: 37
                source: root.library.imagePrefix + entry.imageKey + "/" + entry.revision
                fillMode: Image.PreserveAspectFit
                sourceSize: Qt.size(128, 74)
                cache: false
            }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 1
                Label {
                    Layout.fillWidth: true
                    text: entry.entryName
                    textFormat: Text.PlainText
                    color: entry.selected ? entry.palette.highlightedText : entry.palette.text
                    font.bold: true
                    elide: Text.ElideMiddle
                }
                Label {
                    Layout.fillWidth: true
                    text: entry.entryTimestamp
                    textFormat: Text.PlainText
                    color: entry.selected ? entry.palette.highlightedText : entry.palette.text
                    opacity: .72
                    elide: Text.ElideRight
                }
            }
        }
        ToolTip.delay: 650
        ToolTip.visible: rowHover.hovered
        ToolTip.text: entry.entryName + (entry.entryTimestamp.length ? "\n" + entry.entryTimestamp : "")
    }
}
