/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */

pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtMultimedia
import org.kde.ki18n

Control {
    id: root
    required property var browser
    readonly property var settings: browser.state
    readonly property var player: browser.preview
    readonly property var playback: player.state
    readonly property var activePane: fileView.item
    readonly property var activeView: activePane?.view
    readonly property bool showSize: settings.details && fileArea.width >= 238
    readonly property bool showDate: settings.details && fileArea.width >= 315
    readonly property bool showType: settings.details && fileArea.width >= 570
    readonly property bool gridMode: settings.viewMode === 0

    padding: 4
    background: Rectangle { color: root.palette.window }
    SystemPalette { id: colors }

    component BrowserButton: ToolButton {
        id: button
        required property string label
        implicitWidth: 27
        implicitHeight: 28
        padding: 2
        icon.width: 16
        icon.height: 16
        display: AbstractButton.IconOnly
        Accessible.name: label
        ToolTip.delay: 500
        ToolTip.visible: hovered
        ToolTip.text: label
    }

    component BrowserScrollBar: ScrollBar {
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        anchors.right: parent.right
        anchors.rightMargin: 2
        policy: ScrollBar.AsNeeded
    }

    function editLocation() {
        locationBox.visible = true
        locationBox.text = browser.location
        locationBox.forceActiveFocus(Qt.ShortcutFocusReason)
        locationBox.selectAll()
    }

    function navigate(path) {
        browser.navigate(path)
        locationBox.visible = false
        activeView?.forceActiveFocus()
    }

    function handleNavigation(view, event, columns, rowHeight) {
        const row = view.currentIndex
        const page = Math.max(1, Math.floor(view.height / Math.max(28, rowHeight))) * columns
        let next = row
        switch (event.key) {
        case Qt.Key_Up: next -= columns; break
        case Qt.Key_Down: next += columns; break
        case Qt.Key_PageUp: next -= page; break
        case Qt.Key_PageDown: next += page; break
        case Qt.Key_Home: next = 0; break
        case Qt.Key_End: next = view.count - 1; break
        case Qt.Key_Left:
        case Qt.Key_Right:
            if (!gridMode) {
                const item = view.currentItem
                if (settings.tree && item?.folder && item.expanded !== (event.key === Qt.Key_Right))
                    browser.toggleExpanded(row)
                event.accepted = true
                return
            }
            next += event.key === Qt.Key_Left ? -1 : 1
            break
        case Qt.Key_Enter:
        case Qt.Key_Return:
            browser.submitName()
            event.accepted = true
            return
        case Qt.Key_A:
            if (event.modifiers & Qt.ControlModifier) {
                browser.selectAll()
                event.accepted = true
            }
            return
        case Qt.Key_Menu:
            browser.showContextMenu(row, view.mapToItem(root, 20, 25))
            event.accepted = true
            return
        default: return
        }
        if (view.count > 0)
            browser.select(Math.max(0, Math.min(view.count - 1, next)), event.modifiers)
        event.accepted = true
    }

    Connections {
        target: root.browser
        function onLocationEditRequested() { root.editLocation() }
        function onLocationChanged() {
            crumbs.contentX = Math.max(0, crumbs.contentWidth - crumbs.width)
            root.activeView?.positionViewAtBeginning()
        }
        function onCurrentRowChanged(row) {
            const view = root.activeView
            if (view) {
                view.currentIndex = row
                if (row >= 0)
                    view.positionViewAtIndex(row, ListView.Contain)
            }
        }
        function onSelectionChanged() {
            if (!fileName.activeFocus)
                fileName.text = root.browser.selectionName
        }
        function onCompletionReady(input, completion, directory) {
            const field = directory ? locationBox : fileName
            if (field.activeFocus && field.text === input) {
                field.text = completion
                if (!directory)
                    root.browser.selectFileName(completion)
            }
        }
    }

    contentItem: ColumnLayout {
        spacing: 3

        Flow {
            Layout.fillWidth: true
            spacing: 2
            BrowserButton {
                label: KI18n.i18n("Up")
                icon.name: "go-up"
                enabled: root.settings.canUp
                onClicked: root.browser.up()
            }
            BrowserButton {
                label: KI18n.i18n("Back")
                icon.name: "go-previous"
                enabled: root.settings.canBack
                onClicked: root.browser.back()
            }
            BrowserButton {
                label: KI18n.i18n("Forward")
                icon.name: "go-next"
                enabled: root.settings.canForward
                onClicked: root.browser.forward()
            }
            BrowserButton {
                label: KI18n.i18n("Zoom Out")
                icon.name: "zoom-out"
                enabled: root.settings.thumbnailSize > 16
                onClicked: root.browser.zoom(-1)
            }
            BrowserButton {
                label: KI18n.i18n("Zoom In")
                icon.name: "zoom-in"
                enabled: root.settings.thumbnailSize < 512
                onClicked: root.browser.zoom(1)
            }
            BrowserButton {
                label: KI18n.i18n("Show Previews")
                icon.name: "view-preview"
                checkable: true
                checked: root.settings.thumbnails
                onClicked: root.browser.setOption("thumbnails", checked)
            }
            BrowserButton {
                label: KI18n.i18n("Show Preview Panel")
                icon.name: "sidebar-expand-right"
                checkable: true
                checked: root.settings.preview
                onClicked: root.browser.setOption("preview", checked)
            }
            BrowserButton {
                label: KI18n.i18n("Import Selection")
                icon.name: "document-open"
                enabled: root.browser.selectionCount > 0
                onClicked: root.browser.importSelection()
            }
            BrowserButton {
                label: KI18n.i18n("View Options")
                icon.name: "application-menu"
                onClicked: optionsMenu.popup()
                EditorMenu {
                    id: optionsMenu
                    MenuItem {
                        text: KI18n.i18n("Import File on Double Click")
                        checkable: true
                        checked: root.settings.doubleClickImport
                        onTriggered: root.browser.setOption("doubleClickImport", checked)
                    }
                    MenuItem {
                        text: KI18n.i18nc("@action:checkbox enable automatic playback", "Autoplay")
                        checkable: true
                        checked: root.settings.autoplay
                        onTriggered: root.browser.setOption("autoplay", checked)
                    }
                    MenuItem {
                        text: KI18n.i18n("Show Hidden Files")
                        checkable: true
                        checked: root.settings.hidden
                        onTriggered: root.browser.setOption("hidden", checked)
                    }
                    MenuSeparator {}
                    MenuItem {
                        text: KI18n.i18n("Import image sequence")
                        checkable: true
                        checked: root.settings.imageSequence
                        onTriggered: root.browser.setOption("imageSequence", checked)
                    }
                    MenuItem {
                        text: KI18n.i18n("Ignore subfolder structure")
                        checkable: true
                        checked: root.settings.flatImport
                        onTriggered: root.browser.setOption("flatImport", checked)
                    }
                    MenuSeparator {}
                    EditorMenu {
                        id: viewMenu
                        title: KI18n.i18n("View Mode")
                        Instantiator {
                            model: [KI18n.i18n("Short View"), KI18n.i18n("Detailed View"), KI18n.i18n("Tree View"), KI18n.i18n("Detailed Tree View")]
                            MenuItem {
                                required property int index
                                required property string modelData
                                text: modelData
                                checkable: true
                                checked: root.settings.viewMode === index
                                onTriggered: root.browser.setViewMode(index)
                            }
                            onObjectAdded: (index, item) => viewMenu.insertItem(index, item)
                            onObjectRemoved: (index, item) => viewMenu.removeItem(item)
                        }
                    }
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 3
            BrowserButton {
                label: KI18n.i18n("Places")
                icon.name: "folder-favorites"
                onClicked: placesMenu.popup()
                EditorMenu {
                    id: placesMenu
                    Instantiator {
                        model: root.browser.places
                        MenuItem {
                            required property var modelData
                            text: modelData.name
                            icon.name: modelData.icon
                            onTriggered: root.browser.openPlace(modelData.row)
                        }
                        onObjectAdded: (index, item) => placesMenu.insertItem(index, item)
                        onObjectRemoved: (index, item) => placesMenu.removeItem(item)
                    }
                }
            }

            Flickable {
                id: crumbs
                Layout.fillWidth: true
                Layout.preferredHeight: 30
                visible: !locationBox.visible
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                contentWidth: breadcrumbRow.width
                contentHeight: height
                onContentWidthChanged: contentX = Math.max(0, contentWidth - width)
                Row {
                    id: breadcrumbRow
                    spacing: 2
                    height: crumbs.height
                    Repeater {
                        model: root.browser.breadcrumbs
                        Button {
                            required property int index
                            required property var modelData
                            text: index === 0 ? modelData.name : "›  " + modelData.name
                            height: breadcrumbRow.height
                            flat: true
                            leftPadding: 4
                            rightPadding: 4
                            onClicked: root.navigate(modelData.path)
                        }
                    }
                }
            }
            TextField {
                id: locationBox
                Layout.fillWidth: true
                visible: false
                placeholderText: KI18n.i18n("Folder path or URL")
                Accessible.name: placeholderText
                onAccepted: root.navigate(text)
                Keys.onEscapePressed: visible = false
                Keys.onTabPressed: root.browser.complete(text, true)
            }
            BrowserButton {
                label: locationBox.visible ? KI18n.i18n("Go to Folder") : KI18n.i18n("Edit Location")
                icon.name: locationBox.visible ? "dialog-ok" : "document-edit"
                onClicked: {
                    if (locationBox.visible)
                        root.navigate(locationBox.text)
                    else
                        root.editLocation()
                }
            }
        }

        SplitView {
            id: split
            readonly property int previewMinimumHeight: root.playback.available ? 124 : 102
            Layout.fillWidth: true
            Layout.fillHeight: true
            orientation: root.width >= 550 || height < 205 ? Qt.Horizontal : Qt.Vertical
            onResizingChanged: {
                if (!resizing && root.settings.preview)
                    root.browser.saveBrowserExtent(orientation === Qt.Horizontal, Math.round(orientation === Qt.Horizontal ? fileArea.width : fileArea.height))
            }

            Item {
                id: fileArea
                SplitView.fillWidth: !root.settings.preview
                SplitView.fillHeight: !root.settings.preview
                SplitView.minimumWidth: 150
                SplitView.minimumHeight: 65
                SplitView.preferredWidth: Math.max(150, Math.min(split.width - 150, root.browser.browserExtent(true) || split.width * .56))
                SplitView.preferredHeight: Math.max(65, Math.min(split.height - split.previewMinimumHeight - 6,
                                                                 root.browser.browserExtent(false) || split.height * .48))

                Rectangle { anchors.fill: parent; color: colors.base }
                ColumnLayout {
                    anchors.fill: parent
                    spacing: 0
                    RowLayout {
                        Layout.fillWidth: true
                        Layout.rightMargin: 20
                        visible: root.settings.details
                        spacing: 0
                        HeaderButton { Layout.fillWidth: true; sortColumn: 0; caption: KI18n.i18n("Name") }
                        HeaderButton { visible: root.showSize; Layout.preferredWidth: 67; sortColumn: 1; caption: KI18n.i18n("Size") }
                        HeaderButton { visible: root.showDate; Layout.preferredWidth: 96; sortColumn: 2; caption: KI18n.i18n("Date") }
                        HeaderButton { visible: root.showType; Layout.preferredWidth: 106; sortColumn: 3; caption: KI18n.i18n("Type") }
                    }
                    Loader {
                        id: fileView
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        sourceComponent: root.gridMode ? iconView : listView
                    }
                }
                Label {
                    anchors.centerIn: parent
                    width: fileArea.width - 16
                    horizontalAlignment: Text.AlignHCenter
                    visible: root.settings.error.length > 0 || root.activeView?.count === 0
                    wrapMode: Text.Wrap
                    text: root.settings.error.length ? root.settings.error : (root.settings.loading ? KI18n.i18n("Loading…") : KI18n.i18n("No matching files"))
                }
            }

            ColumnLayout {
                id: previewArea
                visible: root.settings.preview
                SplitView.minimumWidth: 140
                SplitView.minimumHeight: split.previewMinimumHeight
                SplitView.fillWidth: split.orientation === Qt.Horizontal
                SplitView.fillHeight: split.orientation === Qt.Vertical
                SplitView.preferredWidth: fileArea.SplitView.preferredWidth > 0 ? Math.max(140, split.width - fileArea.SplitView.preferredWidth) : split.width * .44
                SplitView.preferredHeight: Math.max(split.previewMinimumHeight, split.height - fileArea.SplitView.preferredHeight)
                clip: true
                spacing: 2

                Item {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumHeight: 18
                    VideoOutput {
                        anchors.fill: parent
                        visible: root.playback.video
                        fillMode: VideoOutput.PreserveAspectFit
                        Component.onCompleted: root.player.setVideoSink(videoSink)
                    }
                    Image {
                        anchors.fill: parent
                        visible: !root.playback.video && root.playback.hasFile
                        source: visible ? root.browser.imagePrefix + "preview/" + root.player.imageRevision : ""
                        fillMode: Image.PreserveAspectFit
                        sourceSize: Qt.size(Math.max(32, width), Math.max(32, height))
                        cache: false
                    }
                    TapHandler {
                        enabled: root.playback.available
                        onTapped: root.player.togglePlaying()
                    }
                }
                Label {
                    Layout.fillWidth: true
                    elide: Text.ElideRight
                    visible: previewArea.height >= 112 && text.length > 0
                    text: root.playback.error || [root.playback.videoInfo, root.playback.audioInfo, root.playback.date].filter(value => value.length > 0).join(", ")
                    ToolTip.delay: 650
                    ToolTip.visible: infoHover.hovered && truncated
                    ToolTip.text: text
                    HoverHandler { id: infoHover }
                }
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 2
                    BrowserButton {
                        label: root.playback.playing ? KI18n.i18n("Pause") : KI18n.i18n("Play media")
                        icon.name: root.playback.playing ? "media-playback-pause" : "media-playback-start"
                        enabled: root.playback.available
                        onClicked: root.player.togglePlaying()
                    }
                    Slider {
                        id: positionSlider
                        Layout.fillWidth: true
                        to: Math.max(1, root.playback.duration)
                        enabled: root.playback.seekable
                        onMoved: root.player.seek(value)
                        Accessible.name: KI18n.i18n("Preview position")
                        Binding {
                            target: positionSlider
                            property: "value"
                            value: root.player.position
                            when: !positionSlider.pressed
                            restoreMode: Binding.RestoreNone
                        }
                    }
                    BrowserButton {
                        label: root.playback.audio ? KI18n.i18n("Mute audio") : KI18n.i18n("Unmute audio")
                        icon.name: root.playback.audio ? "audio-volume-high" : "audio-volume-muted"
                        onClicked: root.player.toggleAudio()
                    }
                }
                Button {
                    Layout.fillWidth: true
                    enabled: root.browser.selectionCount > 0
                    text: root.browser.folderSelected ? KI18n.i18n("Import Folder")
                        : KI18n.i18np("Import File", "Import %1 Files", Math.max(1, root.browser.selectionCount))
                    onClicked: root.browser.importSelection()
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            TextField {
                id: fileName
                Layout.fillWidth: true
                Layout.minimumWidth: 60
                placeholderText: KI18n.i18n("File name")
                Accessible.name: placeholderText
                onTextEdited: root.browser.selectFileName(text)
                onAccepted: root.browser.submitName()
                Keys.onTabPressed: root.browser.complete(text, false)
            }
            EditorComboBox {
                id: filterBox
                Layout.preferredWidth: Math.min(180, root.width * .47)
                Layout.minimumWidth: 75
                model: root.browser.filters
                editable: true
                Accessible.name: KI18n.i18n("Media type or file pattern")
                onActivated: {
                    filterDelay.stop()
                    root.browser.setFilter(currentIndex, "")
                }
                onEditTextChanged: {
                    if (editText !== currentText)
                        filterDelay.restart()
                }
                onAccepted: {
                    filterDelay.stop()
                    root.browser.setFilter(editText === currentText ? currentIndex : -1, editText)
                }
                Timer {
                    id: filterDelay
                    interval: 300
                    onTriggered: root.browser.setFilter(filterBox.editText === filterBox.currentText ? filterBox.currentIndex : -1, filterBox.editText)
                }
            }
        }


    }

    component HeaderButton: Button {
        required property int sortColumn
        required property string caption
        flat: true
        text: caption + (root.settings.sort === sortColumn ? (root.settings.descending ? " ▾" : " ▴") : "")
        leftPadding: 5
        rightPadding: 2
        implicitHeight: 26
        onClicked: root.browser.setSorting(sortColumn, root.settings.sort === sortColumn && !root.settings.descending)
    }

    Component {
        id: listView
        Item {
            id: listFrame
            readonly property var view: listing
            ListView {
                id: listing
                anchors.fill: parent
                anchors.rightMargin: listScroll.width + 5
                model: root.browser.entries
                clip: true
                currentIndex: -1
                boundsBehavior: Flickable.StopAtBounds
                keyNavigationEnabled: false
                activeFocusOnTab: true
                delegate: FileRow { width: listing.width }
                Keys.onPressed: event => root.handleNavigation(listing, event, 1, listing.currentItem?.height ?? 28)
                ScrollBar.vertical: BrowserScrollBar { id: listScroll; parent: listFrame }
            }
            TapHandler {
                acceptedButtons: Qt.RightButton
                onTapped: point => root.openBlankMenu(listing, listFrame, point.position)
            }
        }
    }

    Component {
        id: iconView
        Item {
            id: gridFrame
            readonly property var view: grid
            GridView {
                id: grid
                anchors.fill: parent
                anchors.rightMargin: gridScroll.width + 5
                model: root.browser.entries
                clip: true
                currentIndex: -1
                boundsBehavior: Flickable.StopAtBounds
                keyNavigationEnabled: false
                activeFocusOnTab: true
                cellWidth: Math.min(width, Math.max(102, root.settings.thumbnailSize + 14))
                cellHeight: Math.max(56, Math.min(root.settings.thumbnailSize, width - 12) + 31)
                delegate: FileRow { width: grid.cellWidth; height: grid.cellHeight; tile: true }
                Keys.onPressed: event => root.handleNavigation(grid, event, Math.max(1, Math.floor(grid.width / grid.cellWidth)), grid.cellHeight)
                ScrollBar.vertical: BrowserScrollBar { id: gridScroll; parent: gridFrame }
            }
            TapHandler {
                acceptedButtons: Qt.RightButton
                onTapped: point => root.openBlankMenu(grid, gridFrame, point.position)
            }
        }
    }

    function openBlankMenu(view, frame, position) {
        const point = frame.mapToItem(view.contentItem, position.x, position.y)
        if (position.x < view.width && view.indexAt(point.x, point.y) < 0)
            browser.showContextMenu(-1, frame.mapToItem(root, position.x, position.y))
    }

    component FileRow: Item {
        id: entry
        required property int index
        required property string entryName
        required property bool folder
        required property string entrySize
        required property string entryDate
        required property string entryType
        required property int depth
        required property bool expanded
        required property bool selected
        required property string imageKey
        required property int revision
        property bool tile: false
        readonly property real iconSize: Math.max(16, Math.min(root.settings.thumbnailSize, width * (tile ? .84 : .38)))

        height: Math.max(28, iconSize + 6)
        Accessible.role: Accessible.ListItem
        Accessible.name: entryName
        Accessible.selected: selected

        Rectangle {
            anchors.fill: parent
            anchors.margins: 1
            radius: 2
            color: entry.selected ? colors.highlight : clickArea.containsMouse ? colors.alternateBase : colors.base
        }
        MouseArea {
            id: clickArea
            anchors.fill: parent
            hoverEnabled: true
            acceptedButtons: Qt.LeftButton | Qt.RightButton
            onClicked: mouse => {
                root.activeView?.forceActiveFocus(Qt.MouseFocusReason)
                if (mouse.button === Qt.RightButton)
                    root.browser.showContextMenu(entry.index, mapToItem(root, mouse.x, mouse.y))
                else
                    root.browser.select(entry.index, mouse.modifiers)
            }
            onDoubleClicked: mouse => {
                if (mouse.button === Qt.LeftButton)
                    root.browser.activate(entry.index)
            }
        }
        DragHandler {
            target: null
            enabled: entry.visible
            onActiveChanged: {
                if (active)
                    root.browser.startDrag(entry.index)
            }
        }

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: entry.tile ? 4 : 4 + Math.min(entry.width * .2, 13 * entry.depth)
            anchors.rightMargin: 3
            visible: !entry.tile
            spacing: 4

            Item {
                visible: root.settings.tree
                Layout.preferredWidth: 16
                Layout.fillHeight: true
                ToolButton {
                    anchors.centerIn: parent
                    visible: entry.folder
                    width: 16
                    height: 22
                    padding: 0
                    icon.name: entry.expanded ? "go-down" : "go-next"
                    icon.width: 12
                    icon.height: 12
                    Accessible.name: entry.expanded ? KI18n.i18n("Collapse folder") : KI18n.i18n("Expand folder")
                    onClicked: root.browser.toggleExpanded(entry.index)
                }
            }

            Image {
                Layout.preferredWidth: entry.iconSize
                Layout.preferredHeight: entry.iconSize
                source: visible ? root.browser.imagePrefix + entry.imageKey + "/" + entry.revision : ""
                sourceSize: Qt.size(entry.iconSize, entry.iconSize)
                fillMode: Image.PreserveAspectFit
                cache: false
            }
            Label {
                Layout.fillWidth: true
                text: entry.entryName
                color: entry.selected ? colors.highlightedText : colors.text
                textFormat: Text.PlainText
                elide: Text.ElideMiddle
            }
            Label {
                visible: root.showSize
                Layout.preferredWidth: 63
                text: entry.entrySize
                color: entry.selected ? colors.highlightedText : colors.text
                elide: Text.ElideRight
            }
            Label {
                visible: root.showDate
                Layout.preferredWidth: 92
                text: entry.entryDate
                color: entry.selected ? colors.highlightedText : colors.text
                elide: Text.ElideRight
            }
            Label {
                visible: root.showType
                Layout.preferredWidth: 102
                text: entry.entryType
                color: entry.selected ? colors.highlightedText : colors.text
                elide: Text.ElideRight
            }
        }
        ColumnLayout {
            anchors.fill: parent
            anchors.margins: 4
            visible: entry.tile
            spacing: 2
            Image {
                Layout.alignment: Qt.AlignHCenter
                Layout.preferredWidth: entry.iconSize
                Layout.preferredHeight: entry.iconSize
                source: visible ? root.browser.imagePrefix + entry.imageKey + "/" + entry.revision : ""
                sourceSize: Qt.size(entry.iconSize, entry.iconSize)
                fillMode: Image.PreserveAspectFit
                cache: false
            }
            Label {
                Layout.fillWidth: true
                text: entry.entryName
                color: entry.selected ? colors.highlightedText : colors.text
                horizontalAlignment: Text.AlignHCenter
                textFormat: Text.PlainText
                elide: Text.ElideMiddle
            }
        }
        ToolTip.delay: 650
        ToolTip.visible: clickArea.containsMouse
        ToolTip.text: [entry.entryName, entry.entryType, entry.entrySize, entry.entryDate].filter(value => value.length > 0).join("\n")
    }
}
