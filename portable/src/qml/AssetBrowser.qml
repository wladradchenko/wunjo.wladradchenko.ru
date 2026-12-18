// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami
import online.wunjo.make as Wunjo

Control {
    id: root
    required property var host
    required property var assets
    required property bool effects
    required property var reviewed
    required property var tenBit
    required property var libraryAction
    required property bool debugMode
    required property bool gridMode
    required property bool showInfo
    required property int infoHeight
    readonly property bool infoFocused: info.activeFocus
    readonly property bool hasGenerator: !effects && host.canGenerate
    readonly property int rowHeight: Math.max(24, Math.ceil(metrics.height))
    property string filter: ""
    property var context: ({})
    padding: 0
    horizontalPadding: 0
    verticalPadding: 0
    background: Rectangle { color: root.palette.window }
    FontMetrics { id: metrics; font: root.font }

    function copyInfo() {
        info.copy()
    }

    function selectRow(row, reveal) {
        if (row < 0 || row >= tree.rows)
            return
        selection.setCurrentIndex(tree.index(row, 0), ItemSelectionModel.ClearAndSelect)
        if (gridMode) {
            grid.currentIndex = row
            if (reveal)
                grid.positionViewAtIndex(row, GridView.Contain)
        } else if (reveal) {
            tree.positionViewAtRow(row, TableView.Contain)
        }
    }

    function refreshSelection() {
        if (search.text && effects)
            tree.expandRecursively()
        tree.forceLayout()
        if (tree.rows === 0) {
            selection.clear()
            return
        }
        if (search.text) {
            const current = tree.currentRow
            selectRow(current >= 0 && !tree.isExpanded(current) ? current : (effects ? 1 : 0), true)
        } else if (tree.currentRow >= 0) {
            selectRow(tree.currentRow, true)
        }
    }

    function setFilter(key) {
        filter = key
        host.setFilterType(key)
        refreshSelection()
    }

    function moveSelection(direction) {
        let row = tree.currentRow + direction
        if (search.activeFocus && effects && row >= 0 && row < tree.rows && tree.isExpanded(row))
            row += direction
        selectRow(row, true)
    }

    function activateCurrent() {
        if (tree.currentRow < 0)
            return
        if (effects && assets.rowCount(selection.currentIndex) > 0) {
            tree.toggleExpanded(tree.currentRow)
            return
        }
        host.activate(selection.currentIndex)
        leaveSearch()
    }

    function reserveNavigation(event) {
        if (event.modifiers === Qt.NoModifier && [Qt.Key_Escape, Qt.Key_Up, Qt.Key_Down, Qt.Key_Return, Qt.Key_Enter].includes(event.key))
            event.accepted = true
    }

    function leaveSearch() {
        search.clear()
        const view = gridMode ? grid : tree
        view.forceActiveFocus()
    }

    ItemSelectionModel {
        id: selection
        model: root.assets
    }

    Connections {
        target: root.host
        function onNotice(text, warning, duration) {
            noticeTimer.stop()
            message.text = text
            message.warning = warning
            if (duration > 0) {
                noticeTimer.interval = duration
                noticeTimer.start()
            }
        }
    }

    Timer {
        id: noticeTimer
        onTriggered: {
            message.text = root.debugMode ? KI18n.i18n("You have enabled unsupported assets") : ""
            message.warning = root.debugMode
        }
    }

    component Hint: ToolTip {
        popupType: Popup.Window
        delay: 550
    }

    component Command: Wunjo.SettingsIconButton {
        id: command
        ToolTip.visible: false
        Hint {
            visible: command.hovered && !command.down && !options.opened
            text: command.label
        }
        width: toolbar.buttonWidth
        height: 26
        padding: 2
        background: Rectangle {
            radius: 4
            color: command.checked ? root.palette.highlight : command.hovered ? root.palette.alternateBase : "transparent"
            opacity: command.checked ? 0.55 : 1
        }
    }

    component FilterButton: Command {
        required property string key
        checked: root.filter === key
        onClicked: root.setFilter(key)
    }

    component AssetMouse: MouseArea {
        id: pointer
        required property int itemRow
        property bool category: false
        property point origin
        property bool dragging: false
        anchors.fill: parent
        acceptedButtons: Qt.LeftButton | Qt.RightButton
        hoverEnabled: true
        preventStealing: true
        onPressed: mouse => {
            dragging = false
            origin = Qt.point(mouse.x, mouse.y)
            const view = root.gridMode ? grid : tree
            view.forceActiveFocus()
            root.selectRow(itemRow, false)
            if (mouse.button === Qt.RightButton && !category) {
                root.context = root.host.contextActions(selection.currentIndex)
                actions.popup()
            }
        }
        onPositionChanged: mouse => {
            if (!pressed || dragging || category || !(pressedButtons & Qt.LeftButton))
                return
            if (Math.abs(mouse.x - origin.x) + Math.abs(mouse.y - origin.y) >= drag.threshold) {
                dragging = true
                root.host.startDrag(selection.currentIndex)
            }
        }
        onClicked: mouse => {
            if (mouse.button === Qt.LeftButton && category)
                tree.toggleExpanded(itemRow)
        }
        onDoubleClicked: mouse => {
            if (mouse.button === Qt.LeftButton && !category)
                root.host.activate(selection.currentIndex)
        }
    }

    Keys.onEscapePressed: root.leaveSearch()

    contentItem: ColumnLayout {
        spacing: 2
        Flow {
            id: toolbar
            Layout.fillWidth: true
            Layout.leftMargin: 2
            Layout.rightMargin: 2
            Layout.preferredHeight: childrenRect.height
            readonly property int buttons: root.hasGenerator ? 10 : 9
            readonly property int buttonWidth: Math.min(28, Math.max(18, Math.floor(width / buttons)))

            FilterButton {
                key: ""
                symbol: "show-all-effects"
                label: root.effects ? KI18n.i18n("Main effects") : KI18n.i18n("Main compositions")
            }
            FilterButton {
                visible: root.effects
                key: "video"
                symbol: "wunjo-show-video"
                label: KI18n.i18n("Show all video effects")
            }
            FilterButton {
                visible: root.effects
                key: "audio"
                symbol: "audio-volume-high"
                label: KI18n.i18n("Show all audio effects")
            }
            FilterButton {
                visible: root.effects
                key: "custom"
                symbol: "wunjo-custom-effect"
                label: KI18n.i18n("Show all custom effects")
            }
            FilterButton {
                visible: !root.effects
                key: "lumas"
                symbol: "pixelate"
                label: KI18n.i18n("Show lumas only")
            }
            FilterButton {
                visible: !root.effects
                key: "transition"
                symbol: "transform-move-horizontal"
                label: KI18n.i18n("Show transitions only")
            }
            FilterButton {
                key: "favorites"
                symbol: "favorite"
                label: KI18n.i18n("Show favorite items")
            }
            Command {
                visible: !root.effects
                checked: root.gridMode
                symbol: "view-list-icons"
                label: KI18n.i18n("Toggle between list and icon view")
                onClicked: {
                    root.gridMode = !root.gridMode
                    root.host.setGridMode(root.gridMode)
                    Qt.callLater(root.refreshSelection)
                }
            }
            Item {
                width: Math.max(0, toolbar.width - toolbar.buttons * toolbar.buttonWidth)
                height: 1
            }
            Command {
                symbol: "folder-open"
                label: root.libraryAction.text
                onClicked: Qt.callLater(root.libraryAction.trigger)
            }
            Command {
                symbol: "view-filter"
                label: KI18n.i18n("Filter")
                checked: root.host.filterEnabled
                onClicked: root.host.filterEnabled = !checked
            }
            Command {
                symbol: "go-down"
                label: KI18n.i18n("Filter")
                onClicked: options.popup(this, 0, height)
            }
            Command {
                symbol: "help-about"
                label: root.effects ? KI18n.i18n("Show/hide description of the effects") : KI18n.i18n("Show/hide description of the compositions")
                checked: root.showInfo
                onClicked: {
                    root.showInfo = !root.showInfo
                    root.host.saveDescription(root.showInfo, root.infoHeight)
                }
            }
            Command {
                visible: root.hasGenerator
                enabled: root.hasGenerator && !root.host.generating
                symbol: "view-refresh"
                label: KI18n.i18n("Generate Previews")
                onClicked: root.host.generatePreviews()
            }
        }

        Wunjo.SettingsField {
            id: search
            Layout.leftMargin: 3
            Layout.rightMargin: 3
            Layout.preferredHeight: root.rowHeight + 2
            verticalAlignment: TextInput.AlignVCenter
            topPadding: 1
            bottomPadding: 1
            background: Rectangle {
                radius: 4
                color: root.palette.alternateBase
                border.color: search.activeFocus ? root.palette.link : root.palette.mid
            }
            placeholderText: KI18n.i18n("Search…")
            rightPadding: clear.visible ? clear.width : 5
            onTextChanged: {
                root.host.setFilterName(text)
                root.refreshSelection()
            }
            Keys.onShortcutOverride: event => root.reserveNavigation(event)
            Keys.onDownPressed: root.moveSelection(1)
            Keys.onUpPressed: root.moveSelection(-1)
            onAccepted: root.activateCurrent()
            Command {
                id: clear
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                visible: search.text.length > 0
                symbol: "dialog-close"
                label: KI18n.i18n("Clear")
                onClicked: search.clear()
            }
        }

        Item {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 32
            id: panes
            Rectangle {
                anchors.fill: parent
                color: root.palette.base
            }

            Item {
                id: browser
                anchors.top: parent.top
                anchors.bottom: handle.top
                width: parent.width
                clip: true

                Keys.onReturnPressed: root.activateCurrent()
                Keys.onEnterPressed: root.activateCurrent()

                TreeView {
                    id: tree
                    Keys.onShortcutOverride: event => root.reserveNavigation(event)
                    visible: !root.gridMode
                    width: parent.width - 10
                    height: parent.height
                    model: root.assets
                    selectionModel: selection
                    pointerNavigationEnabled: false
                    editTriggers: TableView.NoEditTriggers
                    boundsBehavior: Flickable.StopAtBounds
                    columnWidthProvider: column => column === 0 ? width : 0
                    onWidthChanged: forceLayout()
                    ScrollBar.vertical: ScrollBar {
                        parent: browser
                        anchors.right: parent.right
                        height: tree.height
                        width: 9
                        visible: tree.visible && size < 1
                    }

                    delegate: Rectangle {
                        id: entry
                        required property int row
                        required property bool hasChildren
                        required property bool expanded
                        required property bool selected
                        required property var model
                        required property int depth
                        implicitWidth: tree.width
                        implicitHeight: root.rowHeight
                        color: selected ? root.palette.highlight : mouse.containsMouse ? root.palette.alternateBase : "transparent"
                        readonly property color foreground: selected ? root.palette.highlightedText : root.palette.text
                        Accessible.role: Accessible.TreeItem
                        Accessible.name: title.text
                        Accessible.selected: selected
                        Accessible.onPressAction: {
                            root.selectRow(row, true)
                            root.activateCurrent()
                        }
                        Rectangle {
                            visible: entry.depth > 0
                            x: 11
                            width: 1
                            height: parent.height
                            color: entry.foreground
                            opacity: 0.28
                        }
                        Rectangle {
                            visible: entry.depth > 0
                            x: 11
                            width: 10
                            height: 1
                            anchors.verticalCenter: parent.verticalCenter
                            color: entry.foreground
                            opacity: 0.28
                        }
                        Kirigami.Icon {
                            id: symbol
                            anchors.verticalCenter: parent.verticalCenter
                            x: entry.depth > 0 ? 25 : 5
                            width: 14
                            height: 14
                            color: entry.foreground
                            isMask: true
                            source: {
                                if (entry.hasChildren)
                                    return entry.expanded ? "go-down" : "go-next"
                                if (entry.model.favorite)
                                    return "favorite"
                                const type = entry.model.type
                                if (type === Wunjo.AssetListType.Audio || type === Wunjo.AssetListType.CustomAudio ||
                                    type === Wunjo.AssetListType.TemplateAudio || type === Wunjo.AssetListType.TemplateCustomAudio ||
                                    type === Wunjo.AssetListType.AudioComposition || type === Wunjo.AssetListType.AudioTransition)
                                    return "audio-volume-high"
                                if (!root.effects)
                                    return type === Wunjo.AssetListType.LumaTransition ? "pixelate" : "transform-move-horizontal"
                                return type === Wunjo.AssetListType.Custom || type === Wunjo.AssetListType.TemplateCustom
                                    ? "wunjo-custom-effect" : "show-all-effects"
                            }
                        }
                        Label {
                            id: title
                            anchors.left: symbol.right
                            anchors.leftMargin: 5
                            anchors.right: parent.right
                            anchors.rightMargin: 3
                            anchors.verticalCenter: parent.verticalCenter
                            text: entry.model.name ?? ""
                            textFormat: Text.PlainText
                            color: entry.foreground
                            font.bold: !entry.hasChildren && !!entry.model.favorite
                            elide: Text.ElideRight
                            Hint {
                                visible: title.truncated && mouse.containsMouse && !actions.opened
                                text: title.text
                            }
                        }
                        AssetMouse {
                            id: mouse
                            itemRow: entry.row
                            category: entry.hasChildren
                        }
                    }
                }

                GridView {
                    id: grid
                    Keys.onShortcutOverride: event => root.reserveNavigation(event)
                    visible: root.gridMode
                    width: parent.width - 10
                    height: parent.height
                    model: visible ? root.assets : null
                    currentIndex: -1
                    boundsBehavior: Flickable.StopAtBounds
                    cellWidth: Math.floor(width / Math.max(1, Math.floor(width / 92)))
                    cellHeight: Math.ceil((cellWidth - 10) * 9 / 16) + root.rowHeight + 6
                    onCurrentIndexChanged: {
                        if (activeFocus && currentIndex >= 0 && currentIndex !== tree.currentRow)
                            root.selectRow(currentIndex, false)
                    }
                    ScrollBar.vertical: ScrollBar {
                        parent: browser
                        anchors.right: parent.right
                        height: grid.height
                        width: 9
                        visible: grid.visible && size < 1
                    }
                    delegate: Rectangle {
                        id: tile
                        required property int index
                        required property var model
                        width: grid.cellWidth
                        height: grid.cellHeight
                        radius: 3
                        color: GridView.isCurrentItem ? root.palette.highlight : hover.containsMouse ? root.palette.alternateBase : "transparent"

                        AnimatedImage {
                            id: preview
                            anchors.fill: parent
                            anchors.margins: 5
                            anchors.bottomMargin: root.rowHeight
                            fillMode: Image.PreserveAspectFit
                            asynchronous: true
                            // A cached animation can seek to its middle frame before the first hover.
                            cache: true
                            paused: !hover.containsMouse
                            source: root.host.previewUrl(tile.model.identifier, tile.model.type)
                            Connections {
                                target: root.host
                                function onPreviewsReady() {
                                    preview.source = ""
                                    preview.source = Qt.binding(() => root.host.previewUrl(tile.model.identifier, tile.model.type))
                                }
                            }
                            function showStill() {
                                if (paused && frameCount > 1)
                                    currentFrame = Math.floor(frameCount / 2)
                            }
                            onStatusChanged: if (status === Image.Ready) Qt.callLater(showStill)
                            onPausedChanged: if (paused) Qt.callLater(showStill)
                        }
                        Label {
                            anchors.centerIn: preview
                            visible: preview.status === Image.Null || preview.status === Image.Error
                            text: KI18n.i18n("No Preview")
                            color: caption.color
                        }
                        Label {
                            id: caption
                            anchors.bottom: parent.bottom
                            width: parent.width - 8
                            anchors.horizontalCenter: parent.horizontalCenter
                            height: root.rowHeight
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                            text: tile.model.name ?? ""
                            textFormat: Text.PlainText
                            color: tile.GridView.isCurrentItem ? root.palette.highlightedText : root.palette.text
                            font.bold: !!tile.model.favorite
                            elide: Text.ElideMiddle
                            Hint {
                                visible: caption.truncated && hover.containsMouse && !actions.opened
                                text: caption.text
                            }
                        }
                        AssetMouse {
                            id: hover
                            itemRow: tile.index
                        }
                    }
                }

                Label {
                    anchors.centerIn: parent
                    visible: tree.rows === 0
                    width: parent.width - 12
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.Wrap
                    text: KI18n.i18n("No results")
                    opacity: 0.7
                }
            }

            MouseArea {
                id: handle
                anchors.bottom: details.top
                width: parent.width
                visible: root.showInfo
                height: root.showInfo ? 7 : 0
                cursorShape: Qt.SplitVCursor
                property real offset
                onPressed: mouse => offset = mouse.y
                onPositionChanged: mouse => {
                    if (pressed)
                        root.infoHeight = Math.max(40, Math.round(details.height + offset - mouse.y))
                }
                onReleased: root.host.saveDescription(root.showInfo, root.infoHeight)
                Rectangle {
                    width: parent.width
                    height: 1
                    anchors.centerIn: parent
                    color: root.palette.mid
                }
            }

            Flickable {
                id: details
                anchors.bottom: parent.bottom
                width: parent.width
                height: root.showInfo ? Math.max(0, Math.min(panes.height - 40, root.infoHeight || Math.round(panes.height * 0.3))) : 0
                visible: root.showInfo
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                contentHeight: info.implicitHeight
                ScrollBar.vertical: ScrollBar { width: 9 }

                TextEdit {
                    id: info
                    width: details.width - 10
                    padding: 6
                    readOnly: true
                    selectByMouse: true
                    textFormat: TextEdit.RichText
                    color: root.palette.text
                    selectedTextColor: root.palette.highlightedText
                    selectionColor: root.palette.highlight
                    wrapMode: TextEdit.Wrap
                    text: root.showInfo && selection.currentIndex.valid ? root.host.description(selection.currentIndex) : ""
                    onLinkActivated: link => root.host.openLink(link)
                    onTextChanged: details.contentY = 0
                }
            }
        }

        Wunjo.SettingsNotice {
            id: message
            visible: text.length > 0
            text: root.debugMode ? KI18n.i18n("You have enabled unsupported assets") : ""
            warning: root.debugMode
            showIcon: false
        }
    }

    EditorMenu {
        id: options
        popupType: Popup.Window
        MenuItem {
            text: root.reviewed.text
            enabled: root.reviewed.enabled
            checkable: true
            checked: root.reviewed.checked
            onTriggered: {
                Qt.callLater(root.reviewed.trigger)
                checked = Qt.binding(() => root.reviewed.checked)
            }
        }
        MenuItem {
            text: root.tenBit.text
            enabled: root.tenBit.enabled
            checkable: true
            checked: root.tenBit.checked
            onTriggered: {
                Qt.callLater(root.tenBit.trigger)
                checked = Qt.binding(() => root.tenBit.checked)
            }
        }
    }

    EditorMenu {
        id: actions
        popupType: Popup.Window
        MenuItem {
            text: root.context.favorite ? KI18n.i18n("Remove from favorites") : KI18n.i18n("Add to favorites")
            onTriggered: root.host.toggleFavorite()
        }
        MenuItem {
            text: KI18n.i18n("Delete custom effect")
            visible: root.effects
            enabled: !!root.context.custom
            onTriggered: root.host.deleteCustomEffect()
        }
        MenuItem {
            text: KI18n.i18n("Reload custom effect")
            visible: root.effects
            enabled: !!root.context.custom
            onTriggered: root.host.reloadSelectedEffect()
        }
        MenuItem {
            text: KI18n.i18n("Edit Info…")
            visible: root.effects
            enabled: !!root.context.custom
            onTriggered: {
                effectName.text = root.context.name
                comments.text = root.context.comments
                editError.text = ""
                editor.show()
                editor.requestActivate()
                effectName.forceActiveFocus()
            }
        }
        MenuItem {
            text: KI18n.i18n("Export XML…")
            visible: root.effects
            enabled: !!root.context.custom
            onTriggered: {
                exportFile.selectedFile = root.host.suggestedExportFile()
                exportFile.open()
            }
        }
    }

    Dialogs.FileDialog {
        id: exportFile
        title: KI18n.i18n("Export Custom Effect")
        fileMode: Dialogs.FileDialog.SaveFile
        defaultSuffix: "xml"
        nameFilters: [KI18n.i18n("Wunjo Effect definitions") + " (*.xml)", KI18n.i18n("All Files") + " (*)"]
        onAccepted: root.host.exportCustomEffect(selectedFile)
    }

    Window {
        id: editor
        palette: root.palette
        flags: Qt.Dialog | Qt.WindowCloseButtonHint
        modality: Qt.ApplicationModal
        title: KI18n.i18n("Edit Info…")
        color: root.palette.window
        minimumWidth: 360
        minimumHeight: Math.ceil(fields.implicitHeight) + 28
        width: minimumWidth
        height: minimumHeight
        Shortcut { sequence: "Escape"; enabled: editor.visible; onActivated: editor.close() }

        function save() {
            const error = root.host.editCustomAsset(effectName.text, comments.text)
            if (error) {
                editError.text = error
                return
            }
            close()
        }

        ColumnLayout {
            id: fields
            Label {
                id: editError
                visible: text.length > 0
                Layout.fillWidth: true
                wrapMode: Text.Wrap
            }
            anchors.fill: parent
            anchors.margins: 14
            spacing: 6
            Label { text: KI18n.i18n("Name : ") }
            Wunjo.SettingsField {
                id: effectName
                onAccepted: editor.save()
            }
            Label { text: KI18n.i18n("Comments : ") }
            ScrollView {
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.preferredHeight: 100
                TextArea {
                    id: comments
                    wrapMode: TextEdit.Wrap
                    selectByMouse: true
                    rightPadding: 14
                }
            }
            DialogButtonBox {
                Layout.fillWidth: true
                Layout.topMargin: 5
                Button {
                    text: KI18n.i18n("Cancel")
                    DialogButtonBox.buttonRole: DialogButtonBox.RejectRole
                }
                Button {
                    text: KI18n.i18n("OK")
                    highlighted: true
                    DialogButtonBox.buttonRole: DialogButtonBox.AcceptRole
                }
                onAccepted: editor.save()
                onRejected: editor.close()
            }
        }
    }
}
