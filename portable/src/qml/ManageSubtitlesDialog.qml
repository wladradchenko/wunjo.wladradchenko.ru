/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Window {
    id: root
    palette: EditorPalette {}
    required property var backend
    required property int initialPage
    readonly property int filesPage: 0
    readonly property int layersPage: 1
    readonly property int stylesPage: 2
    readonly property int infoPage: 3
    readonly property int globalFile: -1
    readonly property int rowHeight: 34
    readonly property bool compact: width < 800
    readonly property int startWidth: compact ? 104 : 112
    readonly property int endWidth: compact ? 87 : 100
    readonly property int styleWidth: compact ? 94 : 120
    readonly property var files: backend.files
    readonly property var layers: backend.layers
    readonly property var scriptInfo: backend.info
    readonly property var activeFile: files.find(file => file.id === backend.activeFile)
    readonly property var selectedStyle: styles.find(style => style.name === styleName)
    property bool globalStyles: false
    property bool sharedDialogOpen: false
    property int layer: 0
    property var expandedLayers: ({})
    property string styleName: ""
    property var styles: []

    title: KI18n.i18nc("@title:window", "Manage Subtitles")
    flags: Qt.Dialog | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint
    width: 870
    height: 535
    minimumWidth: 650
    minimumHeight: 395
    color: colors.window

    SystemPalette { id: colors }
    Shortcut { sequence: "Escape"; enabled: !root.sharedDialogOpen && !exportDialog.visible && !confirm.visible && !renameDialog.visible && !transferDialog.visible && !errorDialog.visible; onActivated: root.close() }

    Component.onCompleted: reloadStyles()
    onGlobalStylesChanged: reloadStyles()
    Connections {
        target: root.backend
        function onChanged() {
            root.layer = Math.min(root.layer, Math.max(0, root.layers.length - 1))
            root.reloadStyles()
        }
    }

    function editStyle(name) {
        sharedDialogOpen = true
        const edited = backend.editStyle(name, globalStyles)
        sharedDialogOpen = false
        if (edited)
            styleName = edited
    }

    function importFile() {
        sharedDialogOpen = true
        backend.importFile()
        sharedDialogOpen = false
    }

    function reloadStyles() {
        styles = backend.styles(globalStyles)
        if (!styles.some(style => style.name === styleName))
            styleName = styles.length ? styles[0].name : ""
    }

    function selectCollection(id) {
        if (id === globalFile)
            globalStyles = true
        else
            openFile(id)
    }

    function openFile(id) {
        if (id !== backend.activeFile) {
            layer = 0
            expandedLayers = ({})
            backend.selectFile(id)
        }
        globalStyles = false
    }

    function visibleLayerRows() {
        const rows = []
        for (const group of layers) {
            rows.push({ group: group, event: null })
            if (expandedLayers[group.id]) {
                for (const event of group.events)
                    rows.push({ group: group, event: event })
            }
        }
        return rows
    }

    function toggleLayer(id) {
        const next = Object.assign({}, expandedLayers)
        next[id] = !expandedLayers[id]
        expandedLayers = next
    }

    function destinations(kind) {
        const source = kind === "style" && globalStyles ? globalFile : backend.activeFile
        const choices = files.filter(file => file.id !== source)
        if (kind === "style" && !globalStyles)
            choices.push({ id: globalFile, name: KI18n.i18n("Global") })
        return choices
    }

    function canMove(kind, item) {
        return kind === "layer" ? layers.length > 1 : globalStyles || item !== "Default"
    }

    function requestTransfer(kind, item, destination, move) {
        transferDialog.kind = kind
        transferDialog.item = item
        transferDialog.move = move
        transferDialog.choices = destinations(kind)
        destinationField.currentIndex = Math.max(0, transferDialog.choices.findIndex(file => file.id === destination))
        transferDialog.open()
    }

    function showError(message) {
        if (message.length) {
            errorText.text = message
            errorDialog.open()
        }
    }

    function confirmAction(title, message, operation, payload) {
        confirm.title = title
        confirmText.text = message
        confirm.operation = operation
        confirm.payload = payload
        confirm.open()
    }

    component ActionButton: Button {
        id: button
        required property string symbol
        required property string caption
        implicitHeight: root.rowHeight
        leftPadding: 10
        rightPadding: 10
        Accessible.name: caption
        ToolTip.text: caption
        ToolTip.visible: hovered && root.compact
        ToolTip.delay: 550
        contentItem: RowLayout {
            spacing: 6
            Kirigami.Icon {
                Layout.preferredWidth: 16
                Layout.preferredHeight: 16
                Layout.alignment: Qt.AlignHCenter
                source: button.symbol
                color: button.enabled ? colors.buttonText : colors.mid
                isMask: true
            }
            Label {
                visible: !root.compact
                text: button.caption
                color: button.enabled ? colors.buttonText : colors.mid
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignHCenter
            }
        }
    }

    component Cell: Label {
        id: cell
        Layout.fillWidth: true
        elide: Text.ElideRight
        verticalAlignment: Text.AlignVCenter
        textFormat: Text.PlainText
        HoverHandler { id: hover }
        ToolTip.text: text
        ToolTip.visible: cell.truncated && hover.hovered
        ToolTip.delay: 650
    }

    component TableHeader: RowLayout {
        Layout.fillWidth: true
        Layout.preferredHeight: root.rowHeight
        spacing: 10
    }

    component TableList: ListView {
        id: list
        Layout.fillWidth: true
        Layout.fillHeight: true
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        currentIndex: -1
        activeFocusOnTab: true
        keyNavigationEnabled: false
        property int selectedIndex: -1
        onSelectedIndexChanged: currentIndex = selectedIndex
        signal selectRow(int index)
        Keys.onUpPressed: selectAdjacent(-1)
        Keys.onDownPressed: selectAdjacent(1)

        function selectAdjacent(step) {
            if (count) {
                const next = Math.max(0, Math.min(count - 1, currentIndex + step))
                selectRow(next)
                currentIndex = next
                positionViewAtIndex(next, ListView.Contain)
            }
        }

        readonly property int rowWidth: Math.max(0, width - bar.implicitWidth - 4)
        ScrollBar.vertical: ScrollBar { id: bar; policy: ScrollBar.AsNeeded }
    }

    component DataRow: ItemDelegate {
        height: root.rowHeight
        topPadding: 3
        bottomPadding: 3
        leftPadding: 9
        rightPadding: 9
        hoverEnabled: true
    }

    component TransferGrip: Item {
        id: grip
        required property string kind
        required property var item
        Layout.preferredWidth: 21
        Layout.fillHeight: true
        Kirigami.Icon {
            anchors.centerIn: parent
            width: 14
            height: 14
            source: "transform-move"
            opacity: 0.65
            isMask: true
        }
        Item {
            id: dragPoint
            width: 1
            height: 1
            Drag.keys: [grip.kind]
            Drag.source: grip
        }
        DragHandler {
            target: dragPoint
            cursorShape: active ? Qt.ClosedHandCursor : Qt.OpenHandCursor
            onActiveChanged: {
                if (active) {
                    dragPoint.Drag.start()
                } else {
                    dragPoint.Drag.drop()
                    dragPoint.x = 0
                    dragPoint.y = 0
                }
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        TabBar {
            id: tabs
            Layout.fillWidth: true
            currentIndex: Math.max(root.filesPage, Math.min(root.infoPage, root.initialPage))
            UnderlineTabButton { text: KI18n.i18n("Files") }
            UnderlineTabButton { text: KI18n.i18n("Layers and Content") }
            UnderlineTabButton { text: KI18n.i18n("Styles") }
            UnderlineTabButton { text: KI18n.i18n("Info") }
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 12

            Rectangle {
                visible: tabs.currentIndex !== root.filesPage
                Layout.preferredWidth: Math.min(190, Math.round(root.width * 0.23))
                Layout.fillHeight: true
                color: colors.base
                border.color: colors.mid
                radius: 5

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 7
                    spacing: 3
                    Label { text: KI18n.i18n("Subtitle files"); Layout.leftMargin: 8; Layout.topMargin: 4; Layout.bottomMargin: 4 }
                    TableList {
                        id: fileSidebar
                        model: tabs.currentIndex === root.stylesPage
                            ? [...root.files, { id: root.globalFile, name: KI18n.i18n("Global") }] : root.files
                        selectedIndex: model.findIndex(file => file.id === (tabs.currentIndex === root.stylesPage && root.globalStyles
                            ? root.globalFile : root.backend.activeFile))
                        onSelectRow: index => root.selectCollection(model[index].id)
                        delegate: DataRow {
                            id: sidebarRow
                            required property var modelData
                            width: fileSidebar.rowWidth
                            text: modelData.name
                            font.bold: modelData.id === root.globalFile
                            highlighted: dropTarget.containsDrag || (tabs.currentIndex === root.stylesPage && root.globalStyles
                                ? modelData.id === root.globalFile : modelData.id === root.backend.activeFile)
                            onClicked: root.selectCollection(modelData.id)
                            DropArea {
                                id: dropTarget
                                anchors.fill: parent
                                keys: tabs.currentIndex === root.layersPage ? ["layer"] : (tabs.currentIndex === root.stylesPage ? ["style"] : [])
                                onEntered: drag => {
                                    const source = drag.source as TransferGrip
                                    drag.accepted = source !== null && root.destinations(source.kind).some(file => file.id === sidebarRow.modelData.id)
                                }
                                onDropped: drop => {
                                    const source = drop.source as TransferGrip
                                    dropMenu.kind = source.kind
                                    dropMenu.item = source.item
                                    dropMenu.destination = sidebarRow.modelData.id
                                    dropMenu.popup()
                                    drop.accept()
                                }
                            }
                        }
                    }
                }
            }

            Rectangle {
                Layout.fillWidth: true
                Layout.fillHeight: true
                color: colors.base
                border.color: colors.mid
                radius: 5

                StackLayout {
                    anchors.fill: parent
                    anchors.margins: 8
                    currentIndex: tabs.currentIndex

                    ColumnLayout {
                        spacing: 3
                        TableHeader {
                            Layout.leftMargin: 9
                            Layout.rightMargin: 9
                            Cell { Layout.fillWidth: false; Layout.preferredWidth: Math.max(150, root.width * 0.28); text: KI18n.i18n("Name") }
                            Cell { text: KI18n.i18n("Path") }
                        }
                        TableList {
                            id: fileTable
                            model: root.files
                            selectedIndex: model.findIndex(file => file.id === root.backend.activeFile)
                            onSelectRow: index => root.openFile(model[index].id)
                            Keys.onPressed: event => {
                                if (event.key === Qt.Key_F2 && root.activeFile) {
                                    renameDialog.openFor(root.activeFile)
                                    event.accepted = true
                                }
                            }
                            delegate: DataRow {
                                id: fileRow
                                required property var modelData
                                width: fileTable.rowWidth
                                highlighted: modelData.id === root.backend.activeFile
                                Accessible.name: modelData.name
                                onClicked: root.openFile(modelData.id)
                                onDoubleClicked: renameDialog.openFor(modelData)
                                contentItem: RowLayout {
                                    spacing: 10
                                    Cell { Layout.fillWidth: false; Layout.preferredWidth: Math.max(150, root.width * 0.28); text: fileRow.modelData.name }
                                    Cell { text: fileRow.modelData.path }
                                }
                                ToolTip.text: modelData.path
                                ToolTip.visible: hovered
                                ToolTip.delay: 650
                            }
                        }
                    }

                    ColumnLayout {
                        spacing: 3
                        TableHeader {
                            Layout.leftMargin: 9
                            Cell { Layout.fillWidth: false; Layout.preferredWidth: root.startWidth; text: KI18n.i18n("Start") }
                            Cell { Layout.fillWidth: false; Layout.preferredWidth: root.endWidth; text: KI18n.i18n("End") }
                            Cell { Layout.fillWidth: false; Layout.preferredWidth: root.styleWidth; text: KI18n.i18n("Style") }
                            Cell { text: KI18n.i18n("Text") }
                        }
                        TableList {
                            id: layerTable
                            model: root.visibleLayerRows()
                            selectedIndex: model.findIndex(row => !row.event && row.group.id === root.layer)
                            onSelectRow: index => root.layer = model[index].group.id
                            Keys.onRightPressed: { if (!root.expandedLayers[root.layer]) root.toggleLayer(root.layer) }
                            Keys.onLeftPressed: { if (root.expandedLayers[root.layer]) root.toggleLayer(root.layer) }
                            delegate: DataRow {
                                id: layerRow
                                required property int index
                                required property var modelData
                                readonly property var group: modelData.group
                                readonly property var event: modelData.event
                                width: layerTable.rowWidth
                                highlighted: event ? index === layerTable.currentIndex : group.id === root.layer
                                Accessible.name: event ? event.text : group.name
                                onClicked: {
                                    root.layer = group.id
                                    layerTable.currentIndex = index
                                    if (!event)
                                        root.toggleLayer(group.id)
                                }
                                contentItem: RowLayout {
                                    spacing: 10
                                    Item {
                                        Layout.preferredWidth: root.startWidth
                                        Layout.fillHeight: true
                                        Kirigami.Icon {
                                            anchors.verticalCenter: parent.verticalCenter
                                            visible: !layerRow.event
                                            source: root.expandedLayers[layerRow.group.id] ? "go-down" : "go-next"
                                            width: 14
                                            height: 14
                                            isMask: true
                                        }
                                        Label {
                                            x: 22
                                            width: parent.width - x
                                            anchors.verticalCenter: parent.verticalCenter
                                            text: layerRow.event ? layerRow.event.start : layerRow.group.name
                                            font.bold: !layerRow.event
                                            elide: Text.ElideRight
                                        }
                                    }
                                    Cell { Layout.fillWidth: false; Layout.preferredWidth: root.endWidth; text: layerRow.event ? layerRow.event.end : layerRow.group.count }
                                    Item {
                                        Layout.preferredWidth: root.styleWidth
                                        Layout.fillHeight: true
                                        EditorComboBox {
                                            anchors.fill: parent
                                            model: root.backend.localStyleNames
                                            currentIndex: model.indexOf(layerRow.group.style)
                                            visible: !layerRow.event
                                            Accessible.name: KI18n.i18n("Layer default style")
                                            onActivated: index => {
                                                const layer = layerRow.group.id
                                                const style = model[index]
                                                Qt.callLater(() => root.backend.setLayerStyle(layer, style))
                                            }
                                        }
                                        Label {
                                            anchors.fill: parent
                                            verticalAlignment: Text.AlignVCenter
                                            visible: !!layerRow.event
                                            text: layerRow.event ? layerRow.event.style : ""
                                            elide: Text.ElideRight
                                        }
                                    }
                                    Cell { text: layerRow.event ? layerRow.event.text : ""; maximumLineCount: 1 }
                                    TransferGrip { visible: !layerRow.event && root.files.length > 1; kind: "layer"; item: layerRow.group.id }
                                }
                                ToolTip.text: event ? event.text : ""
                                ToolTip.visible: hovered && !!event
                                ToolTip.delay: 650
                            }
                        }
                    }

                    RowLayout {
                        spacing: 12
                        TableList {
                            id: styleTable
                            Layout.preferredWidth: 275
                            model: root.styles
                            selectedIndex: model.findIndex(style => style.name === root.styleName)
                            onSelectRow: index => root.styleName = model[index].name
                            delegate: DataRow {
                                id: styleRow
                                required property var modelData
                                width: styleTable.rowWidth
                                highlighted: modelData.name === root.styleName
                                Accessible.name: modelData.name
                                onClicked: root.styleName = modelData.name
                                onDoubleClicked: root.editStyle(modelData.name)
                                contentItem: RowLayout {
                                    spacing: 8
                                    Cell { text: styleRow.modelData.name; font.bold: true }
                                    Cell { text: styleRow.modelData.font; Layout.preferredWidth: 100; visible: !root.compact }
                                    Label { text: styleRow.modelData.size }
                                    TransferGrip { kind: "style"; item: styleRow.modelData.name; visible: root.destinations("style").length > 0 }
                                }
                            }
                        }
                        Rectangle { Layout.fillHeight: true; implicitWidth: 1; color: colors.mid }
                        TableList {
                            id: styleDetails
                            Layout.preferredWidth: 245
                            model: root.selectedStyle ? root.backend.styleProperties(root.selectedStyle.name, root.globalStyles) : []
                            delegate: Item {
                                id: propertyRow
                                required property var modelData
                                width: styleDetails.rowWidth
                                height: root.rowHeight - 4
                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 4
                                    anchors.rightMargin: 6
                                    spacing: 7
                                    Cell { text: propertyRow.modelData.name }
                                    Rectangle {
                                        visible: propertyRow.modelData.swatch
                                        Layout.preferredWidth: 15
                                        Layout.preferredHeight: 13
                                        color: visible ? propertyRow.modelData.value : "transparent"
                                        border.color: colors.mid
                                        radius: 2
                                    }
                                    Label { text: String(propertyRow.modelData.value) }
                                }
                            }
                        }
                    }

                    ColumnLayout {
                        spacing: 3
                        TableHeader {
                            Layout.leftMargin: 9
                            Cell { Layout.fillWidth: false; Layout.preferredWidth: Math.min(240, root.width * 0.28); text: KI18n.i18n("Key") }
                            Cell { text: KI18n.i18n("Value") }
                        }
                        TableList {
                            id: infoTable
                            model: root.scriptInfo
                            delegate: DataRow {
                                id: infoRow
                                required property var modelData
                                width: infoTable.rowWidth
                                contentItem: RowLayout {
                                    spacing: 10
                                    Cell { Layout.fillWidth: false; Layout.preferredWidth: Math.min(240, root.width * 0.28); text: infoRow.modelData.name }
                                    Cell { text: infoRow.modelData.value }
                                }
                            }
                        }
                    }
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 5
            ActionButton {
                caption: tabs.currentIndex === root.filesPage ? KI18n.i18n("New File")
                    : (tabs.currentIndex === root.layersPage ? KI18n.i18n("New Layer") : KI18n.i18n("New Style"))
                symbol: "document-new"
                visible: tabs.currentIndex !== root.infoPage
                enabled: tabs.currentIndex !== root.layersPage || root.layers.length < 51
                onClicked: {
                    switch (tabs.currentIndex) {
                    case root.filesPage: root.backend.createFile(); break
                    case root.layersPage: root.layer = root.backend.createLayer(); break
                    case root.stylesPage: root.editStyle(""); break
                    }
                }
            }
            ActionButton {
                caption: tabs.currentIndex === root.filesPage ? KI18n.i18n("Rename") : KI18n.i18n("Edit")
                symbol: "document-edit"
                visible: tabs.currentIndex === root.filesPage || tabs.currentIndex === root.stylesPage
                enabled: tabs.currentIndex === root.filesPage ? !!root.activeFile : !!root.selectedStyle
                onClicked: {
                    if (tabs.currentIndex === root.filesPage)
                        renameDialog.openFor(root.activeFile)
                    else
                        root.editStyle(root.styleName)
                }
            }
            ActionButton {
                caption: KI18n.i18n("Duplicate")
                symbol: "edit-copy"
                visible: tabs.currentIndex !== root.infoPage
                enabled: tabs.currentIndex === root.stylesPage ? !!root.selectedStyle
                    : (tabs.currentIndex === root.layersPage ? root.layers.length < 51 : !!root.activeFile)
                onClicked: {
                    switch (tabs.currentIndex) {
                    case root.filesPage: root.backend.createFile(root.activeFile.id); break
                    case root.layersPage: root.layer = root.backend.createLayer(root.layer); break
                    case root.stylesPage: root.styleName = root.backend.duplicateStyle(root.styleName, root.globalStyles) || root.styleName; break
                    }
                }
            }
            ActionButton {
                caption: KI18n.i18n("Delete")
                symbol: "edit-delete"
                visible: tabs.currentIndex !== root.infoPage
                enabled: tabs.currentIndex === root.filesPage ? root.files.length > 1 : tabs.currentIndex === root.layersPage
                    ? root.layers.length > 1 : !!root.selectedStyle && root.canMove("style", root.styleName)
                onClicked: {
                    switch (tabs.currentIndex) {
                    case root.filesPage: {
                        const file = root.activeFile
                        root.confirmAction(KI18n.i18n("Delete file"), KI18n.i18n("Delete all entries in %1 and remove the subtitle file?\n%2", file.name, file.path),
                            "file", file.id)
                        break
                    }
                    case root.layersPage: {
                        const layer = root.layer
                        root.confirmAction(KI18n.i18n("Delete layer"), KI18n.i18n("This will delete all events in layer %1.", layer),
                            "layer", layer)
                        break
                    }
                    case root.stylesPage: {
                        const name = root.styleName
                        const global = root.globalStyles
                        const message = global ? KI18n.i18n("Delete the style %1 and all its properties?", name)
                            : KI18n.i18n("Delete the style %1? Subtitles using it will switch to Default.", name)
                        root.confirmAction(KI18n.i18n("Delete style"), message, "style", { name: name, global: global })
                        break
                    }
                    }
                }
            }
            ActionButton {
                id: transferButton
                caption: KI18n.i18n("Transfer")
                symbol: "go-next"
                visible: tabs.currentIndex === root.layersPage || tabs.currentIndex === root.stylesPage
                enabled: tabs.currentIndex === root.layersPage ? root.files.length > 1 : !!root.selectedStyle && root.destinations("style").length > 0
                onClicked: {
                    dropMenu.kind = tabs.currentIndex === root.layersPage ? "layer" : "style"
                    dropMenu.item = dropMenu.kind === "layer" ? root.layer : root.styleName
                    dropMenu.destination = null
                    dropMenu.popup(transferButton, 0, 0)
                }
            }
            ActionButton { caption: KI18n.i18nc("@action:inmenu", "Import Subtitle"); symbol: "document-import"; visible: tabs.currentIndex === root.filesPage; onClicked: root.importFile() }
            ActionButton { caption: KI18n.i18nc("@action:inmenu", "Export Subtitle"); symbol: "document-export"; visible: tabs.currentIndex === root.filesPage; onClicked: exportDialog.open() }
            Item { Layout.fillWidth: true }
            Button { text: KI18n.i18n("Close"); implicitHeight: root.rowHeight; onClicked: root.close() }
        }
    }

    EditorMenu {
        id: dropMenu
        property string kind: "layer"
        property var item: 0
        property var destination: null
        MenuItem { text: KI18n.i18n("Copy To…"); onTriggered: root.requestTransfer(dropMenu.kind, dropMenu.item, dropMenu.destination, false) }
        MenuItem {
            text: KI18n.i18n("Move To…")
            enabled: root.canMove(dropMenu.kind, dropMenu.item)
            onTriggered: root.requestTransfer(dropMenu.kind, dropMenu.item, dropMenu.destination, true)
        }
    }

    EditorDialog {
        id: renameDialog
        property int fileId: -1
        title: KI18n.i18n("Rename subtitle file")
        anchors.centerIn: Overlay.overlay
        width: 390
        modal: true
        standardButtons: Dialog.Ok | Dialog.Cancel
        function openFor(file) {
            fileId = file.id
            newName.text = file.name
            open()
            newName.forceActiveFocus()
            newName.selectAll()
        }
        onAccepted: root.backend.renameFile(fileId, newName.text)
        contentItem: TextField {
            id: newName
            implicitHeight: root.rowHeight
            Accessible.name: KI18n.i18n("Name")
            selectByMouse: true
            onAccepted: renameDialog.accept()
        }
    }

    EditorDialog {
        id: transferDialog
        property string kind: "layer"
        property var item: 0
        property bool move: false
        property var choices: []
        title: kind === "layer" ? (move ? KI18n.i18n("Move Layer") : KI18n.i18n("Copy Layer"))
            : (move ? KI18n.i18n("Move Style") : KI18n.i18n("Copy Style"))
        anchors.centerIn: Overlay.overlay
        width: 390
        modal: true
        standardButtons: Dialog.Ok | Dialog.Cancel
        onAccepted: {
            const id = destinationField.currentValue
            root.showError(kind === "layer" ? root.backend.transferLayer(item, id, move)
                : root.backend.transferStyle(item, root.globalStyles, id, move))
        }
        contentItem: ColumnLayout {
            Label { text: KI18n.i18n("Destination") }
            EditorComboBox {
                id: destinationField
                Layout.fillWidth: true
                implicitHeight: root.rowHeight
                model: transferDialog.choices
                textRole: "name"
                valueRole: "id"
                Accessible.name: KI18n.i18n("Destination")
            }
        }
    }

    EditorDialog {
        id: confirm
        property string operation
        property var payload
        anchors.centerIn: Overlay.overlay
        width: 420
        modal: true
        standardButtons: Dialog.Yes | Dialog.Cancel
        onAccepted: {
            switch (operation) {
            case "file": root.backend.deleteFile(payload); break
            case "layer": root.backend.deleteLayer(payload); break
            case "style": root.backend.deleteStyle(payload.name, payload.global); break
            case "export": root.showError(root.backend.exportFile(payload, false)); break
            }
        }
        contentItem: Label { id: confirmText; textFormat: Text.PlainText; wrapMode: Text.Wrap }
    }

    EditorDialog {
        id: errorDialog
        title: KI18n.i18n("Manage Subtitles")
        anchors.centerIn: Overlay.overlay
        width: 420
        modal: true
        standardButtons: Dialog.Ok
        contentItem: Label { id: errorText; textFormat: Text.PlainText; wrapMode: Text.Wrap }
    }

    Dialogs.FileDialog {
        id: exportDialog
        title: KI18n.i18n("Export subtitle file")
        fileMode: Dialogs.FileDialog.SaveFile
        currentFolder: root.backend.exportFolder
        nameFilters: [KI18n.i18n("Sub Station Alpha v4.00+ File (*.ass)"), KI18n.i18n("SubRip Subtitle File (*.srt)")]
        defaultSuffix: selectedNameFilter.index === 1 ? "srt" : "ass"
        onAccepted: {
            const file = selectedFile
            const ass = !String(file).toLowerCase().endsWith(".srt")
            if (!ass && root.layers.length > 1) {
                root.confirmAction(KI18n.i18n("Export subtitle file"),
                    KI18n.i18n("SRT does not store layer information. Subtitles that share a start time may overlap. Export as SRT?"), "export", file)
            } else {
                root.showError(root.backend.exportFile(file, ass))
            }
        }
    }
}
