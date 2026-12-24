// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import org.kde.ki18n
import org.kde.kirigami as Kirigami

ColumnLayout {
    id: root
    required property var workspace
    required property bool grid
    required property real thumbnailHeight
    signal toggleView()
    property var selectedIds: []
    property int anchor: -1
    onWorkspaceChanged: resetSelection()
    function resetSelection() {
        selectedIds = []
        anchor = -1
    }
    function selectionFor(id: string): list<string> {
        return selectedIds.includes(id) ? selectedIds : [id]
    }
    function choose(index: int, id: string, modifiers: int) {
        if (modifiers & Qt.ShiftModifier && anchor >= 0) {
            selectedIds = workspace.sources.slice(Math.min(index, anchor), Math.max(index, anchor)+1).map(s => s.id)
        } else if (modifiers & (Qt.ControlModifier | Qt.MetaModifier)) {
            const active = workspace?.scene?.id
            const previous = !selectedIds.length && active ? [active] : selectedIds
            selectedIds = previous.includes(id) ? previous.filter(key => key !== id) : previous.concat(id)
            anchor = index
        } else {
            selectedIds = []
            anchor = index
            workspace.show(id)
        }
    }
    spacing: 4
    readonly property bool busy: workspace?.busy ?? false
    Dialogs.FileDialog {
        id: picker
        title: KI18n.i18n("Import 3D scenes")
        fileMode: Dialogs.FileDialog.OpenFiles
        nameFilters: root.workspace?.filters ?? []
        onAccepted: root.workspace.importFiles(selectedFiles)
    }
    Dialogs.FolderDialog {
        id: exportSource
        property string sceneId
        title: KI18n.i18n("Export 3D source")
        onAccepted: root.workspace.exportScene(sceneId, selectedFolder, true)
    }
    Dialogs.MessageDialog {
        id: confirmRemoval
        property string sceneId
        title: KI18n.i18n("Remove from project")
        text: KI18n.i18n("Delete this scene and its source from the project? Rendered videos will be kept.")
        buttons: Dialogs.MessageDialog.Yes | Dialogs.MessageDialog.Cancel
        onAccepted: root.workspace.remove(sceneId)
    }
    EditorMenu {
        id: options
        objectName: "sceneOptions"
        property string sceneId
        property bool builtin
        MenuItem {
            text: KI18n.i18n("Mention in Chat")
            icon.name: "edit-link"
            onTriggered: root.workspace.scenesMentioned(root.selectionFor(options.sceneId))
        }
        MenuItem {
            visible: options.builtin
            height: visible ? implicitHeight : 0
            text: KI18n.i18n("Duplicate")
            icon.name: "edit-copy"
            onTriggered: root.workspace.duplicate(options.sceneId)
        }
        MenuItem {
            visible: options.builtin
            height: visible ? implicitHeight : 0
            text: KI18n.i18n("Export 3D source")
            icon.name: "document-export"
            onTriggered: {
                exportSource.sceneId = options.sceneId
                exportSource.open()
            }
        }
        MenuItem {
            visible: options.builtin
            height: visible ? implicitHeight : 0
            text: KI18n.i18n("Remove from project")
            icon.name: "edit-delete"
            onTriggered: {
                confirmRemoval.sceneId = options.sceneId
                confirmRemoval.open()
            }
        }
    }
    RowLayout {
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        Layout.margins: 5
        spacing: 4
        SettingsActionButton {
            id: importButton
            objectName: "import3d"
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            icon.name: "list-add"
            TextMetrics { id: importLabel; font: importButton.font; text: KI18n.i18n("Import 3D scenes…") }
            text: width < importLabel.advanceWidth + icon.width + spacing + horizontalPadding * 2
                ? KI18n.i18n("Import…") : importLabel.text
            display: width < 110 ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
            ToolTip.visible: hovered && text !== importLabel.text
            ToolTip.text: importLabel.text
            enabled: !root.busy
            onClicked: picker.open()
        }
        SettingsIconButton {
            objectName: "sceneViewMode"
            symbol: root.grid ? "view-list-tree" : "view-list-icons"
            label: root.grid ? KI18n.i18n("List View") : KI18n.i18n("Icon View")
            onClicked: root.toggleView()
        }
    }
    Label {
        visible: !!root.workspace?.message && !files.count
        Layout.fillWidth: true
        Layout.margins: 6
        wrapMode: Text.Wrap
        textFormat: Text.PlainText
        text: root.workspace?.message ?? ""
    }
    BinGrid {
        id: files
        objectName: "sceneSources"
        onCountChanged: root.resetSelection()
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumWidth: 0
        Layout.minimumHeight: 0
        tiles: root.grid
        thumbnailHeight: root.thumbnailHeight
        model: root.workspace?.sources ?? []
        ScrollBar.vertical: ScrollBar {}
        delegate: ItemDelegate {
            id: row
            required property var modelData
            required property int index
            width: files.cellWidth
            height: files.cellHeight
            padding: root.grid ? 4 : 8
            topInset: 0
            bottomInset: 0
            enabled: !root.busy
            highlighted: root.selectedIds.length ? root.selectedIds.includes(modelData.id) : root.workspace?.scene.id === modelData.id
            Accessible.name: modelData.name
            ToolTip.visible: hovered && !removeButton.hovered
            ToolTip.delay: 550
            ToolTip.text: modelData.path || modelData.name
            TapHandler {
                acceptedButtons: Qt.RightButton
                onTapped: point => {
                    options.builtin = !!row.modelData.builtin
                    options.sceneId = row.modelData.id
                    options.popup(row, point.position.x, point.position.y)
                }
            }
            property int modifiers: 0
            PointHandler { onActiveChanged: if (active) row.modifiers = point.modifiers }
            onClicked: {
                root.choose(index, modelData.id, modifiers)
                modifiers = 0
            }
            DragHandler {
                target: null
                onActiveChanged: row.Drag.active = active
            }
            Drag.dragType: Drag.Automatic
            Drag.supportedActions: Qt.CopyAction
            Drag.mimeData: ({"text/wunjo-scene3d": root.selectionFor(modelData.id).join(";")})
            background: Rectangle {
                anchors.fill: parent
                anchors.margins: root.grid ? 2 : 0
                radius: root.grid ? 6 : 0
                color: root.grid ? Qt.alpha(row.palette.link, row.highlighted ? 0.15 : row.hovered ? 0.065 : 0)
                    : row.highlighted ? row.palette.highlight : row.index % 2 === 0 ? row.palette.window : row.palette.alternateBase
            }
            contentItem: Item {
                id: contents
                readonly property color ink: row.highlighted ? (root.grid ? row.palette.link : row.palette.highlightedText) : row.palette.text
                Item {
                    id: iconBox
                    width: root.grid ? parent.width : 22
                    height: root.grid ? files.tileImageHeight : parent.height
                    Rectangle {
                        anchors.fill: parent
                        visible: root.grid
                        radius: 5
                        color: row.palette.base
                    }
                    Kirigami.Icon {
                        anchors.centerIn: parent
                        source: "scene-3d"
                        isMask: true
                        color: contents.ink
                        width: Math.min(parent.height, root.grid ? Math.max(0, parent.width - 28) : parent.width)
                        height: width
                    }
                }
                Column {
                    x: root.grid ? 0 : iconBox.width + 8
                    y: root.grid ? iconBox.height + 2 : Math.round((parent.height - height) / 2)
                    width: Math.max(0, parent.width - x - (root.grid ? 0 : removeButton.width + 4))
                    spacing: 1
                    Label {
                        width: parent.width
                        text: row.modelData.name
                        textFormat: Text.PlainText
                        color: contents.ink
                        font.weight: root.grid ? Font.Normal : Font.DemiBold
                        font.pixelSize: root.grid ? 13 : 14
                        maximumLineCount: root.grid ? 2 : 1
                        wrapMode: root.grid ? Text.Wrap : Text.NoWrap
                        elide: Text.ElideMiddle
                    }
                    Label {
                        width: parent.width
                        visible: !root.grid
                        text: {
                            if (!(row.modelData.frames > 0)) return row.modelData.format
                            return width < 140 ? KI18n.i18n("%1, %2 fr.", row.modelData.format, row.modelData.frames)
                                               : KI18n.i18n("%1, %2 frames", row.modelData.format, row.modelData.frames)
                        }
                        color: contents.ink
                        font.pixelSize: 13
                        elide: Text.ElideRight
                        opacity: row.highlighted ? 1 : 0.75
                    }
                }
                SettingsIconButton {
                    id: removeButton
                    objectName: "removeScene"
                    anchors.right: parent.right
                    palette.windowText: root.grid ? row.palette.windowText : contents.ink
                    y: root.grid ? 0 : Math.round((parent.height - height) / 2)
                    width: root.grid ? 21 : 26
                    height: width
                    symbolSize: root.grid ? 14 : 16
                    visible: !root.grid || row.hovered || row.visualFocus || hovered || visualFocus
                    symbol: "edit-delete"
                    label: row.modelData.builtin ? KI18n.i18n("Remove from project")
                                                 : KI18n.i18n("Remove from project, keep files on disk")
                    onClicked: {
                        if (row.modelData.builtin) {
                            confirmRemoval.sceneId = row.modelData.id
                            confirmRemoval.open()
                        } else {
                            root.workspace.remove(row.modelData.id)
                        }
                    }
                }
            }
        }
        Label {
            anchors.fill: parent
            anchors.margins: 12
            visible: !files.count
            text: KI18n.i18n("Drop a GLB or a scene supported by an installed plugin here.")
            wrapMode: Text.Wrap
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
            opacity: 0.8
        }
        DropArea {
            anchors.fill: parent
            enabled: !root.busy
            onEntered: drag => { drag.accepted = drag.hasUrls }
            onDropped: drop => {
                root.workspace.importFiles(drop.urls)
                drop.acceptProposedAction()
            }
            Rectangle {
                anchors.fill: parent
                visible: parent.containsDrag
                border.color: root.palette.link
                color: Qt.alpha(border.color, 0.08)
            }
        }
    }
}
