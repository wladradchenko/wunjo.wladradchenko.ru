// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Item {
    id: root
    required property var backend
    implicitWidth: content.implicitWidth
    implicitHeight: content.implicitHeight
    property bool dirty: false
    readonly property int keyWidth: Math.min(167, Math.floor(width * 0.22))
    function save() {
        if (dirty && !backend.saveKeys()) return false
        dirty = false
        return true
    }
    function reset() {
        backend.reset("")
        dirty = true
    }
    component ShortcutRow: ItemDelegate {
        required property bool hasChildren
        required property var model
        readonly property var command: model.command ?? ({})
    }
    ColumnLayout {
        id: content
        anchors.fill: parent
        spacing: 9
        SettingsField {
            id: search
            objectName: "shortcutSearch"
            placeholderText: KI18n.i18n("Search actions or shortcuts…")
            rightPadding: 34
            Component.onCompleted: forceActiveFocus()
            onTextChanged: tree.filter(text.trim())
            Keys.onDownPressed: {
                let row = 0
                while (row < tree.rows && tree.isExpanded(row)) ++row
                tree.focusRow(row)
            }
            SettingsIconButton {
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                visible: search.text.length > 0
                symbol: "edit-clear"
                label: KI18n.i18n("Clear search")
                onClicked: {
                    search.clear()
                    search.forceActiveFocus()
                }
            }
        }
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            radius: 8
            color: palette.window
            border.color: palette.mid
            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 1
                spacing: 0
                RowLayout {
                    Layout.leftMargin: 12
                    Layout.rightMargin: 20
                    Layout.minimumHeight: 36
                    spacing: 6
                    Label { Layout.fillWidth: true; text: KI18n.i18n("Action"); font.bold: true }
                    Label { Layout.preferredWidth: root.keyWidth; text: KI18n.i18n("Shortcut"); horizontalAlignment: Text.AlignHCenter; wrapMode: Text.Wrap }
                    Label { Layout.preferredWidth: root.keyWidth; text: KI18n.i18n("Alternate"); horizontalAlignment: Text.AlignHCenter; wrapMode: Text.Wrap }
                }
                Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: palette.mid }
                TreeView {
                    id: tree
                    objectName: "shortcutList"
                    Layout.fillHeight: true
                    Layout.fillWidth: true
                    clip: true
                    boundsBehavior: Flickable.StopAtBounds
                    model: root.backend.shortcutTree
                    selectionModel: ItemSelectionModel { model: tree.model }
                    columnWidthProvider: column => Math.max(1, width - 14)
                    onWidthChanged: forceLayout()
                    ScrollBar.vertical: ScrollBar { width: 10 }
                    pointerNavigationEnabled: false
                    keyNavigationEnabled: false

                    readonly property var collapsedGroups: new Set()
                    property string query: ""
                    property real savedOffset: 0

                    function groupKey(r) {
                        return depth(r) + ":" + model.data(index(r, 0), Qt.DisplayRole)
                    }
                    function toggleGroup(r) {
                        if (!query) {
                            if (isExpanded(r)) collapsedGroups.add(groupKey(r))
                            else collapsedGroups.delete(groupKey(r))
                        }
                        toggleExpanded(r)
                    }
                    function filter(value) {
                        if (value === query) return
                        if (!query) savedOffset = contentY - originY
                        query = value
                        root.backend.filterShortcuts(value)
                        forceLayout()
                        expandRecursively()
                        forceLayout()
                        if (!query && collapsedGroups.size) {
                            // Restore children before their parent can hide them.
                            for (let r = rows - 1; r >= 0; --r) {
                                if (isExpanded(r) && collapsedGroups.has(groupKey(r))) collapse(r)
                            }
                            forceLayout()
                        }
                        contentY = originY + (query ? 0 : savedOffset)
                    }
                    function focusRow(r) {
                        if (r < 0 || r >= rows) return
                        forceActiveFocus()
                        selectionModel.setCurrentIndex(index(r, 0), ItemSelectionModel.ClearAndSelect)
                        positionViewAtRow(r, TableView.Contain)
                    }
                    function activateRow() {
                        const item = itemAtCell(Qt.point(0, currentRow)) as ShortcutRow
                        if (!item) return
                        if (item.hasChildren) toggleGroup(currentRow)
                        else recorder.edit(item.command, 0)
                    }
                    Component.onCompleted: expandRecursively()
                    Keys.onReturnPressed: activateRow()
                    Keys.onEnterPressed: activateRow()
                    Keys.onSpacePressed: activateRow()
                    Keys.onUpPressed: focusRow(currentRow - 1)
                    Keys.onDownPressed: focusRow(currentRow + 1)
                    Keys.onLeftPressed: {
                        if (currentRow < 0) return
                        if (isExpanded(currentRow)) toggleGroup(currentRow)
                        else if (depth(currentRow)) focusRow(rowAtIndex(index(currentRow, 0).parent))
                    }
                    Keys.onRightPressed: {
                        if (currentRow < 0 || !model.hasChildren(index(currentRow, 0))) return
                        if (isExpanded(currentRow)) focusRow(currentRow + 1)
                        else toggleGroup(currentRow)
                    }

                    delegate: ShortcutRow {
                        id: entry
                        required property int row
                        required property int depth
                        required property bool expanded
                        readonly property var node: tree.index(row, 0)
                        readonly property bool last: node.valid && node.row + 1 === tree.model.rowCount(node.parent)
                        objectName: hasChildren ? "shortcutGroup_" + model.display : "shortcutAction_" + command.id
                        implicitWidth: tree.width - 14
                        implicitHeight: Math.max(38, implicitContentHeight + 8)
                        padding: 0
                        leftPadding: 10 + depth * 20
                        rightPadding: 6
                        focusPolicy: Qt.NoFocus
                        Accessible.role: Accessible.TreeItem
                        Accessible.name: model.display
                        onClicked: {
                            tree.focusRow(row)
                            if (hasChildren) tree.toggleGroup(row)
                        }
                        onDoubleClicked: if (!hasChildren) recorder.edit(command, 0)
                        background: Rectangle {
                            readonly property color lineColor: Qt.alpha(entry.palette.text, 0.26)
                            readonly property int branchX: 17 + 20 * (entry.depth - 1)
                            color: entry.hovered || (tree.activeFocus && tree.currentRow === entry.row)
                                ? Qt.alpha(entry.palette.link, 0.12)
                                : entry.hasChildren ? Qt.alpha(entry.palette.text, 0.05) : "transparent"
                            Rectangle {
                                visible: entry.depth === 2 && entry.node.valid
                                    && entry.node.parent.row + 1 < tree.model.rowCount(entry.node.parent.parent)
                                x: 17
                                width: 1
                                height: parent.height
                                color: parent.lineColor
                            }
                            Rectangle {
                                visible: entry.depth > 0
                                x: parent.branchX
                                width: 1
                                height: entry.last ? Math.floor(parent.height / 2) + 1 : parent.height
                                color: parent.lineColor
                            }
                            Rectangle {
                                visible: entry.depth > 0
                                x: parent.branchX
                                y: Math.floor(parent.height / 2)
                                width: 10
                                height: 1
                                color: parent.lineColor
                            }
                        }
                        contentItem: RowLayout {
                            spacing: 6
                            Kirigami.Icon {
                                visible: entry.hasChildren
                                Layout.preferredWidth: 14
                                Layout.preferredHeight: 14
                                source: entry.expanded ? "go-down" : "go-next"
                                isMask: true
                                color: entry.palette.text
                            }
                            Kirigami.Icon {
                                Layout.preferredWidth: 16
                                Layout.preferredHeight: 16
                                source: {
                                    if (entry.hasChildren) return entry.expanded ? "folder-open" : "folder"
                                    const action = entry.command
                                    if (action.id === "help_about_kde" || action.id === "help_about_app") return "help-about"
                                    return action.icon ?? ""
                                }
                                isMask: true
                                color: entry.palette.text
                            }
                            Label {
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                color: entry.palette.text
                                text: entry.model.display
                                textFormat: Text.PlainText
                                font.weight: entry.hasChildren ? Font.DemiBold : Font.Normal
                                wrapMode: Text.Wrap
                                ToolTip.visible: truncated && entry.hovered
                                ToolTip.delay: 500
                                ToolTip.text: text
                            }
                            Repeater {
                                model: entry.hasChildren ? 0 : 2
                                delegate: Button {
                                    id: binding
                                    required property int index
                                    objectName: "binding_" + entry.command.id + "_" + index
                                    Layout.preferredWidth: root.keyWidth
                                    Layout.preferredHeight: Math.max(28, implicitContentHeight + 6)
                                    Layout.minimumWidth: 0
                                    horizontalPadding: 8
                                    text: index === 0 ? entry.command.primary : entry.command.alternate
                                    Accessible.name: entry.command.label + " " + (text || KI18n.i18n("Not assigned"))
                                    onClicked: recorder.edit(entry.command, index)
                                    background: Rectangle {
                                        radius: 6
                                        color: binding.hovered || binding.visualFocus ? Qt.alpha(binding.palette.link, 0.17)
                                            : binding.text ? binding.palette.button : "transparent"
                                        border.color: binding.visualFocus ? binding.palette.link : binding.text ? binding.palette.mid : "transparent"
                                    }
                                    contentItem: Label {
                                        text: binding.text || (binding.hovered ? KI18n.i18n("Assign…") : "—")
                                        opacity: binding.text || binding.hovered ? 1 : 0.36
                                        color: binding.text ? binding.palette.buttonText : binding.palette.text
                                        verticalAlignment: Text.AlignVCenter
                                        horizontalAlignment: Text.AlignHCenter
                                        wrapMode: Text.Wrap
                                    }
                                }
                            }
                        }
                    }
                    Label { anchors.centerIn: parent; visible: tree.rows === 0; text: KI18n.i18n("No matching actions") }
                }
            }
        }
        RowLayout {
            spacing: 8
            Label { text: KI18n.i18n("Scheme") }
            EditorComboBox {
                id: scheme
                objectName: "shortcutScheme"
                Layout.preferredWidth: Math.min(230, root.width * 0.35)
                Layout.preferredHeight: 32
                model: root.backend.schemes
                currentIndex: model.indexOf(root.backend.scheme)
                onActivated: {
                    if (root.backend.loadScheme(currentText)) root.dirty = true
                }
            }
            SettingsIconButton {
                symbol: "configure"
                label: KI18n.i18n("Manage Schemes")
                onClicked: options.popup()
                EditorMenu {
                    id: options
                    MenuItem { text: KI18n.i18n("New Scheme…"); onTriggered: { nameField.clear(); create.open() } }
                    MenuItem { text: KI18n.i18n("Delete Scheme…"); enabled: root.backend.writableScheme(root.backend.scheme); onTriggered: remove.open() }
                    MenuSeparator {}
                    MenuItem { text: KI18n.i18n("Import Shortcuts…"); onTriggered: if (root.backend.importScheme()) root.dirty = true }
                    MenuItem { text: KI18n.i18n("Export Shortcuts…"); onTriggered: root.backend.exportScheme() }
                    MenuItem { text: KI18n.i18n("Manage Keyboard Schemes…"); onTriggered: root.backend.manageSchemes() }
                }
            }
            Item { Layout.fillWidth: true }
            Label { text: KI18n.i18n("Click a shortcut to change it"); opacity: 0.72; wrapMode: Text.Wrap; Layout.minimumWidth: 0 }
        }
    }
    EditorDialog {
        id: create
        anchors.centerIn: parent
        modal: true
        title: KI18n.i18n("New Scheme")
        width: 350
        standardButtons: Dialog.Ok | Dialog.Cancel
        contentItem: SettingsField { id: nameField; placeholderText: KI18n.i18n("Scheme name") }
        onOpened: nameField.forceActiveFocus()
        onAccepted: if (root.backend.saveScheme(nameField.text)) root.dirty = true
    }
    EditorDialog {
        id: remove
        implicitWidth: Math.min(root.width - 20, 410)
        anchors.centerIn: parent
        modal: true
        title: KI18n.i18n("Delete Scheme")
        standardButtons: Dialog.Yes | Dialog.No
        contentItem: Label { text: KI18n.i18n("Delete the scheme %1?", root.backend.scheme); wrapMode: Text.Wrap }
        onAccepted: if (root.backend.deleteScheme(root.backend.scheme)) root.dirty = true
    }
    EditorPopup {
        id: recorder
        objectName: "shortcutRecorder"
        anchors.centerIn: parent
        width: Math.min(root.width - 20, 450)
        padding: 16
        modal: true
        focus: true
        property var entry
        property int slot
        property string pending: ""
        property string conflict: ""
        property bool recording: false
        property int strokes: 0
        Timer { id: sequenceTimer; interval: 850 }
        function edit(item, column) {
            entry = item
            slot = column
            pending = column ? item.alternate : item.primary
            conflict = ""
            recording = true
            sequenceTimer.stop()
            open()
        }
        function change(value) {
            pending = value
            recording = false
            conflict = root.backend.conflict(entry.id, slot, pending)
        }
        onOpened: capture.forceActiveFocus()
        contentItem: ColumnLayout {
            spacing: 10
            Label { text: recorder.entry?.label ?? ""; font.bold: true; Layout.fillWidth: true; wrapMode: Text.Wrap }
            Label { text: KI18n.i18n("Press a shortcut, then confirm. Escape cancels."); Layout.fillWidth: true; wrapMode: Text.Wrap }
            RowLayout {
                Button {
                    id: capture
                    objectName: "captureKeys"
                    Layout.fillWidth: true
                    Layout.preferredHeight: 36
                    text: recorder.pending || (recorder.recording ? KI18n.i18n("Press keys…") : KI18n.i18n("Not assigned"))
                    onClicked: { recorder.recording = true; forceActiveFocus() }
                    Keys.onShortcutOverride: event => event.accepted = event.key !== Qt.Key_Escape
                    Keys.onPressed: event => {
                        if (event.key === Qt.Key_Escape) { recorder.close(); event.accepted = true; return }
                        if (event.isAutoRepeat) return
                        if (event.key === Qt.Key_Return && !recorder.recording) { confirm.clicked(); event.accepted = true; return }
                        const keys = root.backend.capture(event.key, event.modifiers)
                        if (keys) {
                            const append = sequenceTimer.running && recorder.strokes < 4 && !recorder.recording
                            recorder.strokes = append ? recorder.strokes + 1 : 1
                            recorder.change(append ? recorder.pending + ", " + keys : keys)
                            sequenceTimer.restart()
                        }
                        event.accepted = true
                    }
                }
                SettingsIconButton { symbol: "edit-clear"; label: KI18n.i18n("Clear shortcut"); onClicked: { sequenceTimer.stop(); recorder.change("") } }
            }
            Label {
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                visible: recorder.conflict.length > 0
                text: KI18n.i18n("Already assigned to %1. Reassigning will remove that shortcut.", recorder.conflict)
            }
            RowLayout {
                SettingsActionButton {
                    text: KI18n.i18n("Default")
                    onClicked: { sequenceTimer.stop(); recorder.change(recorder.entry.defaults.split("; ")[recorder.slot] || "") }
                }
                Item { Layout.fillWidth: true }
                SettingsActionButton {
                    id: confirm
                    objectName: "assignShortcut"
                    text: recorder.conflict ? KI18n.i18n("Reassign") : KI18n.i18n("Assign")
                    onClicked: {
                        root.backend.assign(recorder.entry.id, recorder.slot, recorder.pending)
                        root.dirty = true
                        recorder.close()
                    }
                }
                SettingsActionButton { text: KI18n.i18n("Cancel"); onClicked: recorder.close() }
            }
        }
    }
}
