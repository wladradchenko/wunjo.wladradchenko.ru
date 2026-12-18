// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami
import online.wunjo.make as Wunjo

ColumnLayout {
    id: root
    required property var backend
    readonly property string current: backend.values.profile
    signal edit(string source, bool editExisting)
    signal remove(string name)
    spacing: 6

    function focusCurrent() {
        const index = backend.currentPreset()
        if (!index.valid)
            return
        tree.expandToIndex(index)
        tree.forceLayout()
        const row = tree.rowAtIndex(index)
        if (row >= 0)
            tree.positionViewAtRow(row, TableView.Contain)
    }

    function filter() {
        backend.filterPresets(search.text)
        if (search.text)
            tree.expandRecursively()
        else
            Qt.callLater(focusCurrent)
    }

    function navigate(step) {
        let row = tree.rowAtIndex(backend.currentPreset())
        if (row < 0)
            row = step > 0 ? -1 : tree.rows
        for (row += step; row >= 0 && row < tree.rows; row += step) {
            if (tree.depth(row) === 1) {
                backend.selectPreset(backend.presets.data(tree.index(row, 0), Qt.DisplayRole))
                tree.positionViewAtRow(row, TableView.Contain)
                return
            }
        }
    }
    Connections {
        target: root.backend
        function onFocusPreset() { Qt.callLater(root.focusCurrent) }
    }
    Connections {
        target: root.backend.editor
        function onSaved(name) { search.clear() }
    }
    RowLayout {
        spacing: 3
        Label { text: KI18n.i18n("Presets"); Layout.rightMargin: 4 }
        Wunjo.SettingsField {
            id: search
            implicitHeight: 30
            Layout.maximumWidth: 350
            rightPadding: 26
            placeholderText: KI18n.i18n("Search…")
            onTextChanged: root.filter()
            Keys.onDownPressed: root.navigate(1)
            Keys.onUpPressed: root.navigate(-1)
            Wunjo.SettingsIconButton {
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                visible: !!search.text
                width: 25
                height: 25
                symbol: "edit-clear"
                label: KI18n.i18n("Clear")
                onClicked: search.clear()
            }
        }
        Item { Layout.fillWidth: true }
        Wunjo.SettingsIconButton {
            symbol: "document-new"
            label: KI18n.i18n("Create new preset")
            onClicked: root.edit("", false)
        }
        Wunjo.SettingsIconButton {
            symbol: "folder-open"
            label: KI18n.i18n("Manage Render Presets…")
            onClicked: root.backend.managePresets()
        }
        Wunjo.SettingsIconButton {
            symbol: "document-save-as"
            label: KI18n.i18n("Save current preset as new custom preset")
            enabled: !!root.current
            onClicked: root.edit(root.current, false)
        }
        Wunjo.SettingsIconButton {
            symbol: "document-edit"
            label: KI18n.i18n("Edit preset")
            enabled: root.backend.values.editable
            onClicked: root.edit(root.current, true)
        }
        Wunjo.SettingsIconButton {
            symbol: "edit-delete"
            label: KI18n.i18n("Delete preset")
            enabled: root.backend.values.editable
            onClicked: root.remove(root.current)
        }
    }
    Rectangle {
        id: frame
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumHeight: 0
        color: palette.base
        border.color: palette.mid
        radius: 4
        TreeView {
            id: tree
            anchors.fill: parent
            anchors.margins: 4
            anchors.rightMargin: 15
            model: root.backend.presets
            boundsBehavior: Flickable.StopAtBounds
            pointerNavigationEnabled: false
            keyNavigationEnabled: false
            clip: true
            columnWidthProvider: column => column === 0 ? width : 0
            onWidthChanged: forceLayout()
            Keys.onUpPressed: root.navigate(-1)
            Keys.onDownPressed: root.navigate(1)
            ScrollBar.vertical: ScrollBar {
                parent: frame
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                anchors.margins: 2
                width: 10
                visible: size < 1
            }
            delegate: Rectangle {
                id: entry
                required property int row
                required property int depth
                required property bool expanded
                required property var model
                readonly property bool selected: depth > 0 && root.current === model.display
                readonly property color ink: selected ? palette.highlightedText : palette.text
                implicitWidth: tree.width
                implicitHeight: 25
                radius: 3
                color: selected ? palette.highlight : pointer.containsMouse ? palette.alternateBase : "transparent"
                Accessible.role: Accessible.TreeItem
                Accessible.name: caption.text
                Accessible.selected: selected
                ToolTip.visible: pointer.containsMouse && !!ToolTip.text
                ToolTip.delay: 500
                ToolTip.text: model.note || (caption.truncated ? caption.text : "")
                Rectangle {
                    visible: entry.depth === 1
                    x: 11
                    width: 1
                    height: entry.row + 1 < tree.rows && tree.depth(entry.row + 1) === 1 ? entry.height : entry.height / 2
                    color: entry.palette.mid
                }
                Rectangle {
                    visible: entry.depth === 1
                    x: 11
                    y: Math.floor(entry.height / 2)
                    width: 12
                    height: 1
                    color: entry.palette.mid
                }
                Kirigami.Icon {
                    visible: entry.depth === 0
                    anchors.verticalCenter: parent.verticalCenter
                    x: 4
                    width: 14
                    height: 14
                    source: entry.expanded ? "go-down" : "go-next"
                    isMask: true
                    color: entry.ink
                }
                Kirigami.Icon {
                    id: icon
                    anchors.verticalCenter: parent.verticalCenter
                    x: entry.depth ? 28 : 22
                    width: 16
                    height: 16
                    source: entry.model.symbol
                    visible: !!entry.model.symbol
                    isMask: true
                    color: entry.ink
                }
                Label {
                    id: caption
                    anchors.verticalCenter: parent.verticalCenter
                    x: icon.visible ? icon.x + 22 : 29
                    width: Math.max(0, parent.width - x - 5)
                    text: entry.model.display
                    textFormat: Text.PlainText
                    elide: Text.ElideRight
                    color: entry.ink
                }
                MouseArea {
                    id: pointer
                    anchors.fill: parent
                    hoverEnabled: true
                    onClicked: {
                        tree.forceActiveFocus()
                        if (entry.depth === 0)
                            tree.toggleExpanded(entry.row)
                        else
                            root.backend.selectPreset(entry.model.display)
                    }
                    onDoubleClicked: {
                        if (entry.depth > 0 && root.backend.values.editable)
                            root.edit(entry.model.display, true)
                    }
                }
            }
        }
        Label {
            anchors.centerIn: parent
            visible: tree.rows === 0
            text: KI18n.i18n("No matching preset")
            color: palette.placeholderText
        }
    }
}
