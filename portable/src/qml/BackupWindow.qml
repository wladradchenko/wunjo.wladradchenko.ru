// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    readonly property string query: search.text.trim().toLocaleLowerCase()
    readonly property var rows: query ? backend.entries.filter(entry =>
        entry.project.toLocaleLowerCase().includes(query) || entry.date.toLocaleLowerCase().includes(query) || entry.stamp.includes(query))
        : backend.entries
    readonly property var selected: rows[list.currentIndex] ?? null
    readonly property bool hasPreviews: backend.entries.some(entry => entry.preview.toString().length > 0)
    property string error
    title: KI18n.i18n("Restore Backup File")
    modality: Qt.ApplicationModal
    width: 720
    height: 540
    minimumWidth: 520
    minimumHeight: 430
    color: colors.window
    SystemPalette { id: colors }

    function openBackup() {
        if (!selected)
            return
        if (backend.choose(selected.index))
            close()
        else
            error = KI18n.i18n("Cannot open project file %1", selected.path)
    }

    function showMenu(row, x = 10) {
        list.currentIndex = row
        list.forceActiveFocus()
        if (selected && list.currentItem) {
            const item = list.currentItem
            menu.popup(item, Qt.point(x, item.height))
        }
    }

    onSelectedChanged: error = ""
    Shortcut {
        sequences: [StandardKey.Cancel]
        enabled: !menu.visible
        onActivated: root.close()
    }
    Shortcut {
        sequences: [StandardKey.Find]
        onActivated: { search.forceActiveFocus(); search.selectAll() }
    }
    EditorMenu {
        id: menu
        MenuItem {
            objectName: "revealBackup"
            text: KI18n.i18n("Open Containing Folder")
            icon.name: "edit-find"
            enabled: !!root.selected
            onTriggered: root.backend.reveal(root.selected.index)
        }
    }
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10
        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            SettingsField {
                id: search
                objectName: "backupSearch"
                focus: true
                placeholderText: KI18n.i18n("Search backup")
                Accessible.name: placeholderText
                onAccepted: root.openBackup()
                Keys.onDownPressed: if (list.count) list.forceActiveFocus()
                rightPadding: clear.visible ? clear.width + 4 : 8
                SettingsIconButton {
                    id: clear
                    visible: search.text.length > 0
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    symbol: "dialog-close"
                    label: KI18n.i18n("Clear search")
                    onClicked: { search.clear(); search.forceActiveFocus() }
                }
            }
            SettingsIconButton {
                symbol: "folder-open"
                label: KI18n.i18n("Open Containing Folder")
                enabled: !!root.selected
                onClicked: root.backend.reveal(root.selected.index)
            }
        }

        Rectangle {
            id: panel
            Layout.fillHeight: true
            Layout.fillWidth: true
            Layout.minimumHeight: 68
            color: colors.base
            radius: 4
            border.color: list.activeFocus ? list.palette.link : colors.mid
            ListView {
                id: list
                objectName: "backupList"
                anchors.fill: parent
                anchors.margins: 4
                anchors.rightMargin: bar.size < 1 ? 16 : 4
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                keyNavigationWraps: false
                activeFocusOnTab: true
                Accessible.name: root.backend.heading
                model: root.rows
                onModelChanged: {
                    currentIndex = root.rows.length ? 0 : -1
                    positionViewAtBeginning()
                }
                Keys.onReturnPressed: root.openBackup()
                Keys.onEnterPressed: root.openBackup()
                Keys.onMenuPressed: root.showMenu(currentIndex)
                Keys.onPressed: event => {
                    if (event.key === Qt.Key_F10 && (event.modifiers & Qt.ShiftModifier)) {
                        root.showMenu(currentIndex)
                        event.accepted = true
                    }
                }

                delegate: ItemDelegate {
                    id: row
                    required property var modelData
                    required property int index
                    width: list.width
                    height: Math.max(28, implicitContentHeight + 8)
                    padding: 0
                    horizontalPadding: 10
                    focusPolicy: Qt.NoFocus
                    highlighted: ListView.isCurrentItem
                    Accessible.name: (root.backend.allProjects ? modelData.project + ", " : "") + modelData.date
                    ToolTip.visible: hovered
                    ToolTip.delay: 550
                    ToolTip.text: modelData.path
                    background: Rectangle {
                        radius: 3
                        color: row.highlighted ? colors.highlight : row.hovered ? colors.mid
                               : row.index % 2 ? colors.alternateBase : colors.base
                    }
                    contentItem: RowLayout {
                        spacing: 12
                        Label {
                            visible: root.backend.allProjects
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            text: row.modelData.project
                            textFormat: Text.PlainText
                            elide: Text.ElideMiddle
                            color: row.highlighted ? colors.highlightedText : colors.text
                        }
                        Label {
                            text: row.modelData.date
                            color: row.highlighted ? colors.highlightedText : colors.text
                        }
                        Item { visible: !root.backend.allProjects; Layout.fillWidth: true }
                    }
                    onClicked: { list.currentIndex = index; list.forceActiveFocus() }
                    onDoubleClicked: { list.currentIndex = index; root.openBackup() }
                    TapHandler {
                        acceptedButtons: Qt.RightButton
                        onTapped: point => root.showMenu(row.index, point.position.x)
                    }
                }
                ScrollBar.vertical: ScrollBar {
                    id: bar
                    parent: panel
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    anchors.right: parent.right
                    anchors.margins: 2
                    width: 10
                    policy: ScrollBar.AsNeeded
                }
            }
            Label {
                anchors.centerIn: parent
                visible: !list.count
                text: root.backend.entries.length ? KI18n.i18n("No matching backups.") : KI18n.i18n("No backup files found.")
            }
        }
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(212, root.height * 0.4, width * 0.32)
            Layout.minimumHeight: 60
            visible: !!root.selected && root.hasPreviews
            radius: 4
            color: colors.base
            border.color: colors.mid
            Image {
                id: preview
                objectName: "backupPreview"
                anchors.fill: parent
                anchors.margins: 5
                source: root.selected?.preview ?? ""
                fillMode: Image.PreserveAspectFit
                asynchronous: true
                cache: false
                smooth: true
            }
            Label {
                visible: preview.status === Image.Null || preview.status === Image.Error
                anchors.centerIn: parent
                text: KI18n.i18n("No preview available")
            }
        }
        SettingsNotice {
            visible: !!text
            text: root.error
            warning: true
            showIcon: false
        }
        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: root.backend.heading
                textFormat: Text.PlainText
                elide: Text.ElideMiddle
                ToolTip.visible: headingHover.hovered && truncated
                ToolTip.text: text
                HoverHandler { id: headingHover }
            }
            SettingsActionButton {
                objectName: "openBackup"
                icon.name: "document-open"
                text: KI18n.i18n("Open")
                enabled: !!root.selected
                onClicked: root.openBackup()
            }
            SettingsActionButton {
                objectName: "cancelBackup"
                text: KI18n.i18n("Cancel")
                onClicked: root.close()
            }
        }
    }
}
