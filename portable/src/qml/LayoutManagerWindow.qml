// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

import QtQuick.Dialogs as Dialogs

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    title: KI18n.i18n("Manage Layouts")
    minimumWidth: 380
    minimumHeight: 260
    width: 460
    height: 380
    color: palette.window
    modality: Qt.ApplicationModal
    property string editingId
    Shortcut { enabled: root.editingId.length === 0; sequences: [StandardKey.Cancel]; onActivated: root.close() }
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 8
        ListView {
            id: list
            objectName: "layouts"
            Layout.fillWidth: true
            Layout.fillHeight: true
            focus: true
            clip: true
            model: root.backend.layouts
            currentIndex: root.backend.layouts.findIndex(layout => layout.id === root.backend.currentId)
            keyNavigationEnabled: false
            Keys.onDownPressed: if (currentIndex + 1 < count) root.backend.currentId = model[currentIndex + 1].id
            Keys.onUpPressed: if (currentIndex > 0) root.backend.currentId = model[currentIndex - 1].id
            Keys.onPressed: event => {
                if (event.key === Qt.Key_F2 && currentItem) {
                    root.editingId = root.backend.currentId
                    event.accepted = true
                }
            }
            Keys.onDeletePressed: root.backend.remove()
            ScrollBar.vertical: ScrollBar { id: scroll }
            delegate: ItemDelegate {
                id: row
                required property var modelData
                width: list.width - (scroll.visible ? scroll.width + 4 : 0)
                height: Math.max(36, implicitContentHeight + 12)
                leftPadding: 10
                rightPadding: 10
                highlighted: ListView.isCurrentItem
                Accessible.name: modelData.name
                ToolTip.text: modelData.hint
                ToolTip.visible: hovered && !editor.visible
                onDoubleClicked: root.editingId = modelData.id
                ToolTip.delay: 450
                onClicked: {
                    root.backend.currentId = modelData.id
                    list.forceActiveFocus()
                }
                background: Rectangle {
                    color: Qt.alpha(row.highlighted ? row.palette.highlight : row.palette.text, row.highlighted ? 0.24 : row.hovered ? 0.08 : 0)
                    radius: 5
                }
                contentItem: RowLayout {
                    spacing: 10
                    Item {
                        Layout.preferredWidth: 34
                        Layout.preferredHeight: 16
                        Row {
                            anchors.verticalCenter: parent.verticalCenter
                            spacing: 4
                            Rectangle {
                                visible: row.modelData.wide
                                width: 18; height: 12; y: 2
                                radius: 2; color: "transparent"; border.color: row.palette.text
                            }
                            Rectangle {
                                visible: row.modelData.tall
                                width: 10; height: 16
                                radius: 2; color: "transparent"; border.color: row.palette.text
                            }
                        }
                    }
                    SettingsField {
                        id: editor
                        Layout.fillWidth: true
                        visible: root.editingId === row.modelData.id
                        onVisibleChanged: {
                            if (visible) {
                                text = row.modelData.name
                                forceActiveFocus()
                                selectAll()
                            }
                        }
                        Keys.onEscapePressed: {
                            root.editingId = ""
                            list.forceActiveFocus()
                        }
                        onEditingFinished: {
                            if (visible && root.editingId === row.modelData.id) {
                                root.editingId = ""
                                root.backend.rename(row.modelData.id, text)
                                list.forceActiveFocus()
                            }
                        }
                    }
                    Label { visible: !editor.visible; Layout.fillWidth: true; elide: Text.ElideRight; text: row.modelData.name; textFormat: Text.PlainText }
                }
            }
        }
        RowLayout {
            spacing: 2
            SettingsIconButton {
                symbol: "edit-delete"; label: KI18n.i18n("Delete the layout.")
                enabled: list.currentIndex >= 0
                onClicked: root.backend.remove()
            }
            SettingsIconButton {
                symbol: "go-up"; label: KI18n.i18n("Move Up")
                enabled: list.currentIndex > 0
                onClicked: root.backend.move(-1)
            }
            SettingsIconButton {
                symbol: "go-down"; label: KI18n.i18n("Move Down")
                enabled: list.currentIndex >= 0 && list.currentIndex < list.count - 1
                onClicked: root.backend.move(1)
            }
            SettingsIconButton { symbol: "view-refresh"; label: KI18n.i18n("Reset"); onClicked: root.backend.reset() }
            SettingsIconButton { symbol: "document-import"; label: KI18n.i18n("Import"); onClicked: load.open() }
            SettingsIconButton {
                symbol: "document-export"; label: KI18n.i18n("Export selected")
                enabled: list.currentIndex >= 0
                onClicked: {
                    save.selectedFile = root.backend.suggestedExport()
                    save.open()
                }
            }
            Item { Layout.fillWidth: true }
            SettingsActionButton { text: KI18n.i18n("Close"); onClicked: root.close() }
        }
    }
    Dialogs.FileDialog {
        id: load
        title: KI18n.i18n("Import Layout")
        nameFilters: [KI18n.i18n("Wunjo Layout (*.json)")]
        onAccepted: root.backend.importLayout(selectedFile)
    }
    Dialogs.FileDialog {
        id: save
        title: KI18n.i18n("Export Layout")
        fileMode: Dialogs.FileDialog.SaveFile
        nameFilters: load.nameFilters
        defaultSuffix: "json"
        options: Dialogs.FileDialog.DontConfirmOverwrite
        onAccepted: root.backend.exportLayout(selectedFile)
    }
}
