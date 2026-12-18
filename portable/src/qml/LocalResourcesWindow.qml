// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ApplicationWindow {
    id: window
    palette: EditorPalette {}
    required property var backend
    objectName: "localResources"
    title: backend.title
    minimumWidth: 390
    minimumHeight: 270
    width: 540
    height: 366
    color: palette.window

    Shortcut { sequences: [StandardKey.Cancel]; onActivated: window.close() }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        Label {
            Layout.fillWidth: true
            text: window.title
            font.bold: true
            wrapMode: Text.WordWrap
        }
        Label {
            Layout.fillWidth: true
            text: KI18n.i18n("Import a copy from your computer (%1).", window.backend.formats)
            opacity: 0.8
            wrapMode: Text.Wrap
        }
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            radius: 4
            color: window.palette.base
            border.color: window.palette.mid

            ListView {
                id: list
                objectName: "installedFiles"
                anchors.fill: parent
                anchors.margins: 6
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                model: window.backend.files
                ScrollBar.vertical: ScrollBar { id: scroll }
                delegate: RowLayout {
                    id: row
                    required property string modelData
                    readonly property bool active: window.backend.isActive(modelData)
                    width: list.width - (scroll.visible ? scroll.width + 4 : 0)
                    height: Math.max(36, implicitHeight)
                    Label {
                        Layout.fillWidth: true
                        Layout.leftMargin: 8
                        text: row.modelData
                        textFormat: Text.PlainText
                        elide: Text.ElideMiddle
                        ToolTip.visible: hover.hovered && truncated
                        ToolTip.text: text
                        HoverHandler { id: hover }
                    }
                    Label { visible: row.active; text: KI18n.i18n("In use") }
                    SettingsIconButton {
                        objectName: "removeResource"
                        symbol: "edit-delete"
                        label: KI18n.i18n("Move %1 to Trash", row.modelData)
                        enabled: !row.active
                        onClicked: window.backend.remove(row.modelData)
                    }
                }
            }
            Label {
                visible: !list.count
                anchors.centerIn: parent
                width: parent.width - 24
                horizontalAlignment: Text.AlignHCenter
                text: KI18n.i18n("No user files in this folder yet.")
                wrapMode: Text.WordWrap
            }
        }
        RowLayout {
            SettingsActionButton {
                objectName: "importResources"
                icon.name: "folder-open"
                text: KI18n.i18n("Import Files…")
                onClicked: window.backend.browse()
            }
            Item { Layout.fillWidth: true }
            SettingsActionButton { text: KI18n.i18n("Close"); onClicked: window.close() }
        }
    }
}
