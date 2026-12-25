// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

import org.kde.kirigami as Kirigami

ColumnLayout {
    id: root
    required property var panel
    required property var options
    signal choose(string name, string accept, string source)
    signal remove(string name)

    ListView {
        id: entries
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        Layout.preferredHeight: Math.min(count, 6) * 48
        visible: count > 0
        clip: true
        model: root.options.items
        ScrollBar.vertical: ScrollBar {}
        delegate: RowLayout {
            id: row
            required property var modelData
            readonly property var file: root.panel.backend.attachment(modelData.path)
            width: entries.width - (entries.count > 6 ? 14 : 0)
            height: 48
            Item {
                Layout.preferredWidth: 60
                Layout.preferredHeight: 40
                Image {
                    id: image
                    anchors.fill: parent
                    source: row.file.thumbnail
                    sourceSize: Qt.size(120, 80)
                    asynchronous: true
                    fillMode: Image.PreserveAspectFit
                }
                Kirigami.Icon {
                    anchors.centerIn: parent
                    width: 16
                    height: 16
                    visible: image.status !== Image.Ready
                    source: row.file.icon
                    color: root.panel.palette.windowText
                    isMask: true
                }
            }
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: (row.modelData.name ? "@" + row.modelData.name + "\n" : "") + row.modelData.label
                textFormat: Text.PlainText
                elide: Text.ElideMiddle
                color: row.modelData.over ? Kirigami.Theme.negativeTextColor : root.panel.palette.windowText
                ToolTip.visible: hover.hovered
                ToolTip.text: row.modelData.path
                HoverHandler { id: hover }
            }
            SettingsIconButton {
                objectName: "remove-" + row.modelData.name
                symbol: "window-close"
                label: KI18n.i18n("Remove")
                onClicked: root.remove(row.modelData.name)
            }
        }
    }
    Flow {
        id: sources
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        spacing: 4
        Repeater {
            model: root.options.sources
            delegate: SettingsActionButton {
                id: button
                required property var modelData
                readonly property bool video: modelData.accept === "video"
                icon.name: modelData.name ? "list-add" : video ? "video-x-generic" : "insert-image"
                width: Math.min(implicitWidth, sources.width)
                text: modelData.label
                onClicked: {
                    if (modelData.accept === "audio")
                        root.choose(modelData.name, modelData.accept, "file")
                    else
                        menu.popup()
                }
                EditorMenu {
                    id: menu
                    MenuItem {
                        icon.name: "document-open"
                        text: KI18n.i18n("Choose a file")
                        onTriggered: root.choose(button.modelData.name, button.modelData.accept, "file")
                    }
                    MenuItem {
                        icon.name: button.video ? "video-x-generic" : "camera-photo"
                        text: button.video ? KI18n.i18n("Selected clip on the timeline") : KI18n.i18n("Current frame of the monitor")
                        onTriggered: root.choose(button.modelData.name, button.modelData.accept, button.video ? "timeline" : "monitor")
                    }
                }
            }
        }
    }
}
