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
    readonly property bool history: panel.page === ChatPanel.History
    property var sessions: []
    readonly property var entries: history ? sessions : panel.models
    readonly property string needle: search.text.trim().toLowerCase()
    function reload() {
        if (history)
            sessions = panel.backend.sessions()
    }
    onVisibleChanged: if (visible) reload()
    onHistoryChanged: {
        search.clear()
        reload()
    }
    Connections {
        target: root.panel.backend
        function onSessionsChanged() { root.reload() }
    }
    Label {
        visible: !root.history
        text: KI18n.i18n("Switch model")
        font.weight: Font.DemiBold
    }
    SettingsField {
        id: search
        objectName: "chatSearch"
        placeholderText: root.history ? KI18n.i18n("Search chats…") : KI18n.i18n("Search")
        rightPadding: 36
        leftPadding: 32
        Kirigami.Icon {
            anchors.left: parent.left
            anchors.leftMargin: 8
            anchors.verticalCenter: parent.verticalCenter
            width: 16
            height: 16
            source: "search"
            isMask: true
            color: search.palette.text
        }
        SettingsIconButton {
            visible: search.text.length > 0
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            symbol: "window-close"
            label: KI18n.i18n("Clear")
            onClicked: search.clear()
        }
    }
    ListView {
        id: results
        objectName: "chatResults"
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumHeight: 0
        clip: true
        model: root.needle ? root.entries.filter(item => (item.name + " " + item.description).toLowerCase().includes(root.needle)) : root.entries
        spacing: 7
        ScrollBar.vertical: ScrollBar { id: bar }
        delegate: Column {
            id: row
            required property int index
            required property var modelData
            width: results.width - (bar.visible ? 14 : 0)
            Label {
                visible: !root.history && (!row.index || results.model[row.index - 1].group !== row.modelData.group)
                text: row.modelData.group || ""
                padding: 8
                font.weight: Font.DemiBold
            }
            ItemDelegate {
                width: parent.width
                id: entry
                leftInset: 0
                rightInset: 0
                topInset: 0
                bottomInset: 0
                leftPadding: 12
                rightPadding: root.history ? 6 : 12
                topPadding: 10
                bottomPadding: 10
                background: Rectangle {
                    radius: 9
                    color: entry.hovered || entry.visualFocus || entry.highlighted ? Qt.alpha(root.panel.palette.link, 0.13) : root.panel.surface
                }
                highlighted: !!row.modelData.selected
                onClicked: {
                    if (root.history)
                        root.panel.controller.openSession(row.modelData.id)
                    else
                        root.panel.controller.chooseModel(row.modelData.id, row.modelData.name, row.modelData.installed)
                }
                contentItem: RowLayout {
                    Kirigami.Icon {
                        visible: !!row.modelData.installed
                        Layout.preferredWidth: 16
                        Layout.preferredHeight: 16
                        source: "dialog-ok-apply"
                        color: root.panel.palette.windowText
                        isMask: true
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        spacing: 4
                        Label {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            text: row.modelData.name
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                            font.weight: Font.DemiBold
                        }
                        Label {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            text: row.modelData.description
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                            color: root.panel.secondary
                        }
                    }
                    SettingsIconButton {
                        visible: root.history
                        label: KI18n.i18n("Delete chat")
                        symbol: "edit-delete"
                        onClicked: root.panel.controller.deleteSession(row.modelData.id)
                    }
                }
                TapHandler {
                    acceptedButtons: Qt.RightButton
                    enabled: root.history
                    onTapped: context.popup()
                }
                EditorMenu {
                    id: context
                    MenuItem {
                        text: KI18n.i18n("Delete chat")
                        icon.name: "edit-delete"
                        onTriggered: root.panel.controller.deleteSession(row.modelData.id)
                    }
                }
            }
        }
        Label {
            visible: !results.count && (root.history || !root.panel.registryStatus)
            width: parent.width
            padding: 8
            wrapMode: Text.Wrap
            text: root.history && !root.entries.length ? KI18n.i18n("No saved chats for this project yet") : KI18n.i18n("No results")
        }
    }
    Label {
        Layout.fillWidth: true
        visible: !root.history && text.length > 0
        text: root.panel.registryStatus
        wrapMode: Text.Wrap
    }
}
