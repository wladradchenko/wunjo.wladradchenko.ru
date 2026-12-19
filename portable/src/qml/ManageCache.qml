// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Rectangle {
    id: root
    Binding {
        target: root.Window.window
        property: "palette"
        value: EditorPalette {}
        when: !!root.Window.window
    }
    required property var backend
    required property var project
    required property bool hasProject
    property alias page: tabs.currentIndex
    readonly property var report: backend.report
    property string error
    property bool cleanupBackups: false
    readonly property bool compact: height < 550
    SystemPalette { id: colors }
    color: colors.window
    focus: true
    Keys.onEscapePressed: root.Window.window.close()

    function ask(plan) {
        const remove = plan.names.length > 0
        const details = remove ? plan.message + "\n\n" + plan.names.join("\n") : plan.message
        showPrompt(remove ? KI18n.i18n("Confirm deletion") : KI18n.i18n("Cleanup"), details,
                   remove ? () => root.error = root.backend.removeConfirmed() : null)
    }

    function showPrompt(title, message, action) {
        confirmation.title = title
        confirmation.message = message
        confirmation.action = action
        confirmation.open()
    }

    function nextCleanup() {
        if (cleanupBackups && !confirmation.visible && !backend.scanning) {
            cleanupBackups = false
            ask(backend.prepareFiles("backup", true))
        }
    }

    Connections {
        target: root.backend
        function onChanged() { root.nextCleanup() }
    }

    component StorageRow: RowLayout {
        id: storage
        required property string category
        required property string title
        required property string folder
        required property string size
        required property string cleanLabel
        required property string deleteLabel
        Layout.fillWidth: true
        spacing: 8
        ColumnLayout {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            spacing: 2
            Label { text: storage.title; font.weight: Font.DemiBold }
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: storage.folder
                textFormat: Text.PlainText
                color: tabs.palette.link
                elide: Text.ElideMiddle
                font.underline: folderHover.hovered
                ToolTip.visible: truncated && folderHover.hovered
                ToolTip.text: text
                HoverHandler { id: folderHover; cursorShape: Qt.PointingHandCursor }
                TapHandler { onTapped: root.backend.openStorage(storage.category) }
            }
        }
        Label { text: storage.size }
        SettingsIconButton {
            label: storage.cleanLabel
            symbol: "edit-clear-history"
            onClicked: root.ask(root.backend.prepareFiles(storage.category, true))
        }
        SettingsIconButton {
            label: storage.deleteLabel
            symbol: "edit-delete"
            onClicked: root.ask(root.backend.prepareFiles(storage.category, false))
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0
        TabBar {
            id: tabs
            visible: root.hasProject
            Layout.fillWidth: true
            Layout.margins: 10
            Layout.bottomMargin: 0
            background: Item {}
            implicitHeight: 36
            UnderlineTabButton { text: KI18n.i18n("Current Project") }
            UnderlineTabButton { text: KI18n.i18n("All Projects") }
        }
        Rectangle { visible: tabs.visible; Layout.fillWidth: true; implicitHeight: 1; color: colors.mid }
        StackLayout {
            Layout.margins: currentIndex === 1 ? 14 : 0
            Layout.topMargin: currentIndex === 1 ? (root.compact ? 4 : 14) : 0
            Layout.bottomMargin: currentIndex === 1 ? (root.compact ? 6 : 14) : 0
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 0
            currentIndex: root.hasProject ? tabs.currentIndex : 1
            ProjectCache {
                backend: root.project
                enabled: !root.backend.scanning && !!report.path
                onConfirm: (title, message, action) => root.showPrompt(title, message, () => {
                    action()
                    root.backend.refresh()
                })
            }
            ColumnLayout {
                Layout.minimumHeight: 0
                spacing: root.compact ? 5 : 9
                enabled: !root.backend.scanning && !!root.report.available
                RowLayout {
                    Layout.fillWidth: true
                    Label { text: KI18n.i18n("Total cached data:"); font.weight: Font.DemiBold }
                    SettingsIconButton {
                        symbol: "help-about"
                        label: KI18n.i18n("About cached data")
                        onClicked: root.showPrompt(label, KI18n.i18n("Cached data includes clip thumbnails and timeline previews. You can recreate them from the original files.")
                            + "\n\n" + KI18n.i18n("Backups let you recover previous versions of a project. Deleted backups cannot be recovered.")
                            + "\n\n" + KI18n.i18n("Proxy clips are lower resolution videos used for faster editing. You can recreate them from the original clips."), null)
                    }
                    Item { Layout.fillWidth: true }
                    Label { text: root.backend.scanning ? KI18n.i18n("Calculating...") : root.report.size ?? "" }
                    SettingsIconButton {
                        symbol: "view-refresh"
                        label: KI18n.i18n("Refresh")
                        onClicked: { root.error = ""; root.backend.refresh(); root.project.refresh() }
                    }
                }
                CacheFolders {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumHeight: 64
                    backend: root.backend
                }
                Rectangle {
                    Layout.fillWidth: true
                    implicitHeight: 7
                    color: colors.mid
                    radius: 3
                    Rectangle {
                        height: parent.height
                        radius: 3
                        color: tabs.palette.link
                        width: root.report.bytes ? parent.width * root.backend.selectedBytes / root.report.bytes : 0
                    }
                }
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    Label { Layout.fillWidth: true; text: KI18n.i18n("Selected cached data:"); wrapMode: Text.Wrap }
                    Label { text: root.backend.formatSize(root.backend.selectedBytes) }
                    SettingsActionButton {
                        icon.name: "edit-clear-history"
                        text: KI18n.i18n("Cleanup")
                        ToolTip.visible: hovered
                        ToolTip.text: KI18n.i18n("Cleanup unused cache.")
                        onClicked: root.ask(root.backend.prepareFolders(false))
                    }
                    SettingsActionButton {
                        icon.name: "edit-delete"
                        text: KI18n.i18n("Delete selected cache")
                        enabled: root.backend.selection.hasSelection
                        onClicked: root.ask(root.backend.prepareFolders(true))
                    }
                }
                Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: colors.mid }
                StorageRow {
                    category: "backup"
                    title: KI18n.i18n("Backup data")
                    folder: root.report.backup ?? ""
                    size: root.report.backupSize ?? ""
                    cleanLabel: KI18n.i18n("Cleanup old backups.")
                    deleteLabel: KI18n.i18n("Delete all backup data.")
                }
                StorageRow {
                    category: "proxy"
                    title: KI18n.i18n("Proxy clip data")
                    folder: root.report.proxy ?? ""
                    size: root.report.proxySize ?? ""
                    cleanLabel: KI18n.i18n("Cleanup old proxy file.")
                    deleteLabel: KI18n.i18n("Delete all proxy clips.")
                }
                Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: colors.mid }
                RowLayout {
                    Layout.fillWidth: true
                    Label { Layout.fillWidth: true; text: KI18n.i18n("Cleanup will delete data older than:"); wrapMode: Text.Wrap }
                    SettingsSpinBox {
                        from: 1
                        to: 48
                        Layout.preferredWidth: 84
                        number: root.backend.months
                        onNumberEdited: value => root.backend.months = value
                    }
                    Label { text: KI18n.i18np("month", "months", root.backend.months) }
                }
                SettingsNotice {
                    visible: !!text
                    showIcon: false
                    text: root.report.warning ?? ""
                    warning: true
                    actionText: KI18n.i18n("Cleanup")
                    actionIcon: "edit-clear-history"
                    onActionTriggered: {
                        root.cleanupBackups = true
                        root.ask(root.backend.prepareFolders(false))
                    }
                }
            }
        }
        SettingsNotice {
            Layout.margins: 10
            visible: !!text
            warning: true
            showIcon: false
            text: root.error || (!root.backend.scanning && !root.report.available ? KI18n.i18n("Cache folder is unavailable.") : "")
        }
        Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: colors.mid }
        RowLayout {
            Layout.fillWidth: true
            Layout.margins: 10
            Item { Layout.fillWidth: true }
            SettingsActionButton { text: KI18n.i18n("Close"); onClicked: root.Window.window.close() }
        }
    }
    EditorDialog {
        id: confirmation
        property string message
        property var action
        anchors.centerIn: parent
        width: Math.min(540, root.width - 32)
        modal: true
        focus: true
        footer: RowLayout {
            spacing: 6
            Item { Layout.fillWidth: true }
            SettingsActionButton {
                objectName: "acceptCacheAction"
                Layout.bottomMargin: 10
                Layout.rightMargin: confirmation.action ? 0 : 10
                text: confirmation.action ? KI18n.i18n("Delete") : KI18n.i18n("OK")
                icon.name: confirmation.action ? "edit-delete" : "dialog-ok"
                onClicked: confirmation.accept()
            }
            SettingsActionButton {
                id: cancelButton
                Layout.bottomMargin: 10
                Layout.rightMargin: 10
                visible: !!confirmation.action
                text: KI18n.i18n("Cancel")
                onClicked: confirmation.reject()
            }
        }
        onOpened: {
            if (action)
                cancelButton.forceActiveFocus()
            messageView.ScrollBar.vertical.position = 0
        }
        onAccepted: if (action) action.call(undefined)
        onRejected: { root.backend.cancel(); root.cleanupBackups = false }
        onClosed: Qt.callLater(root.nextCleanup)
        contentItem: ScrollView {
            id: messageView
            implicitHeight: Math.min(messageText.implicitHeight, root.height - 180)
            contentWidth: availableWidth
            clip: true
            Label {
                id: messageText
                width: messageView.availableWidth
                padding: 12
                rightPadding: 24
                text: confirmation.message
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
            }
        }
    }
}
