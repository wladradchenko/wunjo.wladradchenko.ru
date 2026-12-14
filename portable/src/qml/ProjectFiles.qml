// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import org.kde.ki18n

ColumnLayout {
    id: root
    required property var backend
    required property var project
    readonly property var report: backend.report
    readonly property string query: search.text.trim().toLowerCase()
    readonly property var groups: {
        const groups = []
        for (const group of report.groups) {
            const paths = !query || group.name.toLowerCase().includes(query)
                ? group.paths : group.paths.filter(path => path.toLowerCase().includes(query))
            if (paths.length)
                groups.push({name: group.name, icon: group.icon, items: paths})
        }
        return groups
    }
    property string message
    signal confirm(string title, string message, string label, var action)
    spacing: 10

    GridLayout {
        Layout.fillWidth: true
        Layout.leftMargin: 16
        Layout.rightMargin: 16
        Layout.topMargin: 14
        columns: 4
        columnSpacing: 14
        Label { text: KI18n.i18n("Clips used in project:") }
        Label { text: root.report.used }
        Label { Layout.fillWidth: true; text: root.report.usedSize }
        SettingsField {
            id: search
            Layout.preferredWidth: 260
            Layout.maximumWidth: 320
            placeholderText: KI18n.i18n("Search…")
        }
        Label { text: KI18n.i18n("Unused clips:") }
        Label { text: root.report.unused }
        Label { text: root.report.unusedSize }
        SettingsActionButton {
            Layout.alignment: Qt.AlignRight
            text: KI18n.i18n("Delete files")
            icon.name: "edit-delete"
            enabled: root.report.unused > 0
            onClicked: {
                const paths = root.backend.unusedFiles()
                const prompt = paths.length
                    ? KI18n.i18n("This will remove the following files from your hard drive.\nThis action cannot be undone, only use if you know what you are doing.\nAre you sure you want to continue?") + "\n\n" + paths.join("\n")
                    : KI18n.i18n("No files to delete on your drive.") + "\n" + KI18n.i18n("Remove unused clips from the project?")
                root.confirm(KI18n.i18n("Delete unused clips"), prompt, paths.length ? KI18n.i18n("Delete files") : KI18n.i18n("Remove"), () => root.backend.removeUnused())
            }
        }
    }
    SettingsNotice { Layout.leftMargin: 16; Layout.rightMargin: 16; visible: !!text; text: root.message; warning: true }
    Label {
        Layout.leftMargin: 16
        Layout.rightMargin: 16
        Layout.fillWidth: true
        wrapMode: Text.Wrap
        visible: root.report.fonts.length > 0
        text: KI18n.i18n("Fonts") + "  " + root.report.fonts.join(", ")
    }
    ProjectTreeList {
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.leftMargin: 16
        Layout.rightMargin: 16
        label: KI18n.i18n("Project Files")
        emptyText: KI18n.i18n("No results")
        groups: root.groups
        query: root.query
        expandAll: true
        rowHeight: 30
    }
    RowLayout {
        Layout.fillWidth: true
        Layout.leftMargin: 16
        Layout.rightMargin: 16
        Layout.bottomMargin: 12
        Label { Layout.fillWidth: true; text: KI18n.i18n("Project files:") + " " + root.report.total }
        SettingsActionButton {
            text: KI18n.i18n("Plain Text Export...")
            icon.name: "document-export"
            onClicked: saveFile.open()
        }
    }
    Dialogs.FileDialog {
        id: saveFile
        title: KI18n.i18n("Save As")
        nameFilters: [KI18n.i18n("Text File (*.txt)")]
        fileMode: Dialogs.FileDialog.SaveFile
        defaultSuffix: "txt"
        onAccepted: root.message = root.backend.exportText(selectedFile, root.project.values.folder, root.project.values.profile)
    }
}
