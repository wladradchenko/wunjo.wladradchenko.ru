// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import QtQuick.Dialogs as Dialogs

SettingsScrollView {
    id: root
    required property var backend
    property string searchQuery
    readonly property var values: backend.values
    readonly property var mlt: [
        ["ffmpegpath", KI18n.i18n("FFmpeg:"), false], ["ffplaypath", KI18n.i18n("FFplay:"), false],
        ["ffprobepath", KI18n.i18n("FFprobe:"), false], ["mltpath", KI18n.i18n("MLT profiles folder:"), true],
        ["meltpath", KI18n.i18n("Melt path:"), false]
    ]
    readonly property var apps: [
        ["defaultimageapp", KI18n.i18n("Image editing:"), KI18n.i18n("Path to image editing application")],
        ["defaultaudioapp", KI18n.i18n("Audio editing:"), KI18n.i18n("Path to audio editing application")],
        ["glaxnimatePath", KI18n.i18n("Animation editing:"), KI18n.i18n("Path to Glaxnimate executable")],
        ["defaultvideoapp", KI18n.i18n("Video editing:"), KI18n.i18n("Path to video editor executable")]
    ]
    readonly property var folders: [KI18n.i18n("Use default folder: %1", backend.movieFolder), backend.projectFolderLabel,
                                    KI18n.i18n("Always use custom folder")]
    readonly property var sections: [KI18n.i18n("MLT Environment"), KI18n.i18n("Default Folders"), KI18n.i18n("Default Apps"), KI18n.i18n("Mime types")]
    readonly property var tabTexts: [
        mlt.map(row => row[1]).join(" "),
        [temporary.text, capture.text, library.text, video.text, subfolder.placeholderText].join(" "),
        apps.map(row => row.slice(1).join(" ")).join(" "),
        additional.text + " " + supported.text
    ]
    readonly property string searchText: [jobs.text, threads.text, nice.text, cache.text, limit.text, welcome.text, updates.text, power.text,
                                          drag.text, ...sections, ...tabTexts].join("\n")
    onSearchQueryChanged: {
        if (!searchQuery)
            return
        const index = tabTexts.findIndex((text, i) => (sections[i] + " " + text).toLowerCase().includes(searchQuery))
        if (index >= 0)
            tabs.currentIndex = index
    }

    leftPadding: 16
    component Caption: Label {
        Layout.preferredWidth: root.width < 650 ? 142 : 210
        wrapMode: Text.WordWrap
    }
    component PathRow: RowLayout {
        id: row
        required property string setting
        required property string label
        property string hint
        property bool directory: true
        property bool application: false
        property bool available: true
        Layout.fillWidth: true
        enabled: available && root.backend.editable(setting)
        SettingsField {
            id: input
            text: root.values[row.setting]
            placeholderText: row.hint
            Accessible.name: row.label
            onTextEdited: root.backend.setValue(row.setting, text)
            rightPadding: 30
            SettingsIconButton {
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                visible: input.text.length > 0
                symbol: "edit-clear"
                label: KI18n.i18n("Clear")
                onClicked: root.backend.setValue(row.setting, "")
            }
        }
        SettingsIconButton {
            symbol: row.application ? "document-open" : "folder-open"
            label: KI18n.i18n("Change…") + " " + row.label
            onClicked: {
                if (row.directory) {
                    folder.setting = row.setting
                    folder.currentFolder = root.backend.fileUrl(input.text)
                    folder.open()
                } else {
                    file.setting = row.setting
                    file.selectedFile = root.backend.fileUrl(input.text)
                    file.open()
                }
            }
        }
    }
    component Paths: ColumnLayout {
        id: paths
        required property var fields
        property bool applications: false
        Layout.fillWidth: true
        spacing: 6
        Repeater {
            model: paths.fields
            delegate: RowLayout {
                id: pathEntry
                required property var modelData
                Layout.fillWidth: true
                Caption { text: pathEntry.modelData[1] }
                PathRow {
                    label: pathEntry.modelData[1]
                    setting: pathEntry.modelData[0]
                    directory: !paths.applications && pathEntry.modelData[2]
                    application: paths.applications
                    hint: paths.applications ? pathEntry.modelData[2] : ""
                }
            }
        }
    }
    ColumnLayout {
        Layout.fillWidth: true
        spacing: 4
        Label { id: jobs; text: KI18n.i18n("Proxy and Transcode Jobs"); font.weight: Font.DemiBold }
        RowLayout {
            Caption { id: threads; text: KI18n.i18n("Concurrent threads:") }
            SettingsNumber { backend: root.backend; setting: "proxythreads"; from: 1; to: root.backend.threadLimit; Accessible.name: threads.text }
        }
        SettingsOption { id: nice; backend: root.backend; setting: "nice_tasks"; text: KI18n.i18n("Use lower CPU priority for proxy and transcode tasks") }
        Label { id: cache; Layout.topMargin: 6; text: KI18n.i18n("Cached Data"); font.weight: Font.DemiBold }
        RowLayout {
            Caption { id: limit; text: KI18n.i18n("Warn if cached data exceeds:") }
            SettingsNumber { backend: root.backend; setting: "maxcachesize"; from: 0; to: 10000000; Accessible.name: limit.text }
            Label { text: KI18n.i18n("MiB") }
        }
        Label {
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            text: KI18n.i18n("Wunjo will check this limit every 2 weeks. Set to zero to disable checking.")
        }
        SettingsOption { id: welcome; Layout.topMargin: 6; backend: root.backend; setting: "showWelcome"; text: KI18n.i18n("Show Welcome screen at startup") }
        SettingsOption { id: updates; backend: root.backend; setting: "checkForUpdate"; text: KI18n.i18n("Check for updates") }
        SettingsOption {
            id: power
            backend: root.backend
            setting: "usePowerManagement"
            available: Qt.platform.os !== "osx"
            text: KI18n.i18n("Prevent sleep when playing and rendering")
        }
        RowLayout {
            visible: root.backend.showDrag
            CheckBox {
                id: drag
                text: KI18n.i18n("Drag window from titlebar only")
                checked: root.backend.titlebarOnly
                enabled: root.backend.dragSupported
                onToggled: root.backend.titlebarOnly = checked
            }
            SettingsIconButton {
                id: dragInfo
                symbol: "dialog-information"
                label: KI18n.i18n("This will apply to all KDE applications using the Breeze style.")
                checkable: true
                ToolTip.visible: hovered || checked
            }
        }
    }
    TabBar {
        id: tabs
        implicitWidth: 0
        Layout.fillWidth: true
        implicitHeight: 34
        background: Item {}
        Repeater {
            model: root.sections
            delegate: UnderlineTabButton {
                required property string modelData
                text: modelData
                width: Math.min(implicitWidth, (tabs.availableWidth - 3 * tabs.spacing) / 4)
                ToolTip.visible: hovered && implicitWidth > width
                ToolTip.text: text
            }
        }
    }
    Paths { fields: root.mlt; visible: tabs.currentIndex === 0 }
    GridLayout {
        visible: tabs.currentIndex === 1
        Layout.fillWidth: true
        columns: 2
        rowSpacing: 6
        Caption { id: temporary; text: KI18n.i18n("Temporary files:") }
        PathRow { setting: "currenttmpfolder"; label: temporary.text }
        Caption { id: capture; text: KI18n.i18n("Capture folder:") }
        ColumnLayout {
            Layout.fillWidth: true
            SettingsChoice {
                backend: root.backend
                setting: "capturetoprojectfolder"
                model: root.folders.concat([KI18n.i18n("Always use a custom subfolder of project folder")])
                Accessible.name: capture.text
            }
            PathRow { visible: root.values.capturetoprojectfolder === 2; setting: "capturefolder"; label: capture.text }
            SettingsField {
                id: subfolder
                visible: root.values.capturetoprojectfolder === 3
                enabled: root.backend.editable("captureprojectsubfolder")
                placeholderText: KI18n.i18n("Subfolder of project folder")
                text: root.values.captureprojectsubfolder
                onTextEdited: root.backend.setValue("captureprojectsubfolder", text)
            }
        }
        Caption { id: library; text: KI18n.i18n("Library folder:") }
        ColumnLayout {
            Layout.fillWidth: true
            SettingsOption { backend: root.backend; setting: "librarytodefaultfolder"; text: KI18n.i18n("Use default folder") }
            PathRow { setting: "libraryfolder"; available: !root.values.librarytodefaultfolder; hint: root.backend.libraryFolder; label: library.text }
        }
        Caption { id: video; text: KI18n.i18n("Folder for rendering, titles, scripts:") }
        ColumnLayout {
            Layout.fillWidth: true
            SettingsChoice { backend: root.backend; setting: "videotodefaultfolder"; model: root.folders; Accessible.name: video.text }
            PathRow { setting: "videofolder"; available: root.values.videotodefaultfolder === 2; hint: root.backend.movieFolder; label: video.text }
        }
    }
    Paths { fields: root.apps; applications: true; visible: tabs.currentIndex === 2 }
    ColumnLayout {
        visible: tabs.currentIndex === 3
        Layout.fillWidth: true
        Label { id: additional; text: KI18n.i18n("Additional clip MIME types") }
        SettingsField {
            text: root.values.addedExtensions
            enabled: root.backend.editable("addedExtensions")
            placeholderText: "*.mp4 *.mov"
            Accessible.name: additional.text
            onTextEdited: root.backend.setValue("addedExtensions", text)
        }
        Label { id: supported; text: KI18n.i18n("Supported clip MIME types") }
        TextArea {
            Layout.fillWidth: true
            readOnly: true
            selectByMouse: true
            wrapMode: TextEdit.Wrap
            text: root.backend.extensions
        }
    }
    Dialogs.FolderDialog {
        id: folder
        property string setting
        onAccepted: root.backend.selectPath(setting, selectedFolder)
    }
    Dialogs.FileDialog {
        id: file
        property string setting
        onAccepted: root.backend.selectPath(setting, selectedFile)
    }
}
