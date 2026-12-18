// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

ColumnLayout {
    id: panel
    required property var host
    property string plugin
    property string description
    property string source
    property string filename
    property string analyseLabel
    property string chooseLabel
    property string detail
    property string message
    property string playing
    property var filters: []
    property var rows: []
    property int selected: -1
    property int progress: 0
    property bool audio
    property bool warning
    property bool running
    readonly property var current: rows[selected]
    spacing: 5

    function rename() {
        if (!current)
            return
        nameField.text = current.name
        nameField.visible = true
        nameField.forceActiveFocus()
        nameField.selectAll()
    }
    function exportSet() {
        if (!current)
            return
        exportFile.selectedFile = current.destination
        exportFile.open()
    }
    onSelectedChanged: nameField.visible = false

    component Listen: Wunjo.SettingsIconButton {
        required property string path
        visible: panel.audio
        enabled: path.length > 0
        symbol: enabled && panel.playing === path ? "media-playback-stop" : "media-playback-start"
    }

    Label {
        Layout.fillWidth: true
        font.bold: true
        text: panel.plugin
        elide: Text.ElideRight
        textFormat: Text.PlainText
    }
    Label {
        Layout.fillWidth: true
        text: panel.description
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
    }
    RowLayout {
        Layout.fillWidth: true
        Wunjo.SettingsActionButton {
            text: panel.chooseLabel
            enabled: !panel.running
            icon.name: "document-open"
            ToolTip.visible: hovered
            ToolTip.text: KI18n.i18n("The media this preset is made from")
            onClicked: sourceFile.open()
        }
        Label {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            elide: Text.ElideMiddle
            text: panel.filename || KI18n.i18n("nothing chosen")
            textFormat: Text.PlainText
            ToolTip.visible: hovered.hovered && !!panel.source
            ToolTip.text: panel.source
            HoverHandler { id: hovered }
        }
        Listen {
            path: panel.source
            label: KI18n.i18n("Listen to the chosen track")
            onClicked: panel.host.command("listen", true)
        }
    }
    RowLayout {
        Layout.fillWidth: true
        Wunjo.SettingsActionButton {
            text: panel.analyseLabel
            enabled: !panel.running && !!panel.source
            icon.name: "media-playback-start"
            onClicked: panel.host.command("analyse", true)
        }
        ProgressBar {
            Layout.fillWidth: true
            visible: panel.running
            to: 100
            value: panel.progress
            indeterminate: panel.progress < 0
        }
    }
    Label {
        Layout.fillWidth: true
        visible: !!panel.message
        text: panel.message
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
        padding: 7
        background: Rectangle {
            color: Qt.alpha(panel.warning ? "#d98b29" : panel.palette.highlight, 0.16)
            radius: 4
        }
    }
    RowLayout {
        Layout.fillWidth: true
        Label { Layout.fillWidth: true; leftPadding: 6; text: KI18n.i18n("Set") }
        Label { rightPadding: 16; text: panel.detail }
    }
    ListView {
        id: list
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumHeight: 75
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        model: panel.rows
        currentIndex: panel.selected
        ScrollBar.vertical: ScrollBar { id: scroll }
        Keys.onUpPressed: if (currentIndex > 0) panel.selected--
        Keys.onDownPressed: if (currentIndex + 1 < count) panel.selected++
        Keys.onReturnPressed: if (panel.current) panel.host.command("open", true)
        Keys.onPressed: event => { if (event.key === Qt.Key_F2) panel.rename() }
        delegate: ItemDelegate {
            id: row
            required property int index
            required property var modelData
            width: list.width - (scroll.visible ? scroll.width + 3 : 0)
            height: panel.audio ? 32 : 48
            highlighted: index === panel.selected
            padding: 5
            ToolTip.visible: hovered
            ToolTip.delay: 500
            ToolTip.text: modelData.tip
            contentItem: RowLayout {
                Image {
                    visible: !panel.audio
                    Layout.preferredHeight: 38
                    Layout.preferredWidth: 50
                    source: row.modelData.thumb
                    fillMode: Image.PreserveAspectFit
                    asynchronous: true
                }
                Label {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    text: row.modelData.name
                    textFormat: Text.PlainText
                    elide: Text.ElideRight
                }
                Label { text: row.modelData.count; rightPadding: 10 }
            }
            onClicked: {
                panel.selected = index
                list.forceActiveFocus()
            }
            onDoubleClicked: panel.host.command("open", true)
            TapHandler {
                acceptedButtons: Qt.RightButton
                onTapped: {
                    panel.selected = row.index
                    context.popup()
                }
            }
        }
    }
    TextField {
        id: nameField
        Layout.fillWidth: true
        visible: false
        selectByMouse: true
        placeholderText: KI18n.i18n("Name:")
        Keys.onEscapePressed: visible = false
        onAccepted: {
            if (text.trim() && text.trim() !== panel.current?.name)
                panel.host.command("rename", text)
            visible = false
        }
    }
    Item {
        Layout.fillWidth: true
        Layout.preferredHeight: Math.min(144, panel.height / 3)
        visible: !panel.audio && (!!preview.source.toString() || !!image.source.toString())
        Image {
            id: image
            anchors.fill: parent
            source: panel.current?.thumb ?? ""
            fillMode: Image.PreserveAspectFit
            visible: preview.status !== AnimatedImage.Ready
        }
        AnimatedImage {
            id: preview
            anchors.fill: parent
            source: panel.current?.preview ?? ""
            fillMode: Image.PreserveAspectFit
            playing: visible && !panel.audio
        }
    }
    RowLayout {
        Layout.fillWidth: true
        spacing: 1
        Wunjo.SettingsIconButton {
            symbol: "document-import"
            label: KI18n.i18n("Import a set from another project")
            enabled: !panel.running && !!panel.plugin
            onClicked: importFile.open()
        }
        Wunjo.SettingsIconButton {
            symbol: "document-edit"
            label: KI18n.i18n("Rename set…")
            enabled: !!panel.current && !panel.running
            onClicked: panel.rename()
        }
        Wunjo.SettingsIconButton {
            symbol: "document-export"
            label: KI18n.i18n("Export set…")
            enabled: !!panel.current
            onClicked: panel.exportSet()
        }
        Wunjo.SettingsIconButton {
            symbol: "edit-delete"
            label: KI18n.i18n("Delete set")
            enabled: !!panel.current && !panel.running
            onClicked: panel.host.command("delete", true)
        }
        Listen {
            path: panel.current?.source ?? ""
            label: KI18n.i18n("Listen to the selected track")
            onClicked: panel.host.command("open", true)
        }
        Item { Layout.fillWidth: true }
        Button {
            text: KI18n.i18n("Back to effects")
            onClicked: panel.host.command("close", true)
        }
    }
    EditorMenu {
        id: context
        popupType: Popup.Window
        MenuItem { text: KI18n.i18n("Rename set…"); enabled: !panel.running; icon.name: "document-edit"; onTriggered: panel.rename() }
        MenuItem { text: KI18n.i18n("Export set…"); icon.name: "document-export"; onTriggered: panel.exportSet() }
    }
    Dialogs.FileDialog {
        id: sourceFile
        title: panel.chooseLabel
        nameFilters: panel.filters
        onAccepted: panel.host.command("source", selectedFile)
    }
    Dialogs.FileDialog {
        id: importFile
        title: KI18n.i18n("Import a set")
        nameFilters: [KI18n.i18n("Sets (*.json)"), KI18n.i18n("All files (*)")]
        onAccepted: panel.host.command("import", selectedFile)
    }
    Dialogs.FileDialog {
        id: exportFile
        title: KI18n.i18n("Export set")
        fileMode: Dialogs.FileDialog.SaveFile
        nameFilters: [KI18n.i18n("Sets (*.json)")]
        defaultSuffix: "json"
        onAccepted: panel.host.command("export", selectedFile)
    }
}
