// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

import org.kde.kirigami as Kirigami
import QtQuick.Dialogs as Dialogs

ColumnLayout {
    id: root
    required property var panel
    readonly property bool loops: panel.page === ChatPanel.Loops
    readonly property bool motion: panel.motionMode && !loops
    onMotionChanged: {
        selected = ""
        editing = false
        refresh()
    }
    property var documents: []
    property string selected
    property string original
    property string error
    property bool editing: false

    function refresh() {
        if (visible)
            documents = motion ? panel.backend.motionSkills() : panel.backend.documents(loops)
        if (!documents.some(item => item.name === selected))
            selected = ""
    }
    function edit(name: string) {
        original = name
        title.text = name
        body.text = name ? panel.backend.readDocument(loops, name) : ""
        error = ""
        editing = true
        title.forceActiveFocus()
    }
    function save() {
        if (!panel.backend.saveDocument(loops, original, title.text, body.text)) {
            error = KI18n.i18n("Could not save the document. Check the name and try again.")
            return
        }
        selected = title.text.trim()
        editing = false
    }

    onVisibleChanged: if (visible) refresh()
    onLoopsChanged: {
        selected = ""
        error = ""
        editing = false
        refresh()
    }
    Connections {
        target: root.panel.backend
        function onDocumentsChanged() { root.refresh() }
    }
    Dialogs.FileDialog {
        id: documentsDialog
        fileMode: Dialogs.FileDialog.OpenFiles
        options: Dialogs.FileDialog.DontUseNativeDialog
        title: root.loops ? KI18n.i18n("Import Loops") : KI18n.i18n("Import Skills")
        nameFilters: [KI18n.i18n("Text documents (*.md *.txt)")]
        onAccepted: {
            const failed = root.panel.backend.importDocuments(root.loops, selectedFiles)
            root.error = failed.length ? KI18n.i18n("Could not import %1", failed.join(", ")) : ""
        }
    }
    RowLayout {
        visible: !root.editing && !root.motion
        spacing: 4
        SettingsActionButton {
            objectName: "newDocument"
            icon.name: "list-add"
            flat: true
            Layout.minimumWidth: 34
            text: root.loops ? KI18n.i18n("New loop") : KI18n.i18n("New skill")
            onClicked: root.edit("")
        }
        Item { Layout.fillWidth: true }
        SettingsIconButton {
            symbol: "document-import"
            label: KI18n.i18n("Import from file…")
            onClicked: documentsDialog.open()
        }
        SettingsIconButton {
            objectName: "editDocument"
            symbol: "document-edit"
            label: KI18n.i18n("Edit")
            enabled: !!root.selected
            onClicked: root.edit(root.selected)
        }
        SettingsIconButton {
            symbol: "edit-delete"
            label: KI18n.i18n("Delete")
            enabled: !!root.selected
            onClicked: root.error = root.panel.backend.deleteDocument(root.loops, root.selected) ? "" : KI18n.i18n("Could not delete the document.")
        }
    }
    ListView {
        id: list
        visible: !root.editing
        Layout.fillHeight: true
        Layout.fillWidth: true
        Layout.minimumHeight: 0
        clip: true
        spacing: 2
        model: root.documents
        ScrollBar.vertical: ScrollBar { id: bar }
        delegate: ItemDelegate {
            id: row
            required property var modelData
            width: list.width - (bar.visible ? 14 : 0)
            padding: 6
            background: Rectangle {
                radius: 7
                color: row.highlighted || row.hovered || row.visualFocus ? Qt.alpha(root.panel.palette.link, 0.15)
                                                                         : row.modelData.selected ? root.panel.surface : "transparent"
            }
            highlighted: root.selected === modelData.name
            ToolTip.visible: hovered && ToolTip.text.length > 0
            ToolTip.delay: 400
            ToolTip.text: modelData.hint
            onClicked: root.selected = modelData.name
            onDoubleClicked: if (!root.motion) root.edit(modelData.name)
            contentItem: RowLayout {
                CheckBox {
                    objectName: "select-" + row.modelData.name
                    Accessible.name: row.modelData.name
                    checked: root.motion ? root.panel.motionGuides.includes(row.modelData.name) : !!row.modelData.selected
                    onClicked: {
                        root.selected = row.modelData.name
                        if (root.motion) {
                            const name = row.modelData.name
                            const rest = root.panel.motionGuides.filter(key => key !== name)
                            root.panel.motionGuides = checked ? rest.concat([name]) : rest
                            return
                        }
                        root.panel.backend.selectDocument(root.loops, row.modelData.name, checked)
                    }
                }
                Kirigami.Icon {
                    visible: !!row.modelData.icon
                    source: row.modelData.icon || ""
                    Layout.preferredWidth: 16
                    Layout.preferredHeight: 16
                    color: row.palette.windowText
                    isMask: true
                }
                Label {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    text: root.motion ? row.modelData.name + "\n" + row.modelData.hint : row.modelData.name
                    font.italic: !!row.modelData.builtin
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                }
            }
        }
    }
    ColumnLayout {
        visible: root.editing
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumHeight: 0
        Label {
            text: root.original ? (root.loops ? KI18n.i18n("Edit Loop") : KI18n.i18n("Edit Skill")) : (root.loops ? KI18n.i18n("New Loop") : KI18n.i18n("New Skill"))
            font.weight: Font.DemiBold
        }
        SettingsField { id: title; objectName: "documentName"; placeholderText: KI18n.i18n("Name") }
        ChatTextArea {
            id: body
            editor.objectName: "documentText"
            Layout.fillHeight: true
            Layout.minimumHeight: 32
            placeholderText: root.loops ? KI18n.i18n("Describe the pipeline step by step: what to produce and which tools or plugins to use at every stage…")
                                        : KI18n.i18n("Describe how the assistant should work…")
        }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            SettingsActionButton {
                objectName: "saveDocument"
                text: KI18n.i18n("Save")
                enabled: title.text.trim().length > 0
                onClicked: root.save()
            }
            SettingsActionButton {
                objectName: "cancelDocument"
                text: KI18n.i18n("Cancel")
                onClicked: {
                    root.editing = false
                    root.error = ""
                }
            }
        }
    }
    SettingsNotice { text: root.error; visible: !!text; warning: true; showIcon: false }
}
