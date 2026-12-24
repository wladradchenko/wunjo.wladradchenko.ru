// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Templates as T
import QtQuick.Layouts
import org.kde.ki18n

import org.kde.kirigami as Kirigami

ColumnLayout {
    id: root
    required property var panel
    property alias draft: input.text
    property var attachments: []
    property var modes: []
    property string currentMode
    property bool busy: false
    property bool recording: false
    property bool transcribing: false
    readonly property var suggestions: panel.backend.suggestions(draft)

    function focusInput() {
        input.editor.forceActiveFocus()
    }

    function submit() {
        if (busy)
            panel.controller.stop()
        else if (draft.trim().length || attachments.length)
            panel.controller.submit(draft.trim())
    }

    // Only replace the last plugin prefix while it is still intact.
    property string promptPrefix: ""
    property string promptHint: ""
    onDraftChanged: {
        if (promptPrefix && !draft.startsWith(promptPrefix))
            promptPrefix = ""
    }

    function preparePluginPrompt(text: string, hint: string) {
        const field = input.editor
        const prefix = text.trim() + " "
        if (promptPrefix !== prefix) {
            if (promptPrefix)
                field.remove(0, promptPrefix.length)
            field.insert(0, prefix)
            promptPrefix = prefix
        }
        promptHint = hint
        field.cursorPosition = field.length
        focusInput()
    }

    function insertTranscript(text: string) {
        const field = input.editor
        const pos = field.selectionStart
        field.remove(pos, field.selectionEnd)
        field.insert(pos, (pos && !/\s/.test(field.text[pos - 1]) ? " " : "") + text)
        field.forceActiveFocus()
    }

    ListView {
        id: matches
        objectName: "chatSuggestions"
        visible: count > 0
        Layout.fillWidth: true
        Layout.preferredHeight: 36 * Math.min(count, Math.max(2, Math.floor(root.panel.height / 130)))
        clip: true
        model: root.suggestions
        ScrollBar.vertical: ScrollBar {}
        delegate: ItemDelegate {
            id: suggestion
            background: Rectangle { radius: 6; color: suggestion.hovered ? root.panel.surface : "transparent" }
            required property var modelData
            width: matches.width - 20
            height: 36
            enabled: !!modelData.action && modelData.action.enabled
            horizontalPadding: 8
            contentItem: RowLayout {
                Label {
                    Layout.fillWidth: true
                    text: suggestion.modelData.name
                    textFormat: Text.PlainText
                    elide: Text.ElideRight
                }
                Label { text: suggestion.modelData.shortcut; opacity: 0.75 }
            }
            onClicked: {
                const action = modelData.action
                root.panel.forceActiveFocus()
                root.panel.backend.triggerSuggestion(action)
                root.draft = ""
            }
        }
    }

    ChatCommands {
        id: commands
        panel: root.panel
        parent: inputFrame
    }

    // The neighbouring monitor is a native window above the Quick overlay.
    component ComposerHint: ToolTip {
        required property T.AbstractButton button
        parent: button
        popupType: Popup.Window
        visible: button.hovered && !button.down && !commands.visible
        delay: 400
        text: button.Accessible.name
        implicitWidth: Math.min(360, Math.ceil(implicitContentWidth) + leftPadding + rightPadding + 1)
    }

    component ComposerButton: SettingsIconButton {
        id: action
        ToolTip.visible: false
        ComposerHint { button: action }
    }

    Label {
        id: hintLabel
        objectName: "pluginPromptHint"
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        Layout.leftMargin: 8
        Layout.rightMargin: 8
        visible: root.promptHint.length > 0 && root.promptPrefix.length > 0 && !root.draft.slice(root.promptPrefix.length).trim()
        text: root.promptHint
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
        color: root.panel.palette.windowText
    }

    Frame {
        id: inputFrame
        objectName: "mentionDropTarget"
        DropArea {
            id: mentions
            parent: inputFrame
            anchors.fill: parent
            z: 10
            keys: ["text/producerslist", "text/wunjo-motion", "text/wunjo-scene3d"]
            onDropped: drop => {
                for (const [mime, kind] of [["text/wunjo-motion", "motion"], ["text/wunjo-scene3d", "scene3d"], ["text/producerslist", "bin"]]) {
                    if (!drop.formats.includes(mime)) continue
                    const ids = drop.getDataAsString(mime).split(";").filter(id => id && !id.startsWith("#"))
                    if (ids.length) {
                        root.panel.controller.insertReferences(kind, ids)
                        drop.accept(Qt.CopyAction)
                    }
                    break
                }
            }
            Rectangle {
                anchors.fill: parent
                visible: mentions.containsDrag
                radius: 13
                color: Qt.alpha(root.panel.palette.link, .12)
                border.color: root.panel.palette.link
            }
        }
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        padding: 0
        bottomPadding: 6
        topPadding: files.visible ? 9 : 3
        background: Rectangle {
            objectName: "composerBackground"
            radius: 13
            color: root.panel.surface
            border.color: input.editor.activeFocus ? root.panel.palette.link : root.panel.divider
        }
        contentItem: ColumnLayout {
            spacing: 2
            Item {
                Layout.fillWidth: true
                Layout.leftMargin: 8
                Layout.rightMargin: 8
                Layout.preferredHeight: 54 + (fileBar.visible ? 14 : 0)
                visible: files.count > 0
                ListView {
                    id: files
                    objectName: "chatAttachments"
                    width: parent.width
                    height: 54
                    orientation: ListView.Horizontal
                    model: root.attachments
                    spacing: 6
                    clip: true
                    ScrollBar.horizontal: ScrollBar {
                        id: fileBar
                        parent: files.parent
                        anchors.left: files.left
                        anchors.right: files.right
                        anchors.top: files.bottom
                        anchors.topMargin: 3
                        height: 10
                    }
                    delegate: Rectangle {
                        id: tile
                        required property string modelData
                        readonly property var file: root.panel.backend.attachment(modelData)
                        height: 54
                        width: height
                        color: root.panel.palette.window
                        radius: 4
                        ToolTip.visible: tileHover.hovered
                        ToolTip.text: modelData
                        HoverHandler { id: tileHover }
                        Image {
                            id: thumbnail
                            anchors.fill: parent
                            source: tile.file.thumbnail
                            sourceSize: Qt.size(108, 108)
                            asynchronous: true
                            fillMode: Image.PreserveAspectCrop
                        }
                        Kirigami.Icon {
                            visible: thumbnail.status !== Image.Ready
                            anchors.centerIn: parent
                            width: 16
                            height: 16
                            source: tile.file.icon
                            color: root.panel.palette.windowText
                            isMask: true
                        }
                        SettingsIconButton {
                            objectName: "removeAttachment"
                            anchors.right: parent.right
                            width: 21
                            height: 21
                            symbol: "window-close"
                            label: KI18n.i18n("Remove %1", tile.file.name)
                            background: Rectangle { radius: 5; color: root.panel.palette.window }
                            onClicked: root.panel.controller.removeFile(tile.modelData)
                        }
                    }
                }
            }
            ChatTextArea {
                id: input
                Layout.leftMargin: 4
                Layout.rightMargin: 4
                grow: true
                framed: false
                editor.objectName: "chatInput"
                editor.Accessible.description: hintLabel.visible ? hintLabel.text : ""
                placeholderText: root.panel.sceneMode ? KI18n.i18n("Describe the scene…")
                    : root.panel.motionMode ? KI18n.i18n("Describe the animation…") : KI18n.i18n("Ask Wunjo…")
                onSubmitted: root.submit()
            }
            RowLayout {
                readonly property real size: Math.max(20, Math.min(32, Math.floor((root.width - 12) / 4)))
                id: actions
                Layout.leftMargin: 3
                Layout.rightMargin: 3
                spacing: 1
                SettingsActionButton {
                    id: commandsButton
                    objectName: "chatCommands"
                    icon.name: "adjustlevels"
                    text: KI18n.i18n("Commands")
                    flat: true
                    Layout.preferredWidth: root.width < 265 ? actions.size : implicitWidth
                    implicitHeight: actions.size
                    horizontalPadding: display === AbstractButton.IconOnly ? 0 : 10
                    display: root.width < 265 ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
                    Accessible.name: KI18n.i18n("Commands and settings")
                    ComposerHint { button: commandsButton; x: 0 }
                    onClicked: commands.open()
                }
                ComposerButton {
                    implicitWidth: actions.size
                    implicitHeight: actions.size
                    symbol: "mail-attachment"
                    label: KI18n.i18n("Attach files for the assistant to work on")
                    onClicked: root.panel.controller.chooseAttachments()
                }
                ComposerButton {
                    objectName: "chatVoice"
                    implicitWidth: actions.size
                    implicitHeight: actions.size
                    symbol: root.recording ? "media-playback-stop" : "audio-input-microphone"
                    enabled: !root.transcribing
                    label: root.recording ? KI18n.i18n("Stop recording") : root.transcribing ? KI18n.i18n("Transcribing…") : KI18n.i18n("Voice input (Whisper)")
                    onClicked: root.panel.controller.toggleVoice()
                }
                Label {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    elide: Text.ElideRight
                    text: root.transcribing ? KI18n.i18n("Transcribing…") : root.recording ? KI18n.i18n("Stop recording") : ""
                }
                ComposerButton {
                    objectName: "chatSend"
                    implicitWidth: actions.size
                    implicitHeight: actions.size
                    symbol: root.busy ? "media-playback-stop" : "arrow-up"
                    label: root.busy ? KI18n.i18n("Stop the assistant") : KI18n.i18n("Send (Enter)")
                    palette.windowText: root.panel.palette.window
                    background: Rectangle {
                        radius: width / 2
                        color: root.busy ? Kirigami.Theme.negativeTextColor : root.panel.palette.link
                    }
                    onClicked: root.submit()
                }
            }
        }
    }
}
