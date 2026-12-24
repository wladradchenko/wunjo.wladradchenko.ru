// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Control {
    id: root
    implicitWidth: 320
    required property var backend
    required property var messages
    property var projectMonitor
    property var binPanel
    readonly property var frame: Window.window
    readonly property bool inspecting: visible && !!frame?.inspectorGroup?.chatInspecting
    property string title
    property int page: ChatPanel.Conversation
    enum Page { Conversation, History, Skills, Loops, Models }
    property bool hintDismissed: false
    property bool thinking: false
    // The workspace chooses the default. The chip controls this conversation,
    // even when the user closes it without changing workspaces.
    property string workspaceMode: ""
    property string creationMode: ""
    readonly property bool motionLayout: workspaceMode === "motion"
    readonly property bool motionMode: creationMode === "motion"
    readonly property bool sceneMode: creationMode === "scene3d"
    onWorkspaceModeChanged: resetCreationMode()

    function resetCreationMode() {
        creationMode = workspaceMode
    }
    property var motionGuides: []
    readonly property string motionGuideNames: motionGuides.join(", ")
    onMotionModeChanged: motionGuides = []

    function prepareMention() {
        showConversation()
        composer.focusInput()
    }

    function prepareScene3D() {
        creationMode = "scene3d"
        showConversation()
        composer.focusInput()
    }

    function prepareMotion() {
        creationMode = "motion"
        showConversation()
        composer.focusInput()
    }
    property string allowance
    property var answers: ({})
    property var models: []
    property string registryStatus
    property string playing
    property alias draft: composer.draft
    property alias attachments: composer.attachments
    property alias busy: composer.busy
    property alias recording: composer.recording
    property alias transcribing: composer.transcribing
    property alias modes: composer.modes
    property alias currentMode: composer.currentMode

    required property var controller
    readonly property color secondary: Qt.tint(palette.window, Qt.alpha(palette.windowText, 0.74))
    readonly property color divider: Qt.alpha(palette.windowText, 0.13)
    readonly property color surface: Qt.tint(palette.window, Qt.alpha(palette.windowText, 0.065))
    readonly property color popupColor: palette.window.hslLightness < 0.5 ? Qt.lighter(surface, 1.22) : palette.window
    property int pluginRevision: 0

    function refreshPlugins() {
        pluginRevision++
        if (page === ChatPanel.Models)
            models = backend.models()
    }

    function focusCard(cardId: string) {
        thread.focusCard(cardId)
    }

    function showModels() {
        models = backend.models()
        page = ChatPanel.Models
        controller.refreshRegistry()
    }

    function showConversation() {
        page = ChatPanel.Conversation
        thread.followLatest()
    }

    function startNewSession() {
        thread.advanceSuggestions()
        controller.startNewSession()
    }

    function preparePluginPrompt(text: string, hint: string) {
        creationMode = ""
        showConversation()
        composer.preparePluginPrompt(text, hint)
    }

    function prepareEdit(text: string) {
        if (!composer.draft.length) composer.insertTranscript(text)
    }

    function insertTranscript(text: string) {
        composer.insertTranscript(text)
    }

    readonly property bool narrow: width < 224
    leftPadding: narrow ? 4 : 10
    rightPadding: leftPadding
    clip: true
    bottomPadding: 9
    topPadding: 8
    background: Rectangle { color: root.palette.window }
    contentItem: ColumnLayout {
        spacing: root.narrow ? 4 : 9
        RowLayout {
            spacing: 4
            Layout.alignment: Qt.AlignHCenter
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                visible: root.width >= 164
                text: root.title || KI18n.i18n("New chat")
                font.weight: Font.DemiBold
                font.pixelSize: 15
                leftPadding: 4
                textFormat: Text.PlainText
                elide: Text.ElideRight
                ToolTip.visible: truncated && titleHover.hovered
                ToolTip.text: text
                HoverHandler { id: titleHover }
            }
            SettingsIconButton {
                symbol: "list-add"
                label: KI18n.i18n("New chat")
                onClicked: root.startNewSession()
            }
            SettingsIconButton {
                objectName: "chatHistory"
                symbol: "document-open-recent"
                label: KI18n.i18n("Chat history")
                checked: root.page === ChatPanel.History
                onClicked: root.page = root.page === ChatPanel.History ? ChatPanel.Conversation : ChatPanel.History
            }
        }
        Item {
            Layout.fillWidth: true
            Layout.preferredHeight: 34
            Rectangle {
                width: parent.width
                height: 1
                anchors.bottom: parent.bottom
                color: root.divider
            }
            RowLayout {
                anchors.fill: parent
                spacing: 0
                Repeater {
                    model: [KI18n.i18n("Chat"), KI18n.i18n("Skills"), KI18n.i18n("Loops")]
                    delegate: UnderlineTabButton {
                        required property int index
                        required property string modelData
                        readonly property int destination: [ChatPanel.Conversation, ChatPanel.Skills, ChatPanel.Loops][index]
                        objectName: "chatTab" + index
                        text: modelData
                        icon.name: root.narrow ? ["text-plain", "tools-wizard", "view-refresh"][index] : ""
                        display: root.narrow ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
                        implicitWidth: root.narrow ? 26 : Math.max(50, implicitContentWidth + 16)
                        Layout.fillWidth: root.narrow
                        Layout.minimumWidth: 0
                        leftPadding: 6
                        rightPadding: 6
                        checkable: false
                        autoExclusive: false
                        checked: root.page === destination
                        font.weight: checked ? Font.DemiBold : Font.Normal
                        onClicked: root.page = destination
                    }
                }
                Item { visible: !root.narrow; Layout.fillWidth: true }
                SettingsActionButton {
                    objectName: "chatTab3"
                    text: KI18n.i18n("Plugins")
                    flat: true
                    icon.name: "view-grid"
                    horizontalPadding: 6
                    Layout.minimumWidth: 24
                    Layout.preferredWidth: root.narrow ? 26 : implicitWidth
                    display: root.width < 295 ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
                    ToolTip.visible: hovered
                    ToolTip.text: text
                    onClicked: root.controller.showPlugins()
                }
            }
        }
        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 0
            Layout.minimumWidth: 0
            currentIndex: root.page === ChatPanel.Conversation ? 0
                        : root.page === ChatPanel.History || root.page === ChatPanel.Models ? 1 : 2
            ChatMessages { id: thread; panel: root }
            ChatPicker { panel: root }
            ChatGuidance { panel: root }
        }
        SettingsNotice {
            visible: root.allowance.length > 0
            showIcon: false
            warning: true
            text: root.allowance
            actionText: KI18n.i18n("Revoke")
            onActionTriggered: root.controller.revoke()
        }
        Frame {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            padding: 10
            rightPadding: 5
            visible: !root.hintDismissed && info.text.length > 0 && root.height > implicitHeight + 180
            background: Rectangle {
                radius: 9
                color: Qt.alpha(root.palette.link, 0.09)
            }
            contentItem: RowLayout {
                spacing: 4
                Label {
                    id: info
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    wrapMode: Text.Wrap
                    text: {
                        switch (root.page) {
                        case ChatPanel.Skills: return root.motionMode
                            ? KI18n.i18n("Motion selects guides for each request. Check any you want it to always use in this mode.")
                            : KI18n.i18n("Skills are simple instructions that tell the assistant how to work in this project.")
                        case ChatPanel.Loops: return KI18n.i18n("A loop is a set of steps the assistant follows to complete a task using the tools or plugins you choose.")
                        default: return ""
                        }
                    }
                }
                SettingsIconButton {
                    objectName: "dismissHint"
                    Layout.alignment: Qt.AlignTop
                    implicitHeight: 24
                    implicitWidth: 24
                    label: KI18n.i18n("Close")
                    symbol: "window-close"
                    onClicked: root.hintDismissed = true
                }
            }
        }
        RowLayout {
            visible: root.motionMode || root.sceneMode
            Layout.fillWidth: true
            SettingsActionButton {
                objectName: root.sceneMode ? "sceneModeChip" : "motionModeChip"
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                alignToStart: true
                flat: true
                checked: true
                icon.name: root.sceneMode ? "scene-3d" : "motion_path_animations"
                accentIcon: root.sceneMode
                text: root.sceneMode ? KI18n.i18n("3D Scene") : KI18n.i18n("Motion Graphics")
                onClicked: {
                    if (root.sceneMode)
                        root.prepareScene3D()
                    else
                        root.page = root.page === ChatPanel.Skills ? ChatPanel.Conversation : ChatPanel.Skills
                }
            }
            SettingsIconButton {
                objectName: root.sceneMode ? "exitSceneMode" : "exitMotionMode"
                symbol: "window-close"
                label: root.sceneMode ? KI18n.i18n("Exit 3D Scene") : KI18n.i18n("Exit Motion Graphics")
                onClicked: {
                    root.creationMode = ""
                    root.showConversation()
                    composer.focusInput()
                }
            }
        }
        ChatComposer {
            id: composer
            panel: root
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            visible: root.page === ChatPanel.Conversation
        }
    }
}
