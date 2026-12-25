// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

import org.kde.kirigami as Kirigami

Item {
    id: root
    required property var panel
    property bool following: true

    function scrollToLatest() {
        if (following) list.positionViewAtEnd()
    }

    function followLatest() {
        following = true
        Qt.callLater(scrollToLatest)
    }

    function advanceSuggestions() {
        start.offsets = Object.assign({}, start.nextOffsets)
        start.contentY = 0
    }

    function focusCard(cardId: string) {
        followLatest()
        Qt.callLater(() => {
            list.forceLayout()
            const row = list.itemAtIndex(list.count - 1)
            if (row?.toolId === cardId && row.item) {
                row.item.focusPrompt()
                if (row.height > list.height) {
                    following = false
                    list.positionViewAtIndex(list.count - 1, ListView.Beginning)
                }
            }
        })
    }

    Flickable {
        id: start
        objectName: "chatQuickActions"
        anchors.fill: parent
        visible: list.count === 0 && !root.panel.thinking && !root.panel.busy && !root.panel.draft && !root.panel.attachments.length
        readonly property var timeline: root.panel.projectMonitor?.timeline
        readonly property var context: timeline?.chatContext ?? ({})
        readonly property var choices: context.choices ?? []
        readonly property var addClip: choices.find(item => item.command?.objectName === "add_clip")
        readonly property bool creating: root.panel.motionMode || !!root.panel.sceneMode
        readonly property bool editing: !context.selected && !!root.panel.binPanel?.hasMedia
        readonly property bool offerImport: !editing && !context.selected && !!addClip
        // Keep only positions across context changes. The timeline recreates
        // the actions and their clip-specific callbacks on each selection.
        property var offsets: ({})
        property var nextOffsets: ({})
        readonly property var page: {
            const group = context.selected ? context.target || "selection" : "empty"
            const candidates = (context.choices ?? []).filter(item => item.command?.objectName !== "add_clip")
            const total = candidates.length
            const limit = context.selected ? 4 : offerImport ? 1 : 2
            if (total <= limit) return { items: candidates, more: false }
            // Balance pages so seven actions give 4 + 3 and six give 3 + 3.
            // Only start another cycle after the last unseen action.
            const offset = (offsets[group] ?? 0) % total
            const remaining = total - offset
            const pages = Math.ceil(remaining / limit)
            const count = Math.max(limit - 1, Math.ceil(remaining / pages))
            const items = []
            for (let i = 0; i < count; ++i)
                items.push(candidates[(offset + i) % total])
            const example = items.findIndex(item => !!item.example?.image)
            if (example > 0) items.unshift(items.splice(example, 1)[0])
            return { items, group, more: true, next: (offset + count) % total }
        }
        // Advance only contexts actually shown during this chat.
        readonly property var displayedPage: visible && !start.creating ? page : null
        onDisplayedPageChanged: {
            if (displayedPage?.more) nextOffsets[displayedPage.group] = displayedPage.next
        }
        function showOthers() {
            const updated = Object.assign({}, offsets)
            updated[page.group] = page.next
            offsets = updated
            contentY = 0
        }
        readonly property real cardsBottom: cards.y + cards.implicitHeight
        contentHeight: cardsBottom + (cardsBottom > height ? 12 : 0)
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        ScrollBar.vertical: ScrollBar { width: 6 }
        onContextChanged: contentY = 0
        Column {
            id: cards
            y: 16
            anchors.horizontalCenter: parent.horizontalCenter
            width: Math.max(0, Math.min(400, start.width - 14))
            spacing: 8
            RowLayout {
                width: parent.width
                spacing: 4
                Label {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    bottomPadding: others.visible ? 0 : 5
                    text: root.panel.sceneMode ? KI18n.i18n("What 3D scene would you like to create?")
                          : root.panel.motionMode ? KI18n.i18n("What would you like to animate?") : start.context.name || (start.context.selected ? KI18n.i18n("Plugins")
                          : start.editing ? KI18n.i18n("What would you like to edit?") : KI18n.i18n("What would you like to create?"))
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                    maximumLineCount: 2
                    elide: Text.ElideMiddle
                    font.weight: Font.DemiBold
                    font.pixelSize: others.visible ? 15 : 16
                    HoverHandler { id: titleHover }
                    ToolTip.visible: titleHover.hovered && truncated
                    ToolTip.text: text
                }
                SettingsActionButton {
                    id: others
                    objectName: "chatOtherActions"
                    visible: !start.creating && start.page.more
                    flat: true
                    horizontalPadding: 5
                    icon.name: "view-refresh"
                    text: KI18n.i18nc("Show another set of chat suggestions", "Others")
                    display: cards.width < 270 ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
                    Layout.maximumWidth: Math.max(34, cards.width * 0.36)
                    font.pixelSize: 12
                    ToolTip.visible: hovered
                    ToolTip.text: KI18n.i18n("Show other actions")
                    Accessible.name: ToolTip.text
                    onClicked: start.showOthers()
                }
            }
            component Choice: PluginActionCard {
                property string preview: ""
                width: cards.width
                featured: false
                divider: root.panel.divider
                enabled: true
                entry: ({ example: preview ? { image: "qrc:/previews/" + preview + ".jpg",
                                              video: "qrc:/previews/" + preview + ".webm" } : {} })
            }
            Choice {
                objectName: "chatMotion"
                preview: "motion"
                visible: !start.creating && !start.context.selected
                icon.name: "motion_path_animations"
                text: KI18n.i18n("Create motion graphics")
                onClicked: root.panel.prepareEdit(KI18n.i18n("Create a 5-second animated intro for this project in Wunjo Motion. Render it and place it at the start of the timeline."))
            }
            Choice {
                objectName: "chatEditDraft"
                preview: "cut"
                visible: !start.context.selected && !start.creating
                text: KI18n.i18n("Make a 15-second video")
                icon.name: "edit-cut"
                palette.buttonText: root.palette.link
                onClicked: root.panel.prepareEdit(start.editing ? KI18n.i18n("Make a 15-second video from the clips in this project.")
                    : KI18n.i18n("Help me make a 15-second video. Ask which clips to import first."))
            }
            Choice {
                objectName: "chatAddClip"
                visible: start.offerImport && !start.creating
                text: start.addClip?.label ?? ""
                icon.name: "list-add"
                onClicked: start.timeline?.triggerChatAction(start.addClip.command, this)
            }
            Label {
                width: cards.width
                visible: start.creating
                wrapMode: Text.Wrap
                text: root.panel.sceneMode ? KI18n.i18n("Describe the movement, camera and duration.")
                    : KI18n.i18n("Describe a title, chart or animation. Include the text, duration and style.")
            }
            Repeater {
                model: start.creating ? [] : start.page.items
                delegate: PluginActionCard {
                    required property var modelData
                    required property int index
                    objectName: "chatChoice" + index
                    width: cards.width
                    entry: modelData
                    divider: root.panel.divider
                    featured: index === 0
                    onClicked: start.timeline?.triggerChatAction(modelData.command, this)
                }
            }
        }
    }

    ListView {
        id: list
        objectName: "chatThread"
        visible: !start.visible
        anchors.fill: parent
        anchors.rightMargin: bar.visible ? 14 : 0
        spacing: 10
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        model: root.panel.messages
        onCountChanged: root.followLatest()
        onContentHeightChanged: if (root.following && !moving) Qt.callLater(root.scrollToLatest)
        onHeightChanged: if (root.following) Qt.callLater(root.scrollToLatest)
        onMovementStarted: root.following = false
        onMovementEnded: root.following = atYEnd
        ScrollBar.vertical: ScrollBar {
            id: bar
            parent: root
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            width: 10
            onPressedChanged: root.following = !pressed && list.atYEnd
        }
        footer: Label {
            visible: root.panel.thinking
            height: visible ? Math.ceil(contentHeight) + topPadding + bottomPadding : 0
            width: list.width
            padding: 8
            wrapMode: Text.Wrap
            text: KI18n.i18n("Assistant is thinking…")
            opacity: 0.8
        }
        delegate: Loader {
            id: row
            required property int kind
            required property string text
            required property int author
            required property string toolId
            required property string toolName
            required property int toolProgress
            required property int toolStatus
            required property var payload
            width: list.width
            sourceComponent: [bubble, tool, generator, question][kind] || bubble

            Component {
                id: bubble
                Item {
                    id: bubbleBody
                    readonly property bool user: row.author === 0
                    readonly property bool error: row.author === 2
                    implicitHeight: message.implicitHeight + (user || error ? 20 : 8) + (copyReply.visible ? copyReply.height : 0)
                    Rectangle {
                        id: bubbleBackground
                        visible: bubbleBody.user || bubbleBody.error
                        width: bubbleBody.user ? Math.min(parent.width * 0.9, message.contentWidth + 26) : parent.width
                        height: parent.height
                        anchors.right: parent.right
                        radius: 13
                        bottomRightRadius: bubbleBody.user ? 3 : radius
                        color: Qt.alpha(bubbleBody.error ? Kirigami.Theme.negativeTextColor : root.panel.palette.link, 0.16)
                    }
                    TextEdit {
                        id: message
                        objectName: "chatMessage"
                        readonly property bool reply: row.author === 1
                        readonly property string sourceText: row.text
                        function formatReply() {
                            if (reply) root.panel.backend.formatReply(textDocument, sourceText)
                        }
                        Component.onCompleted: Qt.callLater(formatReply)
                        onSourceTextChanged: Qt.callLater(formatReply)
                        width: bubbleBody.user ? Math.max(0, parent.width * 0.9 - 26) : Math.max(0, parent.width - (bubbleBody.error ? 26 : 8))
                        x: bubbleBody.user ? bubbleBackground.x + 13 : bubbleBody.error ? 13 : 4
                        y: reply ? 4 : 10
                        text: reply ? "" : sourceText
                        color: root.panel.palette.windowText
                        selectedTextColor: root.panel.palette.highlightedText
                        selectionColor: root.panel.palette.highlight
                        readOnly: true
                        textFormat: reply ? TextEdit.RichText : TextEdit.PlainText
                        onLinkActivated: link => {
                            if (reply && /^https?:\/\//i.test(link))
                                Qt.openUrlExternally(link)
                        }
                        selectByMouse: true
                        wrapMode: TextEdit.Wrap
                    }
                    SettingsActionButton {
                        id: copyReply
                        objectName: "chatCopyReply"
                        visible: message.reply && message.length > 0
                        anchors.top: message.bottom
                        anchors.topMargin: 4
                        flat: true
                        horizontalPadding: 4
                        alignToStart: true
                        icon.name: copied.running ? "dialog-ok-apply" : "edit-copy"
                        text: copied.running ? KI18n.i18n("Copied") : KI18n.i18n("Copy")
                        onClicked: {
                            root.panel.backend.copyReply(message.textDocument)
                            copied.restart()
                        }
                        Timer { id: copied; interval: 1500 }
                    }
                }
            }
            Component {
                id: tool
                ChatCard {
                    id: toolCard
                    property bool expanded: false
                    contentItem: ColumnLayout {
                        spacing: 6
                        RowLayout {
                            Kirigami.Icon {
                                Layout.preferredWidth: 16
                                Layout.preferredHeight: 16
                                Layout.alignment: toolCard.expanded ? Qt.AlignTop : Qt.AlignVCenter
                                source: ["task-process-1", "dialog-ok-apply", "dialog-error"][row.toolStatus]
                                isMask: true
                                color: row.toolStatus === 2 ? Kirigami.Theme.negativeTextColor : root.panel.palette.windowText
                            }
                            Label {
                                id: toolTitle
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                maximumLineCount: toolCard.expanded ? 2147483647 : 2
                                elide: toolCard.expanded ? Text.ElideNone : Text.ElideRight
                                text: row.toolName
                                textFormat: Text.PlainText
                                wrapMode: Text.Wrap
                                font.weight: Font.DemiBold
                            }
                            Label {
                                visible: row.toolStatus === 0 && row.toolProgress >= 0
                                text: row.toolProgress + "%"
                            }
                            SettingsIconButton {
                                Layout.alignment: toolCard.expanded ? Qt.AlignTop : Qt.AlignVCenter
                                objectName: "foldTool-" + row.toolId
                                visible: toolCard.expanded || toolTitle.truncated || toolResult.truncated
                                symbol: toolCard.expanded ? "go-up" : "go-down"
                                label: toolCard.expanded ? KI18n.i18n("Collapse") : KI18n.i18n("Expand")
                                onClicked: {
                                    if (!toolCard.expanded) root.following = false
                                    toolCard.expanded = !toolCard.expanded
                                    if (!toolCard.expanded) Qt.callLater(() => root.following = list.atYEnd)
                                }
                            }
                        }
                        Label {
                            id: toolResult
                            objectName: "toolResult-" + row.toolId
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            maximumLineCount: toolCard.expanded ? 2147483647 : 2
                            elide: toolCard.expanded ? Text.ElideNone : Text.ElideRight
                            color: row.toolStatus === 2 ? Kirigami.Theme.negativeTextColor : root.panel.secondary
                            text: row.text.trim() || (row.toolStatus === 0 ? KI18n.i18n("Running…")
                                  : row.toolStatus === 1 ? KI18n.i18n("Done") : KI18n.i18n("Error"))
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                        }
                        ProgressBar {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            visible: row.toolStatus === 0
                            indeterminate: row.toolProgress < 0
                            value: Math.max(0, row.toolProgress) / 100
                            padding: 0
                            implicitHeight: 4
                            background: Rectangle { radius: 2; color: Qt.alpha(root.panel.palette.windowText, 0.16) }
                            contentItem: Item {
                                clip: true
                                Rectangle {
                                    radius: 2
                                    height: parent.height
                                    width: parent.width * (row.toolProgress < 0 ? 0.3 : Math.min(100, row.toolProgress) / 100)
                                    id: fill
                                    SequentialAnimation on x {
                                        running: row.toolStatus === 0 && row.toolProgress < 0
                                        loops: Animation.Infinite
                                        NumberAnimation { from: 0; to: Math.max(0, fill.parent.width - fill.width); duration: 800 }
                                        NumberAnimation { to: 0; duration: 800 }
                                        onStopped: fill.x = 0
                                    }
                                    color: root.panel.palette.link
                                }
                            }
                        }
                    }
                }
            }
            Component {
                id: question
                ChatCard {
                    id: prompt
                    readonly property bool answered: row.payload.answer !== undefined
                    contentItem: ColumnLayout {
                        spacing: 6
                        Label {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            text: row.text
                            textFormat: Text.PlainText
                            font.weight: Font.DemiBold
                            wrapMode: Text.Wrap
                        }
                        Flow {
                            id: options
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            spacing: 4
                            Repeater {
                                model: row.payload.options
                                delegate: SettingsActionButton {
                                    id: option
                                    required property var modelData
                                    objectName: "answer-" + modelData.id
                                    text: modelData.label
                                    enabled: !prompt.answered
                                    width: Math.min(options.width, Math.max(82, caption.implicitWidth + 20))
                                    height: Math.max(34, caption.contentHeight + 14)
                                    background: Rectangle {
                                        radius: 7
                                        color: Qt.alpha(root.panel.palette.windowText, option.hovered ? 0.16 : 0.085)
                                        border.color: option.visualFocus || option.hovered ? root.panel.palette.link : root.panel.divider
                                    }
                                    contentItem: Label {
                                        id: caption
                                        text: option.text
                                        textFormat: Text.PlainText
                                        horizontalAlignment: Text.AlignHCenter
                                        verticalAlignment: Text.AlignVCenter
                                        wrapMode: Text.Wrap
                                        color: root.panel.palette.windowText
                                        opacity: option.enabled ? 1 : 0.65
                                    }
                                    onClicked: root.panel.controller.answerQuestion(row.toolId, modelData.id, text)
                                }
                            }
                        }
                        Label {
                            visible: prompt.answered
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            text: row.payload.answer || KI18n.i18n("No answer")
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                        }
                    }
                }
            }
            Component {
                id: generator
                ChatGenerator {
                    panel: root.panel
                    cardId: row.toolId
                    title: row.toolName
                    payload: row.payload
                }
            }
        }
    }
}
