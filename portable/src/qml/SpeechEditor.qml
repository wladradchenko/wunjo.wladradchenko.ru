/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import QtQuick.Templates as Templates
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Control {
    id: root

    required property var backend
    readonly property alias transcriptDocument: editor.textDocument
    readonly property alias selectionStart: editor.selectionStart
    readonly property alias selectionEnd: editor.selectionEnd
    readonly property bool hasTranscript: backend.paragraphs.length > 0
    readonly property bool hasSelection: editor.selectedText.trim().length > 0 || backend.selectedParagraphs.length > 0
    readonly property int controlHeight: Math.max(30, Math.ceil(metrics.height) + 10)
    readonly property bool showLanguage: backend.whisper
    readonly property bool compactHeader: width < 315
    readonly property bool languageOnNextRow: availableWidth < settingsButton.implicitWidth + zoneBox.implicitWidth
                                              + transcribeButton.implicitWidth + languageBox.implicitWidth + 3 * header.columnSpacing
    property bool searchOpen: false
    property bool searchFound: true

    padding: 8
    SystemPalette { id: colors }
    FontMetrics { id: metrics; font: root.font }

    function clearSearch() {
        search.clear()
        searchFound = true
    }

    function toggleSearch() {
        if (!hasTranscript || backend.busy)
            return
        searchOpen = !searchOpen
        if (searchOpen) {
            search.forceActiveFocus(Qt.ShortcutFocusReason)
            search.selectAll()
        } else {
            editor.forceActiveFocus()
        }
    }

    function findNext() {
        if (searchOpen && search.text.length)
            searchFound = backend.findText(search.text, false, false)
    }

    function findPrevious() {
        if (searchOpen && search.text.length)
            searchFound = backend.findText(search.text, true, false)
    }

    function setEditorSelection(start: int, end: int, reveal: bool): void {
        if (start === end) {
            editor.deselect()
            editor.cursorPosition = end
        } else {
            editor.select(start, end)
        }
        if (reveal)
            Qt.callLater(revealCursor)
    }

    function revealCursor() {
        const caret = editor.cursorRectangle
        const top = caret.y - editor.topPadding
        const bottom = caret.y + caret.height + editor.bottomPadding
        if (top < transcript.contentY)
            transcript.contentY = Math.max(0, top)
        else if (bottom > transcript.contentY + transcript.height)
            transcript.contentY = Math.min(transcript.contentHeight - transcript.height, bottom - transcript.height)
    }

    function wordAt(point) {
        let position = editor.positionAt(point.x, point.y)
        let caret = editor.positionToRectangle(position)
        if (position > 0 && point.x < caret.x) {
            const previous = editor.positionToRectangle(position - 1)
            if (previous.y === caret.y && point.x >= previous.x) {
                --position
                caret = previous
            }
        }
        const next = editor.positionToRectangle(position + 1)
        if (point.y < caret.y || point.y >= caret.y + caret.height || point.x < caret.x || (next.y === caret.y && point.x >= next.x))
            return -1
        return position
    }

    background: Rectangle { color: colors.window }

    component SpeechTool: ToolButton {
        id: tool
        required property string symbol
        required property string label

        implicitWidth: 30
        implicitHeight: root.controlHeight
        Accessible.name: label
        ToolTip.text: label
        ToolTip.visible: hovered
        ToolTip.delay: 550

        contentItem: Item {
            Kirigami.Icon {
                anchors.centerIn: parent
                width: 16
                height: 16
                source: tool.symbol
                isMask: true
                color: tool.palette.buttonText
            }
        }
    }

    contentItem: ColumnLayout {
        spacing: 6

        GridLayout {
            id: header
            Layout.fillWidth: true
            columns: 4
            columnSpacing: 4
            rowSpacing: 5

            SpeechTool {
                id: settingsButton
                Layout.row: 0
                Layout.column: 0
                symbol: "application-menu"
                label: KI18n.i18n("Speech Recognition Settings")
                onClicked: settingsMenu.popup(this, 0, height)

                EditorMenu {
                    id: settingsMenu

                    EditorMenu {
                        id: modelMenu
                        title: KI18n.i18n("Speech Model")
                        enabled: root.backend.models.length > 0

                        Instantiator {
                            model: root.backend.models
                            delegate: MenuItem {
                                required property string modelData
                                text: root.backend.whisper ? modelData.charAt(0).toUpperCase() + modelData.slice(1) : modelData
                                checkable: true
                                checked: modelData === root.backend.selectedModel
                                enabled: !root.backend.busy
                                onTriggered: root.backend.selectModel(modelData)
                            }
                            onObjectAdded: (index, object) => modelMenu.insertItem(index, object)
                            onObjectRemoved: (index, object) => modelMenu.removeItem(object)
                        }
                    }

                    MenuItem {
                        text: KI18n.i18n("Translate to English")
                        checkable: true
                        checked: root.backend.translate
                        enabled: !root.backend.busy && root.backend.translationEnabled
                        onTriggered: root.backend.setTranslate(checked)
                    }
                    MenuSeparator {}
                    MenuItem {
                        text: KI18n.i18n("Configure Speech Recognition")
                        onTriggered: root.backend.configure()
                    }
                }
            }

            CheckBox {
                id: zoneBox
                Layout.row: 0
                Layout.column: 2
                Layout.fillWidth: !root.showLanguage || root.languageOnNextRow
                text: root.compactHeader ? KI18n.i18n("Zone only") : KI18n.i18n("Selected zone only")
                Accessible.name: KI18n.i18n("Selected zone only")
                implicitHeight: root.controlHeight
                checked: root.backend.zoneOnly
                enabled: !root.backend.busy
                onToggled: root.backend.setZoneOnly(checked)
            }

            Button {
                id: transcribeButton
                Layout.row: 0
                Layout.column: 3
                text: KI18n.i18n("Transcribe")
                implicitHeight: root.controlHeight
                enabled: root.backend.canTranscribe
                onClicked: root.backend.startRecognition()
            }
            EditorComboBox {
                id: languageBox
                Layout.row: root.languageOnNextRow ? 1 : 0
                Layout.column: root.languageOnNextRow ? 0 : 1
                Layout.columnSpan: root.languageOnNextRow ? 4 : 1
                visible: root.showLanguage
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                implicitHeight: root.controlHeight
                Accessible.name: KI18n.i18n("Language")
                model: root.backend.languages
                textRole: "name"
                currentIndex: root.backend.languageIndex
                enabled: root.backend.languageEnabled && !root.backend.busy
                onActivated: index => root.backend.selectLanguage(index)
            }
        }

        RowLayout {
            visible: root.backend.busy
            Layout.fillWidth: true
            spacing: 6

            ProgressBar {
                Layout.fillWidth: true
                from: 0
                to: 100
                value: root.backend.progress
                Accessible.name: KI18n.i18n("Speech recognition progress")
            }
            Label { text: KI18n.i18n("%1%", root.backend.progress) }
            SpeechTool {
                symbol: "process-stop"
                label: KI18n.i18n("Abort Recognition")
                onClicked: root.backend.abortRecognition()
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 2

            SpeechTool {
                symbol: "audio-volume-muted"
                label: KI18n.i18n("Remove non speech zones")
                enabled: root.hasTranscript && !root.backend.busy
                onClicked: root.backend.removeSilence()
            }
            SpeechTool {
                symbol: "bookmark-new"
                label: KI18n.i18n("Add marker for current selection")
                enabled: root.hasSelection && !root.backend.busy
                onClicked: root.backend.addBookmark()
            }
            SpeechTool {
                symbol: "edit-delete"
                label: KI18n.i18n("Delete selected text")
                enabled: root.hasSelection && !root.backend.busy
                onClicked: root.backend.deleteItem()
            }
            SpeechTool {
                symbol: "timeline-insert"
                label: KI18n.i18n("Export Text Edit")
                enabled: root.hasTranscript && !root.backend.busy
                onClicked: exportMenu.popup(this, 0, height)

                EditorMenu {
                    id: exportMenu
                    MenuItem {
                        text: KI18n.i18n("Create new sequence with edit")
                        icon.name: "list-add"
                        icon.color: palette.buttonText
                        onTriggered: root.backend.createSequence()
                    }
                    MenuItem {
                        text: KI18n.i18n("Insert selection in timeline")
                        icon.name: "timeline-insert"
                        icon.color: palette.buttonText
                        enabled: root.hasSelection
                        onTriggered: root.backend.insertToTimeline()
                    }
                    MenuSeparator {}
                    MenuItem {
                        text: KI18n.i18n("Save edited text in a playlist file")
                        icon.name: "document-save-as"
                        icon.color: palette.buttonText
                        onTriggered: {
                            playlistPath.text = root.backend.suggestedPlaylistPath()
                            exportPathDialog.open()
                        }
                    }
                }
            }
            Item { Layout.fillWidth: true }
            SpeechTool {
                symbol: "format-font-size-less"
                label: KI18n.i18n("Decrease Font Size")
                onClicked: root.backend.zoom(false)
            }
            SpeechTool {
                symbol: "format-font-size-more"
                label: KI18n.i18n("Increase Font Size")
                onClicked: root.backend.zoom(true)
            }
            SpeechTool {
                symbol: "edit-find"
                label: KI18n.i18n("Search in text")
                checkable: true
                checked: root.searchOpen
                enabled: root.hasTranscript && !root.backend.busy
                onClicked: root.toggleSearch()
            }
        }

        RowLayout {
            Layout.fillWidth: true
            visible: root.searchOpen
            spacing: 4

            TextField {
                id: search
                Layout.fillWidth: true
                implicitHeight: root.controlHeight
                placeholderText: KI18n.i18n("Find in transcript")
                Accessible.name: placeholderText
                Accessible.description: root.searchFound ? "" : KI18n.i18n("No matches")
                color: root.searchFound ? palette.text : Kirigami.Theme.negativeTextColor
                selectByMouse: true
                enabled: !root.backend.busy && root.hasTranscript
                onTextEdited: root.searchFound = root.backend.findText(text, false, true)
                onAccepted: root.findNext()
                Keys.onEscapePressed: root.toggleSearch()
            }
            SpeechTool {
                symbol: "go-up"
                label: KI18n.i18n("Find Previous")
                enabled: search.enabled && search.text.length > 0
                onClicked: root.findPrevious()
            }
            SpeechTool {
                symbol: "go-down"
                label: KI18n.i18n("Find Next")
                enabled: search.enabled && search.text.length > 0
                onClicked: root.findNext()
            }
        }

        Label {
            Layout.fillWidth: true
            visible: text.length > 0
            text: root.backend.clipName
            font.weight: Font.DemiBold
            elide: Text.ElideMiddle
            HoverHandler { id: clipHover }
            ToolTip.visible: clipHover.hovered && truncated
            ToolTip.text: text
            ToolTip.delay: 550
        }

        Rectangle {
            id: transcriptFrame

            readonly property int gutterWidth: root.hasTranscript ? Math.ceil(metrics.advanceWidth("00:00:00:00")) + 16 : 0
            readonly property int scrollbarGutter: 14

            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 52
            color: colors.base
            border.color: colors.mid
            radius: 5

            Flickable {
                id: transcript
                anchors.fill: parent
                anchors.margins: 1
                anchors.rightMargin: transcriptFrame.scrollbarGutter
                clip: true
                contentWidth: width
                contentHeight: Math.max(height, editor.contentHeight + editor.topPadding + editor.bottomPadding)
                boundsBehavior: Flickable.StopAtBounds
                flickableDirection: Flickable.VerticalFlick

                Rectangle {
                    width: transcriptFrame.gutterWidth
                    height: transcript.contentHeight
                    color: root.palette.alternateBase
                }

                Templates.TextArea {
                    id: editor
                    x: transcriptFrame.gutterWidth
                    width: Math.max(0, transcript.width - x)
                    height: transcript.contentHeight
                    focus: true
                    activeFocusOnTab: true
                    persistentSelection: true
                    selectByMouse: true
                    readOnly: true
                    textFormat: TextEdit.RichText
                    wrapMode: TextEdit.Wrap
                    padding: 8
                    font.pointSize: root.backend.transcriptFontSize
                    color: colors.text
                    selectionColor: colors.highlight
                    selectedTextColor: colors.highlightedText
                    Accessible.name: KI18n.i18n("Speech transcript")

                    Keys.onShortcutOverride: event => {
                        if (event.key === Qt.Key_Delete)
                            event.accepted = true
                    }
                    Keys.onDeletePressed: root.backend.deleteItem()
                    Keys.onPressed: event => {
                        if (event.matches(StandardKey.Copy)) {
                            copy()
                            event.accepted = true
                        } else if (event.matches(StandardKey.SelectAll)) {
                            root.backend.clearParagraphSelection()
                            selectAll()
                            event.accepted = true
                        }
                    }
                    Keys.onMenuPressed: textMenu.popup()
                    Keys.onTabPressed: nextItemInFocusChain(true).forceActiveFocus()
                    Keys.onBacktabPressed: nextItemInFocusChain(false).forceActiveFocus()

                    PointHandler {
                        acceptedButtons: Qt.LeftButton
                        onActiveChanged: {
                            if (active) {
                                editor.forceActiveFocus(Qt.MouseFocusReason)
                                root.backend.clearParagraphSelection()
                            } else
                                Qt.callLater(() => root.backend.selectWholeWords())
                        }
                    }
                    TapHandler {
                        acceptedButtons: Qt.LeftButton
                        onTapped: point => root.backend.seekWord(root.wordAt(point.position))
                    }
                    TapHandler {
                        acceptedButtons: Qt.RightButton
                        onTapped: point => textMenu.popup(editor, point.position.x, point.position.y)
                    }
                    EditorMenu {
                        id: textMenu
                        MenuItem {
                            text: KI18n.i18n("Copy")
                            icon.name: "edit-copy"
                            icon.color: palette.buttonText
                            enabled: editor.selectedText.length > 0
                            onTriggered: editor.copy()
                        }
                        MenuItem {
                            text: KI18n.i18n("Select All")
                            enabled: root.hasTranscript
                            onTriggered: {
                                root.backend.clearParagraphSelection()
                                editor.selectAll()
                            }
                        }
                        MenuSeparator {}
                        MenuItem {
                            text: KI18n.i18n("Add marker")
                            icon.name: "bookmark-new"
                            icon.color: palette.buttonText
                            enabled: root.hasSelection && !root.backend.busy
                            onTriggered: root.backend.addBookmark()
                        }
                        MenuItem {
                            text: KI18n.i18n("Delete selection")
                            icon.name: "edit-delete"
                            icon.color: palette.buttonText
                            enabled: root.hasSelection && !root.backend.busy
                            onTriggered: root.backend.deleteItem()
                        }
                    }
                }

                Label {
                    x: editor.x + editor.leftPadding
                    y: editor.topPadding
                    width: Math.max(0, editor.width - editor.leftPadding - editor.rightPadding)
                    visible: editor.length === 0 && !root.backend.busy
                    text: root.backend.clipName.length > 0
                          ? KI18n.i18n("Transcribe the selected clip to edit its speech here.")
                          : KI18n.i18n("Select a clip with audio in Project Bin.")
                    color: root.palette.placeholderText
                    wrapMode: Text.WordWrap
                }

                Repeater {
                    model: root.backend.paragraphs

                    delegate: Rectangle {
                        id: timecode
                        required property int index
                        required property var modelData
                        readonly property bool selected: root.backend.selectedParagraphs.indexOf(index) !== -1
                        // Qt Quick exposes caret geometry in the same coordinate space as the transcript.
                        readonly property rect firstLine: {
                            editor.width
                            editor.contentHeight
                            root.backend.transcriptFontSize
                            return modelData.start <= editor.length ? editor.positionToRectangle(modelData.start) : Qt.rect(0, 0, 0, 0)
                        }
                        readonly property rect lastLine: {
                            editor.width
                            editor.contentHeight
                            root.backend.transcriptFontSize
                            return modelData.end <= editor.length ? editor.positionToRectangle(modelData.end) : Qt.rect(0, 0, 0, 0)
                        }

                        y: firstLine.y
                        width: transcriptFrame.gutterWidth
                        height: Math.max(firstLine.height, lastLine.y + lastLine.height - firstLine.y)
                        color: selected || timecodeMouse.containsMouse ? colors.highlight : "transparent"

                        Label {
                            x: 6
                            width: Math.max(0, parent.width - 12)
                            height: timecode.firstLine.height
                            verticalAlignment: Text.AlignVCenter
                            horizontalAlignment: Text.AlignRight
                            text: timecode.modelData.timecode
                            color: timecode.selected || timecodeMouse.containsMouse ? colors.highlightedText : root.palette.text
                        }
                        MouseArea {
                            id: timecodeMouse
                            anchors.fill: parent
                            enabled: !root.backend.busy
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: mouse => {
                                editor.forceActiveFocus(Qt.MouseFocusReason)
                                root.backend.selectParagraph(timecode.index, !!(mouse.modifiers & Qt.ControlModifier),
                                                             !!(mouse.modifiers & Qt.ShiftModifier), false)
                            }
                            onDoubleClicked: root.backend.selectParagraph(timecode.index, false, false, true)
                        }
                    }
                }

                ScrollBar.vertical: ScrollBar {
                    parent: transcriptFrame
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    anchors.right: parent.right
                    anchors.margins: 2
                    width: transcriptFrame.scrollbarGutter - 4
                    policy: ScrollBar.AsNeeded
                }
            }
        }

        Control {
            Layout.fillWidth: true
            visible: !!root.backend.message.text
            padding: 5

            background: Rectangle {
                color: colors.base
                radius: 5
                border.color: root.backend.message.warning ? Kirigami.Theme.neutralTextColor : colors.mid
            }

            contentItem: RowLayout {
                spacing: 5

                Label {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    text: root.backend.message.text || ""
                    wrapMode: Text.WordWrap
                    color: root.backend.message.positive ? Kirigami.Theme.positiveTextColor : colors.text
                }
                Button {
                    visible: !!root.backend.message.configure
                    text: KI18n.i18n("Configure")
                    implicitHeight: root.controlHeight
                    onClicked: root.backend.configure()
                }
                Button {
                    visible: !!root.backend.message.showLog
                    text: KI18n.i18n("Show log")
                    implicitHeight: root.controlHeight
                    onClicked: {
                        detailedLog.text = root.backend.errorLog()
                        logDialog.open()
                    }
                }
                SpeechTool {
                    symbol: "dialog-close"
                    label: KI18n.i18n("Dismiss Message")
                    onClicked: root.backend.clearMessage()
                }
            }
        }
    }

    EditorDialog {
        id: exportPathDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(500, root.width - 12)
        title: KI18n.i18n("Enter new playlist path")
        modal: true

        onOpened: {
            playlistPath.forceActiveFocus(Qt.PopupFocusReason)
            playlistPath.selectAll()
        }

        function save() {
            const output = root.backend.resolvePlaylistPath(playlistPath.text)
            if (!output.toString().length)
                return
            close()
            if (root.backend.playlistExists(output)) {
                replacePlaylist.output = output
                replacePlaylist.open()
            } else {
                root.backend.savePlaylist(output)
            }
        }

        contentItem: RowLayout {
            TextField {
                id: playlistPath
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                implicitHeight: root.controlHeight
                Accessible.name: KI18n.i18n("Playlist path")
                selectByMouse: true
                onAccepted: exportPathDialog.save()
            }
            SpeechTool {
                symbol: "document-open"
                label: KI18n.i18n("Browse")
                onClicked: {
                    playlistDialog.currentFolder = root.backend.playlistFolder()
                    playlistDialog.open()
                }
            }
        }

        footer: DialogButtonBox {
            Button {
                text: KI18n.i18n("Save")
                highlighted: true
                enabled: !!playlistPath.text.trim().length
                onClicked: exportPathDialog.save()
            }
            Button {
                text: KI18n.i18n("Cancel")
                onClicked: exportPathDialog.reject()
            }
        }
    }

    EditorDialog {
        id: replacePlaylist
        objectName: "replacePlaylist"
        property url output
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(420, root.width - 12)
        title: KI18n.i18n("Replace playlist?")
        modal: true
        standardButtons: Dialog.Yes | Dialog.No
        onAccepted: root.backend.savePlaylist(output)

        contentItem: Label {
            text: replacePlaylist.visible ? KI18n.i18n("A playlist already exists at this location.") : ""
            wrapMode: Text.WordWrap
        }
    }

    Dialogs.FileDialog {
        id: playlistDialog
        title: KI18n.i18n("Enter new playlist path")
        fileMode: Dialogs.FileDialog.SaveFile
        options: Dialogs.FileDialog.DontUseNativeDialog
        nameFilters: [KI18n.i18n("Wunjo Make Project (*.wmproj)")]
        defaultSuffix: "wmproj"
        onAccepted: {
            exportPathDialog.close()
            root.backend.savePlaylist(selectedFile)
        }
    }

    EditorDialog {
        id: logDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(560, root.width - 12)
        height: Math.min(420, root.height - 12)
        modal: true
        title: KI18n.i18n("Detailed log")
        standardButtons: Dialog.Close

        contentItem: ScrollView {
            clip: true
            TextArea {
                id: detailedLog
                readOnly: true
                selectByMouse: true
                wrapMode: TextEdit.Wrap
                Accessible.name: KI18n.i18n("Detailed log")
            }
        }
    }
}
