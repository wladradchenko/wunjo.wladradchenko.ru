/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Templates as Templates
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Control {
    id: root
    required property var backend
    readonly property alias notesDocument: editor.textDocument
    readonly property alias selectionStart: editor.selectionStart
    readonly property alias selectionEnd: editor.selectionEnd
    readonly property alias cursorPosition: editor.cursorPosition
    readonly property int fieldHeight: Math.max(32, Math.ceil(metrics.height) + 10)
    property bool searchOpen: false
    property bool searchFound: true

    padding: 5
    SystemPalette { id: colors }
    FontMetrics { id: metrics; font: root.font }

    function setEditorSelection(start, end) {
        if (start === end)
            editor.cursorPosition = end
        else
            editor.select(start, end)
        Qt.callLater(revealCursor)
    }

    function revealCursor() {
        const rect = editor.cursorRectangle
        const top = rect.y - 4
        const bottom = rect.y + rect.height + 4
        if (top < scroller.contentY)
            scroller.contentY = Math.max(0, top)
        else if (bottom > scroller.contentY + scroller.height)
            scroller.contentY = Math.min(Math.max(0, scroller.contentHeight - scroller.height), bottom - scroller.height)
    }

    function linkPosition(point) {
        const position = editor.positionAt(point.x, point.y)
        const caret = editor.positionToRectangle(position)
        if (point.y < caret.y || point.y >= caret.y + caret.height || point.x < editor.leftPadding)
            return -1
        if (position > 0 && point.x < caret.x) {
            const previous = editor.positionToRectangle(position - 1)
            if (previous.y === caret.y && point.x >= previous.x)
                return position - 1
        }
        return position
    }

    function clearSearch() {
        search.text = ""
        searchFound = true
    }

    function toggleSearch() {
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

    background: Rectangle { color: root.palette.window }

    component NoteTool: ToolButton {
        id: tool
        required property string symbol
        required property string label
        implicitWidth: root.fieldHeight
        implicitHeight: root.fieldHeight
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
        spacing: 5
        RowLayout {
            Layout.fillWidth: true
            spacing: 3
            NoteTool {
                symbol: "list-add"
                label: KI18n.i18n("Add Project Note")
                onClicked: {
                    root.backend.addProjectNote()
                    editor.forceActiveFocus()
                }
            }
            NoteTool {
                symbol: "document-import"
                label: KI18n.i18n("Reassign selected timecodes to current Bin clip")
                enabled: root.backend.selectedTimecodes
                onClicked: root.backend.reassignTimecodes(false)
            }
            NoteTool {
                symbol: "link"
                label: KI18n.i18n("Reassign selected timecodes to current timeline clip")
                enabled: root.backend.selectedTimecodes
                onClicked: root.backend.reassignTimecodes(true)
            }
            NoteTool {
                symbol: "bookmark-new"
                label: KI18n.i18n("Create markers from selected timecodes")
                enabled: root.backend.selectedTimecodes
                onClicked: root.backend.createMarkers(-1)
            }
            Item { Layout.fillWidth: true }
            NoteTool {
                symbol: "edit-find"
                label: KI18n.i18n("Search…")
                checkable: true
                checked: root.searchOpen
                onClicked: root.toggleSearch()
            }
        }

        RowLayout {
            visible: root.searchOpen
            Layout.fillWidth: true
            spacing: 3
            TextField {
                id: search
                Layout.fillWidth: true
                implicitHeight: root.fieldHeight
                placeholderText: KI18n.i18n("Find in notes")
                Accessible.name: placeholderText
                Accessible.description: !root.searchFound ? KI18n.i18n("No matches") : ""
                color: root.searchFound ? palette.text : Kirigami.Theme.negativeTextColor
                selectByMouse: true
                onTextEdited: root.searchFound = !text.length || root.backend.findText(text, false, true)
                Keys.onShortcutOverride: event => {
                    if (event.key === Qt.Key_Escape)
                        event.accepted = true
                }
                Keys.onEscapePressed: root.toggleSearch()
                Keys.onReturnPressed: event => {
                    if (event.modifiers & Qt.ShiftModifier)
                        root.findPrevious()
                    else
                        root.findNext()
                }
            }
            NoteTool {
                symbol: "go-up"
                label: KI18n.i18n("Find Previous")
                enabled: search.length > 0
                onClicked: root.findPrevious()
            }
            NoteTool {
                symbol: "go-down"
                label: KI18n.i18n("Find Next")
                enabled: search.length > 0
                onClicked: root.findNext()
            }
        }

        Rectangle {
            id: page
            Layout.fillWidth: true
            Layout.fillHeight: true
            radius: 4
            color: colors.base
            border.color: colors.mid

            Flickable {
                id: scroller
                anchors.fill: parent
                anchors.margins: 1
                anchors.rightMargin: verticalBar.implicitWidth + 5
                boundsBehavior: Flickable.StopAtBounds
                flickableDirection: Flickable.VerticalFlick
                contentWidth: width
                contentHeight: Math.max(height, editor.contentHeight + editor.topPadding + editor.bottomPadding)
                clip: true

                Templates.TextArea {
                    id: editor
                    width: scroller.width
                    height: scroller.contentHeight
                    focus: true
                    activeFocusOnTab: true
                    persistentSelection: true
                    selectByMouse: true
                    textFormat: TextEdit.RichText
                    wrapMode: TextEdit.Wrap
                    padding: 8
                    font: root.font
                    color: colors.text
                    selectionColor: colors.highlight
                    selectedTextColor: colors.highlightedText
                    Accessible.name: KI18n.i18n("Project Notes")
                    Label {
                        x: editor.leftPadding
                        y: editor.topPadding
                        width: editor.width - editor.leftPadding - editor.rightPadding
                        text: KI18n.i18n("Enter your project notes here …")
                        color: root.palette.placeholderText
                        font: editor.font
                        wrapMode: Text.Wrap
                        visible: editor.length === 0 && editor.preeditText.length === 0
                    }
                    onCursorRectangleChanged: Qt.callLater(root.revealCursor)
                    onSelectionStartChanged: root.backend.notifySelectionChanged()
                    onSelectionEndChanged: root.backend.notifySelectionChanged()

                    Keys.onShortcutOverride: event => {
                        if (event.key === Qt.Key_Delete || event.matches(StandardKey.Paste)
                            || event.matches(StandardKey.SelectAll) || event.matches(StandardKey.Undo)
                            || event.matches(StandardKey.Redo) || event.matches(StandardKey.Cut) || event.matches(StandardKey.Copy))
                            event.accepted = true
                    }
                    Keys.onPressed: event => {
                        if (event.matches(StandardKey.Paste))
                            root.backend.pasteNotes()
                        else if (event.matches(StandardKey.Copy))
                            copy()
                        else if (event.matches(StandardKey.Cut))
                            cut()
                        else if (event.matches(StandardKey.SelectAll))
                            selectAll()
                        else if (event.matches(StandardKey.Undo))
                            undo()
                        else if (event.matches(StandardKey.Redo))
                            redo()
                        else if (event.key === Qt.Key_Return || event.key === Qt.Key_Enter)
                            root.backend.insertLineBreak(!!(event.modifiers & Qt.ShiftModifier))
                        else
                            return
                        event.accepted = true
                    }
                    Keys.onTabPressed: nextItemInFocusChain(true).forceActiveFocus()
                    Keys.onBacktabPressed: nextItemInFocusChain(false).forceActiveFocus()

                    HoverHandler {
                        id: hover
                        readonly property string href: root.backend.linkAtPosition(root.linkPosition(point.position))
                        cursorShape: href.length ? Qt.PointingHandCursor : Qt.IBeamCursor
                    }
                    ToolTip.text: hover.hovered ? root.backend.linkDescription(hover.href) : ""
                    ToolTip.visible: ToolTip.text.length > 0
                    ToolTip.delay: 600

                    TapHandler {
                        acceptedButtons: Qt.LeftButton
                        onTapped: point => {
                            const href = root.backend.linkAtPosition(root.linkPosition(point.position))
                            if (href.length)
                                root.backend.followLink(href)
                        }
                    }
                    TapHandler {
                        acceptedButtons: Qt.RightButton
                        onTapped: point => {
                            actions.clickedPosition = root.linkPosition(point.position)
                            actions.canMark = root.backend.selectedTimecodes || root.backend.canCreateMarkerAt(actions.clickedPosition)
                            actions.popup()
                        }
                    }
                    Keys.onMenuPressed: {
                        actions.clickedPosition = -1
                        actions.canMark = root.backend.selectedTimecodes
                        actions.popup()
                    }

                    EditorMenu {
                        id: actions
                        property int clickedPosition: -1
                        property bool canMark: false
                        MenuItem {
                            text: KI18n.i18n("Insert current timecode")
                            onTriggered: root.backend.insertTimecode()
                        }
                        MenuItem {
                            text: KI18n.i18n("Create markers from timecodes")
                            enabled: actions.canMark
                            onTriggered: root.backend.createMarkers(actions.clickedPosition)
                        }
                        MenuItem {
                            text: KI18n.i18n("Reassign to current Bin clip")
                            enabled: root.backend.selectedTimecodes
                            onTriggered: root.backend.reassignTimecodes(false)
                        }
                        MenuSeparator {}
                        MenuItem { text: KI18n.i18n("Undo"); enabled: editor.canUndo; onTriggered: editor.undo() }
                        MenuItem { text: KI18n.i18n("Redo"); enabled: editor.canRedo; onTriggered: editor.redo() }
                        MenuSeparator {}
                        MenuItem { text: KI18n.i18n("Cut"); enabled: editor.selectedText.length > 0; onTriggered: editor.cut() }
                        MenuItem { text: KI18n.i18n("Copy"); enabled: editor.selectedText.length > 0; onTriggered: editor.copy() }
                        MenuItem { text: KI18n.i18n("Paste"); enabled: editor.canPaste; onTriggered: root.backend.pasteNotes() }
                        MenuItem {
                            text: KI18n.i18n("Delete")
                            enabled: editor.selectedText.length > 0
                            onTriggered: editor.remove(editor.selectionStart, editor.selectionEnd)
                        }
                        MenuItem { text: KI18n.i18n("Select All"); onTriggered: editor.selectAll() }
                    }
                }
                ScrollBar.vertical: ScrollBar {
                    id: verticalBar
                    parent: page
                    width: implicitWidth
                    height: Math.max(0, page.height - 4)
                    x: page.width - width - 2
                    y: 2
                    policy: ScrollBar.AsNeeded
                }
            }
        }
    }
}
