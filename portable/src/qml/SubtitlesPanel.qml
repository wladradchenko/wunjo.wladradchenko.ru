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
    readonly property var subtitle: backend.state
    readonly property alias subtitleDocument: editor.textDocument
    readonly property int fieldHeight: Math.max(30, Math.ceil(fieldMetrics.height) + 9)
    property bool moreOptions: false
    property bool lockDuration: false
    property bool loadingText: false

    padding: 5
    SystemPalette { id: colors }
    FontMetrics { id: fieldMetrics; font: root.font }
    background: Rectangle { color: root.palette.window }

    function loadText(text, position, keepUndo) {
        loadingText = true
        if (editor.text !== text) {
            if (keepUndo)
                backend.replaceEditorText(text)
            else
                editor.text = text
        }
        editor.cursorPosition = position
        loadingText = false
        suggestionPopup.close()
        Qt.callLater(revealCursor)
    }

    function revealCursor() {
        const rect = editor.cursorRectangle
        const bottom = rect.y + rect.height + 4
        if (rect.y < editScroll.contentY)
            editScroll.contentY = Math.max(0, rect.y - 4)
        else if (bottom > editScroll.contentY + editScroll.height)
            editScroll.contentY = Math.min(editScroll.contentHeight - editScroll.height, bottom - editScroll.height)
    }

    function updateSuggestions() {
        if (loadingText || !editor.activeFocus || subtitle.simple)
            return
        suggestionPopup.matches = backend.completions(editor.cursorPosition)
        if (suggestionPopup.matches.length) {
            suggestionList.currentIndex = 0
            const caret = editor.mapToItem(root, editor.cursorRectangle.x, editor.cursorRectangle.y + editor.cursorRectangle.height)
            suggestionPopup.x = Math.min(caret.x, root.width - suggestionPopup.width)
            suggestionPopup.y = Math.min(caret.y, root.height - suggestionPopup.height)
            suggestionPopup.open()
        } else {
            suggestionPopup.close()
        }
    }

    function useSuggestion(tag) {
        backend.completeTag(tag, editor.cursorPosition)
        suggestionPopup.close()
        editor.forceActiveFocus()
    }

    component IconTool: ToolButton {
        id: tool
        required property string symbol
        required property string label
        implicitWidth: root.fieldHeight
        implicitHeight: root.fieldHeight
        focusPolicy: Qt.NoFocus
        Accessible.name: label
        ToolTip.delay: 550
        ToolTip.visible: hovered
        ToolTip.text: label
        contentItem: Item {
            Kirigami.Icon {
                anchors.centerIn: parent
                width: 16
                height: 16
                isMask: true
                source: tool.symbol
                color: tool.palette.buttonText
            }
        }
    }

    component StyleToggle: IconTool {
        required property string tag
        onClicked: {
            root.backend.toggleOverride(tag, editor.selectionStart, editor.selectionEnd)
            editor.forceActiveFocus()
        }
    }

    component TimingField: MarkerTimecodeField {
        required property int field
        backend: root.backend
        implicitHeight: root.fieldHeight
        Layout.fillWidth: true
        leftPadding: 5
        font.pointSize: root.font.pointSize * Math.max(0.82, Math.min(1,
            (width - leftPadding - rightPadding) / fieldMetrics.advanceWidth("00:00:00:00")))
        enabled: root.subtitle.active
        onFrameEdited: value => root.backend.changeTime(field, value, root.lockDuration)
    }

    contentItem: ColumnLayout {
        spacing: 4

        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            currentIndex: root.moreOptions ? 1 : 0

            ColumnLayout {
                spacing: 4

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 2
                    enabled: root.subtitle.active
                    StyleToggle { symbol: "format-text-bold"; label: KI18n.i18n("Toggle bold"); tag: "b" }
                    StyleToggle { symbol: "format-text-italic"; label: KI18n.i18n("Toggle italic"); tag: "i" }
                    StyleToggle { symbol: "format-text-underline"; label: KI18n.i18n("Toggle underline"); tag: "u" }
                    StyleToggle { symbol: "format-text-strikethrough"; label: KI18n.i18n("Toggle strikeout"); tag: "s" }
                    IconTool {
                        symbol: "font-enable"
                        label: KI18n.i18n("Set font")
                        onClicked: fontDialog.openFor(root.backend.inlineFont(editor.selectionStart), editor.selectionStart)
                    }
                    IconTool {
                        symbol: "application-menu"
                        label: KI18n.i18n("Subtitle formatting options")
                        onClicked: editMenu.popup()
                    }
                    Item { Layout.fillWidth: true }
                    SpinBox {
                        id: layer
                        Layout.preferredWidth: 64
                        Layout.preferredHeight: root.fieldHeight
                        from: 0
                        to: root.subtitle.lastLayer
                        value: root.subtitle.layer
                        editable: true
                        textFromValue: (number, locale) => "S" + number
                        valueFromText: (text, locale) => Number(text.replace(/^S/i, ""))
                        validator: RegularExpressionValidator { regularExpression: /S?[0-9]+/i }
                        Accessible.name: KI18n.i18n("Subtitle layer")
                        ToolTip.visible: hovered
                        ToolTip.text: Accessible.name
                        onValueModified: root.backend.setLayer(value)

                        Binding {
                            target: layer.contentItem
                            property: "leftPadding"
                            value: 8
                        }
                    }
                }

                Rectangle {
                    id: editPage
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumHeight: root.fieldHeight
                    radius: 4
                    color: colors.base
                    border.color: colors.mid

                    Flickable {
                        id: editScroll
                        anchors.fill: parent
                        anchors.margins: 1
                        anchors.rightMargin: editBar.implicitWidth + 5
                        contentWidth: width
                        contentHeight: Math.max(height, editor.contentHeight + editor.topPadding + editor.bottomPadding)
                        flickableDirection: Flickable.VerticalFlick
                        boundsBehavior: Flickable.StopAtBounds
                        clip: true

                        Templates.TextArea {
                            id: editor
                            width: editScroll.width
                            height: editScroll.contentHeight
                            enabled: root.subtitle.active
                            activeFocusOnTab: true
                            selectByMouse: true
                            persistentSelection: true
                            wrapMode: TextEdit.Wrap
                            textFormat: TextEdit.PlainText
                            padding: 8
                            font.family: root.font.family
                            font.pointSize: root.subtitle.fontSize
                            color: colors.text
                            selectionColor: colors.highlight
                            selectedTextColor: colors.highlightedText
                            Accessible.name: KI18n.i18n("Subtitle text")
                            onCursorRectangleChanged: Qt.callLater(root.revealCursor)
                            onActiveFocusChanged: { if (!activeFocus) suggestionPopup.close() }
                            onTextChanged: {
                                if (!root.loadingText && enabled) {
                                    root.backend.editText(text)
                                    Qt.callLater(root.updateSuggestions)
                                }
                            }

                            Label {
                                x: editor.leftPadding
                                y: editor.topPadding
                                width: editor.width - editor.leftPadding - editor.rightPadding
                                visible: !root.subtitle.active
                                text: KI18n.i18n("Select a subtitle on the timeline")
                                wrapMode: Text.Wrap
                                color: root.palette.placeholderText
                            }

                            Keys.onShortcutOverride: event => {
                                if (event.key === Qt.Key_Delete || event.matches(StandardKey.SelectAll)
                                    || event.matches(StandardKey.Undo) || event.matches(StandardKey.Redo)
                                    || event.matches(StandardKey.Copy) || event.matches(StandardKey.Cut)
                                    || event.matches(StandardKey.Paste) || (suggestionPopup.opened && event.key === Qt.Key_Escape))
                                    event.accepted = true
                            }
                            Keys.onPressed: event => {
                                const enter = event.key === Qt.Key_Return || event.key === Qt.Key_Enter
                                if (enter && (event.modifiers & Qt.ShiftModifier)) {
                                    root.backend.applyText()
                                } else if (suggestionPopup.opened && (enter || event.key === Qt.Key_Tab)) {
                                    root.useSuggestion(suggestionPopup.matches[suggestionList.currentIndex])
                                } else if (suggestionPopup.opened && event.key === Qt.Key_Escape) {
                                    suggestionPopup.close()
                                } else if (suggestionPopup.opened && event.key === Qt.Key_Down) {
                                    suggestionList.currentIndex = Math.min(suggestionList.count - 1, suggestionList.currentIndex + 1)
                                } else if (suggestionPopup.opened && event.key === Qt.Key_Up) {
                                    suggestionList.currentIndex = Math.max(0, suggestionList.currentIndex - 1)
                                } else if (event.key === Qt.Key_E && (event.modifiers & Qt.ControlModifier)) {
                                    root.updateSuggestions()
                                } else if (event.matches(StandardKey.SelectAll)) {
                                    selectAll()
                                } else if (event.matches(StandardKey.Copy)) {
                                    copy()
                                } else if (event.matches(StandardKey.Cut)) {
                                    cut()
                                } else if (event.matches(StandardKey.Paste)) {
                                    paste()
                                } else if (event.matches(StandardKey.Undo)) {
                                    undo()
                                } else if (event.matches(StandardKey.Redo)) {
                                    redo()
                                } else if (!root.backend.handleAutoPair(event.key, selectionStart, selectionEnd)) {
                                    return
                                }
                                event.accepted = true
                            }
                            TapHandler {
                                acceptedButtons: Qt.RightButton
                                onTapped: textActions.popup()
                            }
                            Menu {
                                id: textActions
                                MenuItem { text: KI18n.i18n("Undo"); enabled: editor.canUndo; onTriggered: editor.undo() }
                                MenuItem { text: KI18n.i18n("Redo"); enabled: editor.canRedo; onTriggered: editor.redo() }
                                MenuSeparator {}
                                MenuItem { text: KI18n.i18n("Cut"); enabled: editor.selectedText.length > 0; onTriggered: editor.cut() }
                                MenuItem { text: KI18n.i18n("Copy"); enabled: editor.selectedText.length > 0; onTriggered: editor.copy() }
                                MenuItem { text: KI18n.i18n("Paste"); enabled: editor.canPaste; onTriggered: editor.paste() }
                                MenuItem { text: KI18n.i18n("Select All"); onTriggered: editor.selectAll() }
                            }
                        }
                        ScrollBar.vertical: ScrollBar {
                            id: editBar
                            parent: editPage
                            width: implicitWidth
                            height: Math.max(0, editPage.height - 4)
                            x: editPage.width - width - 2
                            y: 2
                            policy: ScrollBar.AsNeeded
                        }
                    }
                }

                Label {
                    Layout.fillWidth: true
                    text: KI18n.i18n("Cursor: %1, total: %2", root.backend.visiblePosition(editor.cursorPosition), root.subtitle.length)
                    color: colors.text
                    opacity: 0.72
                    visible: root.subtitle.active
                }

                RowLayout {
                    Layout.fillWidth: true
                    Label { text: KI18n.i18n("Style") }
                    ComboBox {
                        Layout.fillWidth: true
                        implicitHeight: root.fieldHeight
                        enabled: root.subtitle.active
                        model: [...root.subtitle.styles, KI18n.i18n("Manage Styles…")]
                        currentIndex: root.subtitle.styles.indexOf(root.subtitle.style)
                        Accessible.name: KI18n.i18n("Style")
                        onActivated: index => {
                            if (index < root.subtitle.styles.length)
                                root.backend.selectStyle(root.subtitle.styles[index])
                            else
                                root.backend.openStyleManager()
                            currentIndex = Qt.binding(() => root.subtitle.styles.indexOf(root.subtitle.style))
                        }
                    }
                    IconTool {
                        symbol: "document-edit"
                        label: KI18n.i18n("Edit subtitle style")
                        enabled: root.subtitle.active
                        onClicked: root.backend.editStyle()
                    }
                    IconTool {
                        symbol: root.lockDuration ? "lock" : "unlock"
                        label: KI18n.i18n("Lock subtitle duration")
                        enabled: root.subtitle.active
                        checkable: true
                        checked: root.lockDuration
                        onClicked: root.lockDuration = checked
                    }
                }

                GridLayout {
                    Layout.fillWidth: true
                    columns: root.width >= 320 ? 3 : 2
                    uniformCellWidths: true
                    columnSpacing: 5
                    rowSpacing: 3
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 2
                        Label { text: KI18n.i18n("Start") }
                        TimingField { field: 0; frame: root.subtitle.start; Accessible.name: KI18n.i18n("Start") }
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 2
                        Label { text: KI18n.i18n("End") }
                        TimingField { field: 1; frame: root.subtitle.end; Accessible.name: KI18n.i18n("End") }
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 2
                        Label { text: KI18n.i18n("Duration") }
                        TimingField { field: 2; frame: root.subtitle.duration; minimumFrame: 1; Accessible.name: KI18n.i18n("Duration") }
                    }
                }
            }

            Item {
                SubtitlesDetails {
                    anchors.fill: parent
                    backend: root.backend
                    subtitle: root.subtitle
                    fieldHeight: root.fieldHeight
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 2
            IconTool { symbol: "go-previous"; label: KI18n.i18n("Go to previous subtitle"); enabled: root.subtitle.available; onClicked: root.backend.navigate(false) }
            IconTool { symbol: "go-next"; label: KI18n.i18n("Go to next subtitle"); enabled: root.subtitle.available; onClicked: root.backend.navigate(true) }
            IconTool { symbol: "add-subtitle"; label: KI18n.i18n("Add subtitle"); onClicked: root.backend.addSubtitleAtPlayhead() }
            IconTool {
                symbol: "edit-cut"
                label: KI18n.i18n("Split subtitle at cursor position")
                enabled: root.subtitle.active && editor.cursorPosition > 0 && editor.cursorPosition < editor.length
                onClicked: root.backend.split(editor.cursorPosition)
            }
            IconTool {
                symbol: "dialog-ok-apply"
                label: KI18n.i18n("Update subtitle text")
                enabled: root.subtitle.dirty
                onClicked: root.backend.applyText()
            }
            IconTool {
                symbol: "configure"
                label: KI18n.i18n("More subtitle options")
                enabled: root.subtitle.active || root.moreOptions
                checkable: true
                checked: root.moreOptions
                onClicked: root.moreOptions = checked
            }
            Item { Layout.fillWidth: true }
            IconTool { symbol: "edit-delete"; label: KI18n.i18n("Delete subtitle"); enabled: root.subtitle.active; onClicked: root.backend.deleteSubtitle() }
        }
    }

    Menu {
        id: editMenu
        MenuItem {
            text: KI18n.i18n("Simple Editor")
            checkable: true
            checked: root.subtitle.simple
            onTriggered: root.backend.setSimpleEditor(checked, editor.cursorPosition)
        }
        MenuItem {
            text: KI18n.i18n("Set Position")
            onTriggered: {
                const position = root.backend.subtitlePosition()
                positionX.value = Math.max(0, position.x)
                positionY.value = Math.max(0, position.y)
                positionDialog.open()
            }
        }
        Menu {
            id: resetMenu
            title: KI18n.i18n("Reset style")
            MenuItem { text: KI18n.i18n("None"); onTriggered: root.backend.resetOverride("", editor.selectionStart, editor.selectionEnd) }
            Instantiator {
                model: root.subtitle.styles
                delegate: MenuItem {
                    required property string modelData
                    text: modelData
                    onTriggered: root.backend.resetOverride(modelData, editor.selectionStart, editor.selectionEnd)
                }
                onObjectAdded: (index, item) => resetMenu.insertItem(index + 1, item)
                onObjectRemoved: (index, item) => resetMenu.removeItem(item)
            }
        }
        MenuItem { text: KI18n.i18n("Clear All Custom Formatting"); onTriggered: root.backend.clearFormatting(editor.cursorPosition) }
        MenuSeparator {}
        MenuItem { text: KI18n.i18n("Set start at playhead"); onTriggered: root.backend.trimAtPlayhead(false) }
        MenuItem { text: KI18n.i18n("Set end at playhead"); onTriggered: root.backend.trimAtPlayhead(true) }
        MenuSeparator {}
        MenuItem { text: KI18n.i18n("Increase Editor Font Size"); onTriggered: root.backend.zoomFont(true) }
        MenuItem { text: KI18n.i18n("Decrease Editor Font Size"); onTriggered: root.backend.zoomFont(false) }
    }

    Dialog {
        id: fontDialog
        title: KI18n.i18n("Set font")
        anchors.centerIn: Overlay.overlay
        width: Math.min(root.width - 12, 345)
        modal: true
        focus: true
        standardButtons: Dialog.Ok | Dialog.Cancel
        property int position: 0

        function openFor(current, cursor) {
            position = cursor
            if (!fontFamily.count)
                fontFamily.model = Qt.fontFamilies()
            fontFamily.currentIndex = fontFamily.find(current.family, Qt.MatchFixedString)
            fontFamily.editText = current.family
            const index = fontWeight.indexOfValue(current.weight)
            fontWeight.currentIndex = index < 0 ? fontWeight.indexOfValue(Font.Normal) : index
            fontSize.value = Math.round(current.pointSize)
            fontItalic.checked = current.italic
            fontUnderline.checked = current.underline
            fontStrikeout.checked = current.strikeout
            open()
        }

        function chosenFont(pointSize) {
            return Qt.font({ family: fontFamily.editText.trim(), pointSize: pointSize,
                weight: fontWeight.currentValue, italic: fontItalic.checked,
                underline: fontUnderline.checked, strikeout: fontStrikeout.checked })
        }

        onAccepted: root.backend.setInlineFont(chosenFont(fontSize.value), position)

        contentItem: GridLayout {
            columns: 2
            columnSpacing: 8
            rowSpacing: 5
            focus: true
            Keys.onShortcutOverride: event => {
                if (event.key === Qt.Key_Escape)
                    event.accepted = true
            }
            Keys.onEscapePressed: fontDialog.reject()

            Label { text: KI18n.i18n("Font family") }
            ComboBox {
                id: fontFamily
                Layout.fillWidth: true
                implicitHeight: root.fieldHeight
                editable: true
                Accessible.name: KI18n.i18n("Font family")
            }
            Label { text: KI18n.i18n("Weight") }
            ComboBox {
                id: fontWeight
                Layout.fillWidth: true
                implicitHeight: root.fieldHeight
                textRole: "name"
                valueRole: "weight"
                currentIndex: 3
                Accessible.name: KI18n.i18n("Weight")
                model: [
                    { name: KI18n.i18n("Thin"), weight: Font.Thin },
                    { name: KI18n.i18n("Extra Light"), weight: Font.ExtraLight },
                    { name: KI18n.i18n("Light"), weight: Font.Light },
                    { name: KI18n.i18n("Regular"), weight: Font.Normal },
                    { name: KI18n.i18n("Medium"), weight: Font.Medium },
                    { name: KI18n.i18n("Demi Bold"), weight: Font.DemiBold },
                    { name: KI18n.i18n("Bold"), weight: Font.Bold },
                    { name: KI18n.i18n("Extra Bold"), weight: Font.ExtraBold },
                    { name: KI18n.i18n("Black"), weight: Font.Black }
                ]
            }
            Label { text: KI18n.i18n("Size") }
            SpinBox {
                id: fontSize
                Layout.fillWidth: true
                implicitHeight: root.fieldHeight
                from: 1
                to: 999
                editable: true
                Accessible.name: KI18n.i18n("Font size")
            }
            Flow {
                Layout.columnSpan: 2
                Layout.fillWidth: true
                spacing: 5
                CheckBox { id: fontItalic; text: KI18n.i18n("Italic") }
                CheckBox { id: fontUnderline; text: KI18n.i18n("Underline") }
                CheckBox { id: fontStrikeout; text: KI18n.i18n("Strikeout") }
            }
            Label {
                Layout.columnSpan: 2
                Layout.fillWidth: true
                visible: root.height >= 320
                bottomPadding: 5
                horizontalAlignment: Text.AlignHCenter
                text: "AaBbYyZz"
                font: fontDialog.chosenFont(Math.min(fontSize.value, 22))
            }
        }
    }

    Dialog {
        id: positionDialog
        title: KI18n.i18n("Set Position")
        anchors.centerIn: Overlay.overlay
        modal: true
        focus: true
        standardButtons: Dialog.Ok | Dialog.Cancel
        onAccepted: root.backend.setSubtitlePosition(positionX.value, positionY.value)
        GridLayout {
            columns: 2
            focus: true
            Keys.onShortcutOverride: event => {
                if (event.key === Qt.Key_Escape)
                    event.accepted = true
            }
            Keys.onEscapePressed: positionDialog.reject()
            Label { text: "X" }
            SpinBox { id: positionX; from: 0; to: 9999; editable: true; Accessible.name: "X" }
            Label { text: "Y" }
            SpinBox { id: positionY; from: 0; to: 9999; editable: true; Accessible.name: "Y" }
        }
    }

    Popup {
        id: suggestionPopup
        property var matches: []
        parent: root
        width: 114
        height: Math.min(155, suggestionList.count * root.fieldHeight + 6)
        padding: 3
        rightPadding: suggestionBar.implicitWidth + 5
        focus: false
        contentItem: ListView {
            id: suggestionList
            clip: true
            model: suggestionPopup.matches
            delegate: ItemDelegate {
                required property string modelData
                required property int index
                width: ListView.view.width
                height: root.fieldHeight
                text: modelData
                highlighted: suggestionList.currentIndex === index
                onClicked: root.useSuggestion(modelData)
            }
            ScrollBar.vertical: ScrollBar {
                id: suggestionBar
                parent: suggestionList.parent
                x: suggestionList.x + suggestionList.width + 2
                y: suggestionList.y
                height: suggestionList.height
                policy: ScrollBar.AsNeeded
            }
        }
    }
}
