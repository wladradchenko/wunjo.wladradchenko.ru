// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import org.kde.ki18n
import online.wunjo.make as Wunjo

ColumnLayout {
    id: root
    required property var host
    required property string kind
    required property string label
    required property string comment
    property bool available: true
    property int progress: -1
    property string answer
    property bool choosingFile
    property bool saveFile
    property url folder
    property url initialFile
    property var filters: []
    property int frame
    property int lastFrame
    property var timecode
    property bool checked
    property int method: 0
    property string value
    property string warning
    property var choices: []
    property var names: []
    property var tokens: []
    property int selected: -1
    property bool compact
    property bool showComment
    property string editIcon
    property string editLabel
    property var libraryAction: null
    spacing: 3

    Loader {
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        sourceComponent: {
            switch (root.kind) {
            case "job": return jobEditor
            case "buttons": return buttonsEditor
            case "unsupported": return unsupportedEditor
            case "position": return positionEditor
            case "copy": return copyEditor
            case "text": return keywordEditor
            case "font": return familyEditor
            case "choice": return choiceEditor
            case "path": return pathEditor
            case "wipe": return wipeEditor
            default: return switchEditor
            }
        }
    }

    Label {
        Layout.fillWidth: true
        visible: root.showComment && text.length > 0
        text: root.comment
        wrapMode: Text.Wrap
    }
    Label {
        visible: root.warning.length > 0
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        padding: 6
        text: root.warning
        wrapMode: Text.Wrap
        textFormat: Text.RichText
        onLinkActivated: link => root.host.command("link", link)
        background: Rectangle {
            radius: 4
            color: Qt.tint(root.palette.window, "#20e9ad4a")
            border.color: "#99e9ad4a"
        }
    }

    component Choice: Wunjo.EffectChoice {
        Accessible.name: root.label
    }

    Component {
        id: positionEditor
        GridLayout {
            columns: root.width < 180 ? 1 : 2
            rowSpacing: 0
            Slider {
                Layout.fillWidth: true
                Layout.minimumWidth: 30
                implicitHeight: 27
                from: 0
                to: root.lastFrame
                value: root.frame
                snapMode: Slider.SnapAlways
                wheelEnabled: false
                onMoved: root.host.command("frame", Math.round(value))
            }
            Wunjo.MarkerTimecodeField {
                backend: root.timecode
                frame: root.frame
                maximumFrame: root.lastFrame
                implicitHeight: 27
                Layout.preferredWidth: Math.min(root.width, 141)
                Layout.minimumWidth: 0
                onFrameEdited: value => root.host.command("frame", value)
            }
        }
    }

    Component {
        id: copyEditor
        RowLayout {
            Wunjo.SettingsIconButton {
                symbol: "edit-copy"
                label: KI18n.i18n("Copy")
                implicitHeight: 27
                onClicked: root.host.command("copy", true)
            }
            Label {
                Layout.fillWidth: true
                text: root.label
                textFormat: Text.PlainText
                font.underline: true
                color: palette.link
                wrapMode: Text.Wrap
                TapHandler { onTapped: root.host.command("copy", true) }
            }
        }
    }

    Component {
        id: familyEditor
        Choice {
            id: families
            model: Qt.fontFamilies()
            delegate: SettingsListItem {
                required property int index
                width: families.popup.availableWidth - 10
                height: 30
                text: families.textAt(index)
                font.family: text
                highlighted: index === families.highlightedIndex
            }
            currentIndex: Math.max(0, model.indexOf(root.value))
            displayText: root.value || currentText
            onActivated: index => root.host.command("value", textAt(index))
        }
    }

    Component {
        id: choiceEditor
        RowLayout {
            spacing: 2
            Choice {
                id: combo
                model: root.choices
                textRole: "text"
                currentIndex: root.selected
                onActivated: index => {
                    root.host.command("select", index)
                    currentIndex = Qt.binding(() => root.selected)
                }
                delegate: ItemDelegate {
                    id: option
                    required property var modelData
                    required property int index
                    width: combo.popup.availableWidth - 10
                    highlighted: combo.highlightedIndex === index
                    contentItem: RowLayout {
                        Image {
                            Layout.preferredWidth: 45
                            Layout.preferredHeight: 27
                            source: option.modelData.image
                            sourceSize.width: 90
                            asynchronous: true
                            visible: source.toString().length > 0
                            fillMode: Image.PreserveAspectFit
                        }
                        Label {
                            Layout.fillWidth: true
                            text: option.modelData.text
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                        }
                    }
                    ToolTip.visible: hovered && modelData.hint.length > 0
                    ToolTip.text: modelData.hint
                }
            }
            Wunjo.SettingsIconButton {
                visible: root.editIcon.length > 0
                symbol: root.editIcon
                label: root.editLabel
                implicitHeight: 27
                onClicked: root.host.command("edit", true)
            }
            Wunjo.SettingsIconButton {
                visible: !!root.libraryAction
                symbol: "folder-open"
                label: root.libraryAction?.text ?? ""
                implicitHeight: 27
                onClicked: Qt.callLater(root.libraryAction.trigger)
            }
        }
    }

    Component {
        id: pathEditor
        RowLayout {
            Wunjo.SettingsField {
                id: path
                text: root.value
                implicitHeight: 27
                onEditingFinished: {
                    if (text !== root.value)
                        root.host.command("path", text)
                    text = Qt.binding(() => root.value)
                }
            }
            Wunjo.SettingsIconButton {
                symbol: "folder-open"
                label: KI18n.i18n("Open")
                implicitHeight: 27
                onClicked: root.host.command("browse", true)
            }
        }
    }

    Component {
        id: switchEditor
        RowLayout {
            spacing: 4
            CheckBox {
                id: toggle
                implicitHeight: 25
                Accessible.name: root.label
                checked: root.checked
                onClicked: root.host.command("switch", {checked: checked, method: root.method})
            }
            Choice {
                visible: root.kind === "method"
                model: root.names
                currentIndex: root.method
                onActivated: index => root.host.command("switch", {checked: toggle.checked, method: index})
            }
        }
    }

    Component {
        id: keywordEditor
        ColumnLayout {
            spacing: 3
            Label { text: root.label }
            ScrollView {
                Layout.fillWidth: true
                Layout.preferredHeight: root.compact ? 58 : 112
                TextArea {
                    id: editor
                    text: root.value
                    placeholderText: root.tokens.length ? "" : root.comment
                    wrapMode: TextEdit.Wrap
                    rightPadding: 14
                    selectByMouse: true
                    textFormat: TextEdit.PlainText
                    onTextChanged: if (text !== root.value) root.host.command("value", text)
                }
            }
            Choice {
                visible: root.tokens.length > 0
                model: [KI18n.i18n("Insert a Keyword…")].concat(Array.from(root.names))
                onActivated: index => {
                    if (index > 0) {
                        editor.insert(editor.cursorPosition, root.tokens[index - 1])
                        editor.forceActiveFocus()
                        currentIndex = 0
                    }
                }
            }
        }
    }

    component Endpoint: ColumnLayout {
        id: side
        required property int index
        readonly property var positions: ["0% -100%", "-100% 0%", "0% 0%", "100% 0%", "0% 100%"]
        readonly property var fields: ((root.value.split(";")[index] || "").split("=")[1] || "").trim().split(/\s+/)
        readonly property int direction: {
            const match = positions.indexOf(fields[0] + " " + fields[1])
            return match < 0 ? 2 : match
        }
        readonly property int alpha: fields.length === 5 ? parseInt(fields[4]) : 100
        Layout.fillWidth: true
        spacing: 2
        function update(pos, opacity) {
            const frames = root.value.split(";")
            frames[index] = (index ? "-1=" : "0=") + positions[pos] + " 100% 100% " + opacity + "%"
            root.host.command("value", frames.join(";"))
        }
        Label {
            Layout.alignment: Qt.AlignHCenter
            text: side.index ? KI18n.i18n("End") : KI18n.i18n("Start")
        }
        GridLayout {
            Layout.alignment: Qt.AlignHCenter
            columns: 3
            columnSpacing: 1
            rowSpacing: 1
            Repeater {
                model: ["arrow-up","arrow-left","align-horizontal-center","arrow-right","arrow-down"]
                Wunjo.SettingsIconButton {
                    id: directionButton
                    required property int index
                    required property string modelData
                    Layout.row: index === 0 ? 0 : index === 4 ? 2 : 1
                    Layout.column: index === 1 ? 0 : index === 3 ? 2 : 1
                    implicitHeight: 25
                    implicitWidth: 26
                    symbol: modelData
                    label: [KI18n.i18n("Up"),KI18n.i18n("Left"),KI18n.i18n("Center"),KI18n.i18n("Right"),KI18n.i18n("Down")][index]
                    checked: side.direction === index
                    background: Rectangle {
                        radius: 4
                        color: directionButton.checked ? Qt.alpha(directionButton.palette.highlight, 0.4)
                            : directionButton.hovered ? Qt.alpha(directionButton.palette.highlight, 0.16) : "transparent"
                    }
                    onClicked: side.update(index, side.alpha)
                }
            }
        }
        Label { text: KI18n.i18n("Transparency:") + " " + side.alpha + "%" }
        Slider {
            Layout.fillWidth: true
            from: 0
            to: 100
            value: side.alpha
            onMoved: side.update(side.direction, Math.round(value))
        }
    }
    Component {
        id: wipeEditor
        ColumnLayout {
            spacing: 2
            Label { text: root.label }
            GridLayout {
                Layout.fillWidth: true
                columns: width < 275 ? 1 : 2
                columnSpacing: 10
                Endpoint { index: 0 }
                Endpoint { index: 1 }
            }
        }
    }

    Component {
        id: unsupportedEditor
        Label { text: root.value; elide: Text.ElideRight }
    }

    Component {
        id: buttonsEditor
        RowLayout {
            Repeater {
                model: root.choices
                Wunjo.SettingsIconButton {
                    required property var modelData
                    symbol: modelData.icon
                    label: modelData.label
                    checkable: true
                    Layout.fillWidth: true
                }
            }
        }
    }

    Component {
        id: jobEditor
        ColumnLayout {
            spacing: 2
            Wunjo.SettingsActionButton {
                Layout.minimumWidth: 0
                Layout.fillWidth: true
                text: root.value
                enabled: root.available
                onClicked: root.host.command("run", true)
            }
            ProgressBar {
                Layout.fillWidth: true
                Layout.preferredHeight: 4
                visible: root.progress >= 0
                to: 100
                value: root.progress
            }
            Label {
                Layout.fillWidth: true
                visible: !!root.answer
                text: root.answer
                textFormat: Text.RichText
                wrapMode: Text.Wrap
                onLinkActivated: link => Qt.openUrlExternally(link)
            }
        }
    }

    Loader {
        active: root.choosingFile
        visible: false
        sourceComponent: Dialogs.FileDialog {
            fileMode: root.saveFile ? Dialogs.FileDialog.SaveFile : Dialogs.FileDialog.OpenFile
            currentFolder: root.folder
            nameFilters: root.filters
            Component.onCompleted: {
                if (root.initialFile.toString())
                    selectedFile = root.initialFile
                open()
            }
            onAccepted: {
                root.host.command("fileSelected", selectedFile)
                root.choosingFile = false
            }
            onRejected: root.choosingFile = false
        }
    }
}
