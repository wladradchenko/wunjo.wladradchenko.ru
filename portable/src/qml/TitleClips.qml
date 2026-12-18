// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

import QtQuick.Dialogs as Dialogs

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    required property bool isTemplate
    required property var initial
    property var draft: initial
    property var sample: ({})
    property string unicodeCode: backend.settings.unicode
    title: isTemplate ? KI18n.i18n("Template Title Clip") : KI18n.i18n("Text Clip")
    flags: Qt.Dialog
    width: isTemplate ? 620 : 680
    height: isTemplate ? 570 : 640
    minimumWidth: 480
    minimumHeight: isTemplate ? 400 : 540
    function update(fields) {
        draft = Object.assign({}, draft, fields);
        refresh.restart();
    }
    Component.onCompleted: {
        if (isTemplate) {
            const list = backend.templates;
            const previous = backend.settings.previous;
            const selected = list.find(v => v.path === previous || v.name === previous);
            update({
                path: selected ? selected.path : list.length ? list[0].path : ""
            });
        } else
            refresh.restart();
    }
    Timer {
        id: refresh
        interval: 75
        onTriggered: root.sample = root.backend.clipPreview(root.draft, root.isTemplate)
    }
    Shortcut {
        sequence: "Esc"
        enabled: !unicode.visible && !file.visible
        onActivated: root.close()
    }
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10
        RowLayout {
            visible: root.isTemplate
            Label {
                text: KI18n.i18n("Template")
            }
            EditorComboBox {
                Layout.fillWidth: true
                Layout.minimumWidth: 100
                textRole: "name"
                model: root.backend.templates
                currentIndex: model.findIndex(v => v.path === root.draft.path)
                displayText: currentIndex >= 0 ? currentText : root.draft.path.split("/").pop()
                onActivated: i => root.update({
                        path: model[i].path
                    })
            }
            Wunjo.SettingsIconButton {
                symbol: "document-open"
                label: KI18n.i18n("Open template")
                onClicked: file.open()
            }
        }
        RowLayout {
            visible: !root.isTemplate
            Label {
                text: KI18n.i18n("Name")
            }
            Wunjo.SettingsField {
                text: root.initial.name
                onTextEdited: root.update({
                    name: text
                })
            }
            Label {
                text: KI18n.i18n("Duration")
            }
            Wunjo.MarkerTimecodeField {
                backend: root.backend
                frame: Number(root.draft.duration)
                minimumFrame: 1
                onFrameEdited: v => root.update({
                        duration: v
                    })
            }
        }
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 85
            color: "#232526"
            radius: 4
            Image {
                anchors.centerIn: parent
                width: root.isTemplate ? parent.width : Math.min(parent.width - 24, implicitWidth)
                height: root.isTemplate ? parent.height : Math.min(parent.height - 24, implicitHeight)
                source: root.sample.image || ""
                fillMode: Image.PreserveAspectFit
                clip: true
                cache: false
            }
        }
        Label {
            Layout.fillWidth: true
            wrapMode: Text.Wrap
            visible: text.length > 0
            text: root.sample.message || (root.isTemplate ? KI18n.i18n("The text below replaces %s in the template.") : "")
        }
        RowLayout {
            Label {
                text: KI18n.i18n("Text")
                Layout.fillWidth: true
            }
            Wunjo.SettingsIconButton {
                visible: root.isTemplate
                symbol: "wunjo-insert-unicode"
                label: KI18n.i18n("Insert Unicode character")
                onClicked: unicode.open()
            }
        }
        ScrollView {
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(100, root.height * 0.16)
            TextArea {
                id: input
                text: root.initial.text
                padding: 8
                rightPadding: 20
                wrapMode: TextEdit.Wrap
                placeholderText: KI18n.i18n("Enter text")
                onTextChanged: if (text !== root.draft.text)
                    root.update({
                        text: text
                    })
            }
        }
        Wunjo.TitleComponents {
            visible: !root.isTemplate
            Layout.fillWidth: true
            fonts: root.backend.settings.fonts
            item: root.draft
            simple: true
            onEdited: fields => root.update(fields)
            onUnicode: unicode.open()
        }
        GridLayout {
            visible: !root.isTemplate
            columns: 4
            columnSpacing: 12
            Label {
                text: KI18n.i18n("Text color")
                Layout.fillWidth: true
            }
            Wunjo.TitleColor {
                value: root.draft.fgcolour
                label: KI18n.i18n("Text color")
                onEdited: c => root.update({
                        fgcolour: c
                    })
            }
            Label {
                text: KI18n.i18n("Background")
                Layout.fillWidth: true
            }
            Wunjo.TitleColor {
                value: root.draft.bgcolour
                label: KI18n.i18n("Background")
                onEdited: c => root.update({
                        bgcolour: c
                    })
            }
            Label {
                text: KI18n.i18n("Outline")
            }
            Wunjo.TitleColor {
                value: root.draft.olcolour
                label: KI18n.i18n("Outline")
                onEdited: c => root.update({
                        olcolour: c
                    })
            }
            Label {
                text: KI18n.i18n("Width")
            }
            Wunjo.SettingsSpinBox {
                from: 0
                to: 5000
                number: Number(root.draft.outline)
                onNumberEdited: n => root.update({
                        outline: n
                    })
            }
            Label {
                text: KI18n.i18n("Padding")
            }
            Wunjo.SettingsSpinBox {
                from: 0
                to: 4096
                number: Number(root.draft.pad)
                onNumberEdited: n => root.update({
                        pad: n
                    })
            }
        }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            Button {
                text: KI18n.i18n("OK")
                enabled: !!root.sample.valid && !refresh.running
                onClicked: root.backend.finish(1, root.draft)
            }
            Button {
                text: KI18n.i18n("Cancel")
                onClicked: root.close()
            }
        }
    }
    Dialogs.FileDialog {
        id: file
        currentFolder: root.backend.settings.directory
        nameFilters: ["*.kdenlivetitle"]
        onAccepted: root.update({
            path: root.backend.localPath(selectedFile)
        })
    }
    Wunjo.TitleUnicode {
        id: unicode
        backend: root.backend
        initial: root.unicodeCode
        onInsert: (character, code) => {
            root.unicodeCode = code;
            input.insert(input.cursorPosition, character);
        }
    }
}
