// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import QtQuick.Dialogs as Dialogs

ColumnLayout {
    id: root
    required property var card
    required property var field
    readonly property var current: card.state.values[field.key]
    Layout.fillWidth: true
    Layout.minimumWidth: 0
    spacing: 4

    function focusPrompt(): bool {
        if (field.type !== "text" || !controlLoader.item)
            return false
        const input = controlLoader.item as ChatTextArea
        input.editor.forceActiveFocus()
        return true
    }

    function change(value: var) {
        if (current !== value)
            card.panel.controller.editCard(card.cardId, field.key, value)
    }

    Label {
        visible: !!text && !["bool", "set", "media"].includes(root.field.type)
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        text: root.field.label
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
    }
    Loader {
        id: controlLoader
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        sourceComponent: {
            switch (root.field.type) {
            case "text": return textField
            case "enum": return root.field.options.length >= 5 ? combo : tabs
            case "number": return root.field.max > root.field.min ? slider : numeric
            case "bool": return toggle
            case "media":
            case "media_list": return media
            case "set": return voice
            default: return singleLine
            }
        }
    }
    Component {
        id: textField
        ChatTextArea {
            lines: root.field.compact ? 2 : 5
            placeholderText: root.field.placeholder
            editor.objectName: "field-" + root.field.key
            text: root.current ?? ""
            onTextChanged: if (editor.activeFocus) root.change(text)
        }
    }
    Component {
        id: singleLine
        SettingsField {
            text: root.current ?? ""
            placeholderText: root.field.placeholder
            onTextEdited: root.change(text)
        }
    }
    Component {
        id: toggle
        CheckBox {
            objectName: "field-" + root.field.key
            text: root.field.label
            checked: !!root.current
            onClicked: root.change(checked)
        }
    }
    Component {
        id: combo
        EditorComboBox {
            implicitHeight: 32
            model: root.field.labels
            currentIndex: root.field.options.indexOf(root.current)
            onActivated: index => root.change(root.field.options[index])
        }
    }
    Component {
        id: tabs
        Flow {
            id: choices
            Repeater {
                model: root.field.labels
                delegate: UnderlineTabButton {
                    required property int index
                    required property string modelData
                    readonly property string option: root.field.options[index]
                    objectName: root.field.key + "-" + option
                    width: Math.min(implicitWidth, choices.width)
                    text: modelData
                    checkable: false
                    autoExclusive: false
                    checked: root.current === option
                    onClicked: root.change(option)
                }
            }
        }
    }
    Component {
        id: slider
        RowLayout {
            Slider {
                id: control
                objectName: "field-" + root.field.key
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                from: 0
                to: Math.max(1, Math.round((root.field.max - root.field.min) / root.field.step))
                value: Math.round(((root.current ?? 0) - root.field.min) / root.field.step)
                stepSize: 1
                snapMode: Slider.SnapAlways
                readonly property real number: Math.round((root.field.min + value * root.field.step) * 1000) / 1000
                onMoved: root.change(number)
            }
            Label {
                Layout.minimumWidth: 48
                horizontalAlignment: Text.AlignRight
                text: control.number.toFixed(root.field.step >= 1 ? 0 : root.field.step >= 0.1 ? 1 : 2)
            }
        }
    }
    Component {
        id: numeric
        SettingsField {
            id: number
            readonly property real value: root.current ?? 0
            rightPadding: 64
            implicitHeight: 32
            Binding on text {
                when: !number.activeFocus
                value: number.value.toLocaleString(Qt.locale(), "f", 2)
                restoreMode: Binding.RestoreNone
            }
            Row {
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                SettingsIconButton {
                    symbol: "list-remove"
                    label: KI18n.i18n("Decrease")
                    onClicked: root.change(Math.max(-1e9, number.value - 1))
                }
                SettingsIconButton {
                    symbol: "list-add"
                    label: KI18n.i18n("Increase")
                    onClicked: root.change(Math.min(1e9, number.value + 1))
                }
            }
            validator: DoubleValidator { bottom: -1e9; top: 1e9; decimals: 2; notation: DoubleValidator.StandardNotation }
            onEditingFinished: {
                if (acceptableInput)
                    root.change(Number.fromLocaleString(Qt.locale(), text))
                text = value.toLocaleString(Qt.locale(), "f", 2)
            }
            Keys.onUpPressed: root.change(Math.min(1e9, value + 1))
            Keys.onDownPressed: root.change(Math.max(-1e9, value - 1))
        }
    }
    Component {
        id: media
        ChatMedia {
            options: root.card.state.media[root.field.key]
            panel: root.card.panel
            onChoose: (entry, accept, source) => {
                if (source === "file") {
                    mediaFile.entry = entry
                    mediaFile.kind = accept
                    mediaFile.open()
                } else {
                    panel.controller.chooseMedia(root.card.cardId, root.field.key, entry, source, "")
                }
            }
            Dialogs.FileDialog {
                id: mediaFile
                property string entry
                property string kind
                title: root.field.label
                nameFilters: [kind === "audio" ? KI18n.i18n("Audio (*.wav *.mp3 *.m4a *.aac *.ogg *.flac)")
                              : kind === "video" ? KI18n.i18n("Videos (*.mp4 *.mov *.mkv *.webm *.avi)")
                              : KI18n.i18n("Images (*.png *.jpg *.jpeg *.webp *.bmp)")]
                onAccepted: root.card.panel.controller.chooseMedia(root.card.cardId, root.field.key, entry, "file", selectedFile)
            }
            onRemove: name => {
                if (!name) {
                    root.change(null)
                    return
                }
                const remaining = Object.assign({}, root.current)
                delete remaining[name]
                root.change(remaining)
            }
        }
    }
    Component {
        id: voice
        ChatVoice {
            panel: root.card.panel
            plugin: root.card.plugin
            kind: root.field.kind
            selected: root.current ?? ""
            onChoose: file => root.change(file)
            onUpload: audioFile.open()
            Dialogs.FileDialog {
                id: audioFile
                title: KI18n.i18n("Upload voice")
                nameFilters: root.field.filter ? root.field.filter.split(";;") : [KI18n.i18n("Audio (*.wav *.mp3 *.m4a *.aac *.ogg *.flac)")]
                onAccepted: root.card.panel.controller.uploadVoice(root.card.cardId, root.field.key, selectedFile)
            }
        }
    }
}
