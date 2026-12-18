// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

EditorDialog {
    id: root
    required property var backend
    required property string initial
    signal insert(string character, string code)
    anchors.centerIn: parent
    width: Math.min(500, parent.width - 32)
    title: KI18n.i18n("Insert Unicode Character")
    modal: true
    padding: 16
    readonly property int code: parseInt(input.text, 16) || 0
    function valid(n) {
        return n === 9 || n === 10 || n === 13 || (n >= 32 && n <= 0x10ffff && !(n >= 0xd800 && n <= 0xdfff) && !(n >= 127 && n <= 159));
    }
    function step(direction) {
        let next = code + direction;
        if (next < 9 || next > 0x10ffff)
            next = direction > 0 ? 9 : 0x10ffff;
        else if (next >= 11 && next <= 12)
            next = direction > 0 ? 13 : 10;
        else if (next >= 14 && next <= 31)
            next = direction > 0 ? 32 : 13;
        else if (next >= 127 && next <= 159)
            next = direction > 0 ? 160 : 126;
        else if (next >= 0xd800 && next <= 0xdfff)
            next = direction > 0 ? 0xe000 : 0xd7ff;
        input.text = Number(next).toString(16).toUpperCase();
    }
    onOpened: {
        input.text = initial;
        input.forceActiveFocus();
        input.selectAll();
    }
    onAccepted: if (valid(code))
        insert(String.fromCodePoint(code), input.text)
    contentItem: ColumnLayout {
        spacing: 12
        RowLayout {
            Label {
                text: "U+"
            }
            Wunjo.SettingsField {
                id: input
                validator: RegularExpressionValidator {
                    regularExpression: /[0-9a-fA-F]{1,6}/
                }
                onAccepted: if (root.valid(root.code))
                    root.accept()
                Keys.onUpPressed: root.step(-1)
                Keys.onDownPressed: root.step(1)
            }
            Wunjo.SettingsIconButton {
                symbol: "go-previous"
                label: KI18n.i18n("Previous character")
                onClicked: root.step(-1)
            }
            Wunjo.SettingsIconButton {
                symbol: "go-next"
                label: KI18n.i18n("Next character")
                onClicked: root.step(1)
            }
        }
        RowLayout {
            WheelHandler {
                onWheel: event => root.step(event.angleDelta.y > 0 ? 1 : -1)
            }
            Repeater {
                model: 9
                ToolButton {
                    required property int index
                    readonly property int n: root.code + index - 4
                    text: root.valid(n) ? String.fromCodePoint(n) : ""
                    checked: index === 4
                    font.pixelSize: checked ? 32 : 19
                    Layout.fillWidth: true
                    Layout.preferredWidth: 42
                    Layout.preferredHeight: 60
                    onClicked: if (root.valid(n))
                        input.text = n.toString(16).toUpperCase()
                }
            }
        }
        ScrollView {
            id: info
            Layout.fillWidth: true
            contentWidth: availableWidth
            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
            Layout.preferredHeight: 122
            clip: true
            Label {
                width: info.availableWidth - 18
                wrapMode: Text.WrapAnywhere
                textFormat: Text.RichText
                text: root.backend.unicodeInfo(root.code)
                onLinkActivated: link => Qt.openUrlExternally(link)
            }
        }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            Button {
                text: KI18n.i18n("Insert")
                enabled: root.valid(root.code)
                onClicked: root.accept()
            }
            Button {
                text: KI18n.i18n("Cancel")
                onClicked: root.reject()
            }
        }
    }
}
