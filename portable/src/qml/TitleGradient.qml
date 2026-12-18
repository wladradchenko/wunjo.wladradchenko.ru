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
    property var entries: []
    property int selected: -1
    property string first: "#ffffff"
    property string last: "#000000"
    property int start: 0
    property int end: 100
    property int angle: 90
    readonly property string dataString: [first, last, start, end, angle].join(";")
    readonly property bool validName: nameField.text.trim().length > 0 && !entries.some((v, i) => i !== selected && v.name === nameField.text.trim())
    signal apply(string gradient)
    anchors.centerIn: parent
    modal: true
    title: KI18n.i18n("Edit Gradients")
    padding: 16
    width: Math.min(480, parent.width - 32)

    function show(data) {
        entries = backend.gradients.slice();
        const i = entries.findIndex(v => v.data === data);
        if (data && i < 0)
            addEntry(data);
        else
            selectEntry(Math.max(0, i));
        open();
    }

    function selectEntry(i) {
        selected = i;
        const v = entries[i];
        nameField.text = v.name;
        const parts = v.data.split(";");
        first = parts[0];
        last = parts[1];
        start = Number(parts[2]);
        end = Number(parts[3]);
        angle = Number(parts[4]);
        presets.positionViewAtIndex(i, ListView.Contain);
    }

    function storeEntry() {
        const list = entries.slice();
        list[selected] = {
            name: nameField.text.trim(),
            data: dataString
        };
        entries = list;
    }

    function addEntry(data) {
        let number = entries.length + 1;
        let name = KI18n.i18n("Gradient %1", number);
        while (entries.some(v => v.name === name))
            name = KI18n.i18n("Gradient %1", ++number);
        entries = entries.concat([
            {
                name,
                data
            }
        ]);
        selectEntry(entries.length - 1);
    }

    component Sample: Canvas {
        required property string definition
        property bool letters: false
        onDefinitionChanged: requestPaint()
        onPaint: {
            const parts = definition.split(";");
            if (parts.length < 5)
                return;
            const ctx = getContext("2d");
            ctx.clearRect(0, 0, width, height);
            const radians = Number(parts[4]) * Math.PI / 180;
            const dx = Math.cos(radians) * width;
            const dy = Math.sin(radians) * height;
            const x = dx < 0 ? width : 0;
            const y = dy < 0 ? height : 0;
            const gradient = ctx.createLinearGradient(x, y, x + dx, y + dy);
            gradient.addColorStop(Number(parts[2]) / 100, parts[0]);
            gradient.addColorStop(Number(parts[3]) / 100, parts[1]);
            ctx.fillStyle = gradient;
            if (letters) {
                ctx.font = "bold " + Math.round(height * 0.99) + "px sans-serif";
                ctx.textAlign = "center";
                ctx.textBaseline = "alphabetic";
                ctx.fillText("Ax", width / 2, height * 0.86);
            } else {
                ctx.fillRect(0, 0, width, height);
            }
        }
    }
    component Parameter: RowLayout {
        required property int amount
        property int maximum: 100
        required property string label
        signal edited(int n)
        Slider {
            Layout.fillWidth: true
            from: 0
            to: parent.maximum
            value: parent.amount
            Accessible.name: parent.label
            onMoved: parent.edited(Math.round(value))
        }
        Wunjo.SettingsSpinBox {
            Layout.preferredWidth: 82
            from: 0
            to: parent.maximum
            number: parent.amount
            Accessible.name: parent.label
            onNumberEdited: n => parent.edited(n)
        }
    }
    contentItem: ColumnLayout {
        spacing: 10
        RowLayout {
            spacing: 0
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(112, root.parent.height * 0.18)
            Sample {
                Layout.fillWidth: true
                Layout.fillHeight: true
                definition: root.dataString
            }
            Rectangle {
                Layout.fillWidth: true
                Layout.fillHeight: true
                color: "#404144"
                Sample {
                    anchors.fill: parent
                    letters: true
                    definition: root.dataString
                }
            }
        }
        GridLayout {
            columns: 3
            columnSpacing: 10
            Label {
                text: KI18n.i18n("Start color")
            }
            Wunjo.TitleColor {
                value: root.first
                label: KI18n.i18n("Start color")
                onEdited: c => root.first = c
            }
            Parameter {
                label: KI18n.i18n("Start position (%)")
                amount: root.start
                onEdited: n => root.start = n
            }
            Label {
                text: KI18n.i18n("End color")
            }
            Wunjo.TitleColor {
                value: root.last
                label: KI18n.i18n("End color")
                onEdited: c => root.last = c
            }
            Parameter {
                label: KI18n.i18n("End position (%)")
                amount: root.end
                onEdited: n => root.end = n
            }
            Label {
                text: KI18n.i18n("Angle (°)")
                Layout.columnSpan: 2
            }
            Parameter {
                label: KI18n.i18n("Angle")
                amount: root.angle
                maximum: 360
                onEdited: n => root.angle = n
            }
        }
        RowLayout {
            Label {
                text: KI18n.i18n("Name")
            }
            Wunjo.SettingsField {
                id: nameField
                placeholderText: KI18n.i18n("Gradient name")
                color: root.validName ? palette.text : "#d95252"
                ToolTip.visible: !root.validName && activeFocus
                ToolTip.text: KI18n.i18n("Enter a unique gradient name.")
            }
            Wunjo.SettingsIconButton {
                symbol: "list-add"
                label: KI18n.i18n("Add gradient")
                enabled: root.validName
                onClicked: {
                    root.storeEntry();
                    root.addEntry(root.dataString);
                    nameField.forceActiveFocus();
                    nameField.selectAll();
                }
            }
            Wunjo.SettingsIconButton {
                symbol: "edit-delete"
                label: KI18n.i18n("Remove gradient")
                enabled: root.entries.length > 1
                onClicked: {
                    root.entries = root.entries.filter((v, i) => i !== root.selected);
                    root.selectEntry(Math.min(root.selected, root.entries.length - 1));
                }
            }
        }
        ListView {
            id: presets
            Layout.fillWidth: true
            Layout.preferredHeight: 40 * Math.min(3, root.entries.length)
            clip: true
            model: root.entries
            currentIndex: root.selected
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar {}
            delegate: ItemDelegate {
                id: preset
                required property int index
                required property var modelData
                width: presets.width - (presets.contentHeight > presets.height ? 14 : 0)
                height: 40
                padding: 8
                highlighted: root.selected === index
                contentItem: RowLayout {
                    spacing: 10
                    Sample {
                        Layout.preferredWidth: 84
                        Layout.preferredHeight: 20
                        definition: preset.highlighted ? root.dataString : preset.modelData.data
                    }
                    Label {
                        Layout.fillWidth: true
                        elide: Text.ElideRight
                        text: preset.highlighted ? nameField.text : preset.modelData.name
                    }
                }
                onClicked: {
                    if (highlighted || !root.validName)
                        return;
                    const next = index;
                    root.storeEntry();
                    root.selectEntry(next);
                }
            }
        }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            Button {
                text: KI18n.i18n("Apply")
                enabled: root.validName
                onClicked: {
                    root.storeEntry();
                    root.backend.action("gradients", root.entries);
                    root.apply(root.dataString);
                    root.accept();
                }
            }
            Button {
                text: KI18n.i18n("Cancel")
                onClicked: root.reject()
            }
        }
    }
}
