// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo


ColumnLayout {
    id: root
    required property var editor
    readonly property var backend: editor.backend
    readonly property var doc: editor.doc
    readonly property var item: doc.current
    readonly property bool isText: item.type === "text"
    readonly property bool shape: item.type === "rect" || item.type === "ellipse"
    readonly property var options: editor.options
    readonly property var canvas: editor.canvas
    readonly property bool popupVisible: gradient.visible || clear.visible
    spacing: 6
    function properties() {
        tabs.currentIndex = 0;
    }
    component NumberField: Wunjo.SettingsSpinBox {
        required property string field
        property var sourceItem: root.item
        property bool option: false
        from: -9999
        to: 9999
        Layout.preferredWidth: 85
        number: Math.round(Number(sourceItem[field] || 0) * factor)
        Accessible.name: field
        onNumberEdited: n => {
            if (option)
                root.editor.option(field, n);
            else {
                const v = {};
                v[field] = n / factor;
                root.backend.change(v);
            }
        }
    }
    component Tool: Wunjo.SettingsIconButton {
        implicitWidth: 29
    }
    component Caption: Label {
        Layout.fillWidth: true
        wrapMode: Text.Wrap
    }
    RowLayout {
        Layout.fillWidth: true
        Label {
            text: KI18n.i18n("Duration")
            Layout.fillWidth: true
        }
        Wunjo.MarkerTimecodeField {
            backend: root.backend
            frame: root.doc.duration
            minimumFrame: 1
            onFrameEdited: n => root.backend.change({
                    duration: n
                })
        }
    }
    RowLayout {
        enabled: root.doc.selected > 0 && !root.editor.framing
        Label {
            text: KI18n.i18n("Zoom") + " %"
            Layout.fillWidth: true
        }
        NumberField {
            field: "zoom"
            from: 1
            to: 100000
        }
        Repeater {
            model: [["back", "object-order-back", KI18n.i18n("Send to back")], ["down", "object-order-lower", KI18n.i18n("Lower")], ["up", "object-order-raise", KI18n.i18n("Raise")], ["front", "object-order-front", KI18n.i18n("Bring to front")]]
            Tool {
                required property var modelData
                symbol: modelData[1]
                label: modelData[2]
                onClicked: root.backend.action("arrange", modelData[0])
            }
        }
    }
    RowLayout {
        enabled: root.doc.selected > 0 && !root.editor.framing
        Label {
            text: KI18n.i18n("Rotate")
            Layout.fillWidth: true
        }
        Repeater {
            model: ["X", "Y", "Z"]
            RowLayout {
                required property string modelData
                Label {
                    text: parent.modelData
                }
                NumberField {
                    field: "r" + parent.modelData.toLowerCase()
                    from: -360
                    to: 360
                    Layout.preferredWidth: 74
                }
            }
        }
    }
    RowLayout {
        enabled: root.editor.framing || root.doc.selected > 0
        Label {
            text: KI18n.i18n("Align")
            Layout.fillWidth: true
        }
        Repeater {
            model: [["left", "horizontal-left", KI18n.i18n("Align left")], ["center", "horizontal-center", KI18n.i18n("Center horizontally")], ["right", "horizontal-right", KI18n.i18n("Align right")], ["top", "vertical-top", KI18n.i18n("Align top")], ["middle", "vertical-center", KI18n.i18n("Center vertically")], ["bottom", "vertical-bottom", KI18n.i18n("Align bottom")]]
            Tool {
                required property var modelData
                symbol: "align-" + modelData[1]
                label: modelData[2]
                onClicked: root.editor.framing ? root.canvas.alignViewport(modelData[0]) : root.backend.action("align", modelData[0])
            }
        }
    }
    TabBar {
        id: tabs
        Layout.fillWidth: true
        implicitWidth: 360
        spacing: 0
        clip: true
        onCurrentIndexChanged: if (currentIndex !== 2 && root.canvas)
            root.canvas.viewport = ""
        Repeater {
            model: [KI18n.i18n("Properties"), KI18n.i18n("Background"), KI18n.i18n("Animation"), KI18n.i18n("Templates")]
            Wunjo.UnderlineTabButton {
                required property string modelData
                text: modelData
                leftPadding: 5
                rightPadding: 5
                width: Math.max(implicitWidth, root.width / 4)
            }
        }
    }
    Wunjo.SettingsScrollView {
        visible: tabs.currentIndex === 0
        Layout.fillWidth: true
        Layout.fillHeight: true
        padding: 2
        Caption {
            visible: !root.item.type
            text: KI18n.i18n("Choose a tool and click on the canvas, or select an object to edit its properties.")
            opacity: .75
        }
        Caption {
            visible: !!root.item.url
            text: root.item.url || ""
            wrapMode: Text.WrapAnywhere
        }
        Wunjo.TitleComponents {
            visible: root.isText
            Layout.fillWidth: true
            fonts: root.backend.settings.fonts
            item: root.item
            onEdited: fields => root.backend.change(fields)
            onUnicode: root.editor.showUnicode()
        }
        RowLayout {
            visible: root.isText || root.shape
            EditorComboBox {
                model: [KI18n.i18n("Solid color"), KI18n.i18n("Gradient")]
                currentIndex: root.item.gradient ? 1 : 0
                Layout.fillWidth: true
                Layout.minimumWidth: 100
                onActivated: i => root.backend.change({
                        gradient: i ? root.backend.gradients[0].data : ""
                    })
            }
            Wunjo.TitleColor {
                visible: !root.item.gradient
                value: root.item.fill || "white"
                label: KI18n.i18n("Fill color")
                onEdited: c => root.backend.change({
                        fill: c
                    })
            }
            EditorComboBox {
                Layout.fillWidth: true
                Layout.minimumWidth: 65
                visible: !!root.item.gradient
                model: root.backend.gradients
                textRole: "name"
                currentIndex: model.findIndex(v => v.data === root.item.gradient)
                displayText: currentIndex < 0 ? KI18n.i18n("Custom") : currentText
                onActivated: i => root.backend.change({
                        gradient: model[i].data
                    })
            }
            Tool {
                symbol: "edit-entry"
                label: KI18n.i18n("Edit gradients")
                onClicked: gradient.show(root.item.gradient)
            }
        }
        RowLayout {
            visible: root.isText || root.shape
            Caption {
                text: KI18n.i18n("Outline")
            }
            NumberField {
                field: "outline"
                from: 0
                to: root.isText ? 2000 : 500
                decimals: root.isText ? 1 : 0
            }
            Wunjo.TitleColor {
                value: root.item.border || "black"
                label: KI18n.i18n("Outline color")
                onEdited: c => root.backend.change({
                        border: c
                    })
            }
        }
        RowLayout {
            visible: root.item.type === "rect"
            Caption {
                text: KI18n.i18n("Radius")
            }
            NumberField {
                field: "radius"
                to: 1000
                from: 0
                visible: root.item.type === "rect"
            }
        }
        RowLayout {
            visible: root.isText
            Caption {
                text: KI18n.i18n("Text alignment")
            }
            Repeater {
                model: [[1, "left", KI18n.i18n("Left")], [4, "center", KI18n.i18n("Center")], [2, "right", KI18n.i18n("Right")]]
                Tool {
                    required property var modelData
                    label: modelData[2]
                    symbol: "format-justify-" + modelData[1]
                    checked: !!(root.item.align & modelData[0])
                    onClicked: root.backend.change({
                        align: modelData[0]
                    })
                }
            }
        }
        GridLayout {
            visible: root.isText
            columns: 2
            Caption {
                text: KI18n.i18n("Letter spacing")
            }
            NumberField {
                field: "letter"
                from: -5000
                to: 5000
                decimals: 1
            }
            Caption {
                text: KI18n.i18n("Line spacing")
            }
            NumberField {
                field: "line"
                from: -5000
                to: 5000
            }
            Caption {
                text: KI18n.i18n("Tab width")
            }
            NumberField {
                field: "tab"
                from: 1
            }
        }
        CheckBox {
            visible: root.isText
            text: KI18n.i18n("Shadow")
            checked: !!root.item.shadow
            onToggled: root.backend.change({
                shadow: checked
            })
        }
        GridLayout {
            visible: root.isText && !!root.item.shadow
            columns: 3
            Caption {
                text: KI18n.i18n("Blur")
            }
            NumberField {
                field: "blur"
                from: 0
                to: 200
            }
            Wunjo.TitleColor {
                value: root.item.shadowColor || "black"
                label: KI18n.i18n("Shadow color")
                onEdited: c => root.backend.change({
                        shadowColor: c
                    })
            }
            Caption {
                text: KI18n.i18n("Offset X / Y")
            }
            NumberField {
                field: "dx"
            }
            NumberField {
                field: "dy"
            }
        }
        CheckBox {
            visible: root.isText
            text: KI18n.i18n("Typewriter effect")
            checked: !!root.item.writer
            onToggled: root.backend.change({
                writer: checked
            })
        }
        GridLayout {
            visible: root.isText && !!root.item.writer
            columns: 2
            Caption {
                text: KI18n.i18n("Frame step")
            }
            NumberField {
                field: "step"
                to: 240
                from: 1
            }
            Caption {
                text: KI18n.i18n("Variation")
            }
            NumberField {
                field: "sigma"
                to: 240
                from: 0
            }
            Caption {
                text: KI18n.i18n("Seed")
            }
            NumberField {
                field: "seed"
                from: 0
                to: 999999
            }
            Caption {
                text: KI18n.i18n("Expansion mode")
            }
            EditorComboBox {
                model: [KI18n.i18n("By character"), KI18n.i18n("By word"), KI18n.i18n("By line"), KI18n.i18n("Custom")]
                // MLT uses 0 for custom markup and 1, 2, 3 for characters, words and lines.
                readonly property var modes: [1, 2, 3, 0]
                currentIndex: modes.indexOf(root.item.mode)
                onActivated: i => root.backend.change({
                        mode: modes[i]
                    })
            }
        }
    }
    Wunjo.SettingsScrollView {
        visible: tabs.currentIndex === 1
        Layout.fillWidth: true
        Layout.fillHeight: true
        padding: 2
        RowLayout {
            Caption {
                text: KI18n.i18n("Background color")
            }
            Wunjo.TitleColor {
                id: bg
                value: root.doc.background
                label: KI18n.i18n("Background color")
                onEdited: c => root.backend.change({
                        background: c
                    })
            }
        }
        RowLayout {
            Label {
                text: KI18n.i18n("Opacity")
            }
            Slider {
                Layout.fillWidth: true
                from: 0
                to: 255
                value: bg.value.a * 255
                onMoved: root.backend.change({
                    background: Qt.rgba(bg.value.r, bg.value.g, bg.value.b, value / 255).toString()
                })
            }
            Wunjo.SettingsSpinBox {
                number: Math.round(bg.value.a * 255)
                from: 0
                to: 255
                Layout.preferredWidth: 85
                Accessible.name: KI18n.i18n("Background opacity")
                onNumberEdited: n => root.backend.change({
                        background: Qt.rgba(bg.value.r, bg.value.g, bg.value.b, n / 255).toString()
                    })
            }
        }
        RowLayout {
            Caption {
                text: KI18n.i18n("Preview background")
            }
            EditorComboBox {
                model: [KI18n.i18n("Checkered"), KI18n.i18n("Black"), KI18n.i18n("White")]
                currentIndex: root.options.backdrop
                onActivated: i => root.editor.option("backdrop", i)
            }
        }
        RowLayout {
            Caption {
                text: KI18n.i18n("Grid spacing")
            }
            NumberField {
                field: "gridSize"
                option: true
                sourceItem: root.options
                from: 1
                to: 1000
            }
        }
        RowLayout {
            Caption {
                text: KI18n.i18n("Guides X / Y")
            }
            NumberField {
                field: "guideX"
                option: true
                sourceItem: root.options
                from: 0
                to: 99
            }
            NumberField {
                field: "guideY"
                option: true
                sourceItem: root.options
                from: 0
                to: 99
            }
            Wunjo.TitleColor {
                value: root.options.guideColor
                label: KI18n.i18n("Guide color")
                onEdited: c => root.editor.option("guideColor", c)
            }
        }
        CheckBox {
            text: KI18n.i18n("Show safe zones")
            checked: root.options.safe
            onToggled: root.editor.option("safe", checked)
        }
    }
    Wunjo.SettingsScrollView {
        visible: tabs.currentIndex === 2
        Layout.fillWidth: true
        Layout.fillHeight: true
        padding: 2
        Caption {
            text: KI18n.i18n("Select a viewport, then drag its frame or resize it using the corner handle.")
        }
        RowLayout {
            Button {
                text: KI18n.i18n("Start viewport")
                checked: root.canvas.viewport === "start"
                onClicked: {
                    root.canvas.stopTyping();
                    root.canvas.viewport = checked ? "" : "start";
                }
            }
            Button {
                text: KI18n.i18n("End viewport")
                checked: root.canvas.viewport === "end"
                onClicked: {
                    root.canvas.stopTyping();
                    root.canvas.viewport = checked ? "" : "end";
                }
            }
        }
        RowLayout {
            enabled: !!root.canvas.viewport
            Label {
                text: KI18n.i18n("Size")
                Layout.fillWidth: true
            }
            Repeater {
                model: [50, 100, 200]
                Button {
                    required property int modelData
                    text: modelData + "%"
                    onClicked: {
                        const v = root.canvas.viewRect;
                        root.canvas.updateViewport(Qt.rect(v.x, v.y, root.doc.width * modelData / 100, root.doc.height * modelData / 100));
                    }
                }
            }
        }
        CheckBox {
            text: KI18n.i18n("Keep aspect ratio")
            enabled: !!root.canvas.viewport
            checked: root.canvas.lockView
            onToggled: root.canvas.toggleAspect()
        }
        RowLayout {
            enabled: !!root.canvas.viewport
            Button {
                text: KI18n.i18n("Reset")
                onClicked: root.canvas.updateViewport(Qt.rect(0, 0, root.doc.width, root.doc.height))
            }
            Button {
                text: KI18n.i18n("Center")
                onClicked: {
                    const v = root.canvas.viewRect;
                    root.canvas.updateViewport(Qt.rect((root.doc.width - v.width) / 2, (root.doc.height - v.height) / 2, v.width, v.height));
                }
            }
            Button {
                text: KI18n.i18n("Copy other")
                onClicked: root.canvas.updateViewport(root.canvas.viewport === "start" ? root.doc.end : root.doc.start)
            }
        }
    }
    Wunjo.SettingsScrollView {
        visible: tabs.currentIndex === 3
        Layout.fillWidth: true
        Layout.fillHeight: true
        padding: 2
        RowLayout {
            EditorComboBox {
                id: templates
                Layout.fillWidth: true
                Layout.minimumWidth: 80
                model: root.backend.templates
                textRole: "name"
            }
            Button {
                text: KI18n.i18n("Load")
                enabled: templates.currentIndex >= 0
                onClicked: root.editor.openFile(templates.model[templates.currentIndex].path)
            }
            Tool {
                symbol: "folder-open"
                label: KI18n.i18n("Manage Title Templates…")
                onClicked: root.backend.action("templates")
            }
        }
        RowLayout {
            Caption {
                text: KI18n.i18n("Patterns")
            }
            Slider {
                from: 1
                to: 4
                stepSize: 1
                value: root.options.tiles
                onMoved: root.editor.option("tiles", Math.round(value))
                Layout.preferredWidth: 95
                Accessible.name: KI18n.i18n("Columns")
            }
            Tool {
                symbol: "list-add"
                label: KI18n.i18n("Add pattern")
                enabled: root.doc.items.length > 0
                onClicked: root.backend.action("savePattern")
            }
            Tool {
                symbol: "edit-clear-all"
                label: KI18n.i18n("Clear patterns")
                enabled: root.backend.patterns.length > 0
                onClicked: clear.open()
                EditorDialog {
                    id: clear
                    parent: Overlay.overlay
                    title: KI18n.i18n("Clear all patterns?")
                    modal: true
                    anchors.centerIn: parent
                    standardButtons: Dialog.Yes | Dialog.Cancel
                    onAccepted: root.backend.action("clearPatterns")
                }
            }
        }
        GridLayout {
            columns: root.options.tiles
            Repeater {
                model: root.backend.patterns
                Button {
                    id: patternButton
                    required property int index
                    required property url modelData
                    Layout.fillWidth: true
                    Layout.preferredHeight: 96
                    contentItem: Image {
                        source: patternButton.modelData
                        fillMode: Image.PreserveAspectFit
                    }
                    onClicked: root.backend.action("pattern", index)
                    Tool {
                        anchors.right: parent.right
                        symbol: "edit-delete"
                        label: KI18n.i18n("Remove")
                        onClicked: root.backend.action("removePattern", patternButton.index)
                    }
                }
            }
        }
    }
    Wunjo.TitleGradient {
        id: gradient
        parent: Overlay.overlay
        backend: root.backend
        onApply: g => root.backend.change({
                gradient: g
            })
    }
}
