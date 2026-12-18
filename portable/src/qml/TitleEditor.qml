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
    required property bool editing
    required property bool timeline
    required property string external
    readonly property var doc: backend.scene
    readonly property var item: doc.current
    property var options: backend.settings
    property bool live: options.live
    Component.onCompleted: if (live)
        backend.seek(options.position, true)
    readonly property bool framing: surface.viewport !== ""
    readonly property bool linked: framing ? surface.lockView : !!item.linked
    readonly property real objectWidth: framing ? surface.viewRect.width : (item.w || 1) * (item.zoom || 100) / 100
    readonly property real objectHeight: framing ? surface.viewRect.height : (item.h || 1) * (item.zoom || 100) * (item.stretch || 1) / 100
    property string tool: "select"
    property alias canvas: surface
    property string notice: ""
    property string pendingFile: ""
    readonly property bool canSelect: surface.activeFocus && !surface.viewport && !inspector.popupVisible
    width: 1140
    height: 748
    minimumWidth: 860
    minimumHeight: 560
    flags: Qt.Dialog
    title: KI18n.i18n("Title Clip")
    function option(key, value) {
        const next = Object.assign({}, options);
        next[key] = value;
        options = next;
    }
    function openFile(path) {
        pendingFile = path;
        if (doc.items.length)
            replace.open();
        else
            backend.load(path);
    }
    function showUnicode() {
        if (item.type === "text")
            unicode.open();
    }
    function requestSave(addToProject, overwrite = false) {
        saveFile.addToProject = addToProject;
        saveFile.overwrite = overwrite;
        if (doc.items.some(layer => layer.linkedImage))
            embedImages.open();
        else
            continueSave(false);
    }
    function continueSave(embed) {
        saveFile.embed = embed;
        if (saveFile.overwrite)
            finish(3);
        else
            saveFile.open();
    }
    function finish(result, addFile = "") {
        backend.finish(result, Object.assign({}, options, {
            replace: replaceTimeline.checked,
            embed: saveFile.embed,
            addFile: addFile
        }));
    }
    function choose(name) {
        surface.stopTyping();
        surface.viewport = "";
        inspector.properties();
        tool = name;
        if (tool === "image") {
            imageFile.open();
            tool = "select";
        }
    }
    function run(command) {
        surface.stopTyping();
        backend.action(command);
    }
    onClosing: finish(0)
    Connections {
        target: root.backend
        function onWarning(text) {
            root.notice = text;
        }
    }
    onVisibleChanged: if (visible)
        surface.forceActiveFocus()
    Shortcut {
        sequence: "Ctrl+T"
        enabled: root.canSelect
        onActivated: root.backend.action("select", "text")
    }
    Shortcut {
        sequence: "Ctrl+I"
        enabled: root.canSelect
        onActivated: root.backend.action("select", "image")
    }
    Shortcut {
        sequence: "Ctrl+R"
        enabled: root.canSelect
        onActivated: root.backend.action("select", "rect")
    }
    Shortcut {
        sequence: "Ctrl+Shift+A"
        enabled: root.canSelect
        onActivated: root.backend.select(-1)
    }
    Shortcut {
        sequence: "Ctrl+Shift+U"
        enabled: !unicode.visible
        onActivated: root.showUnicode()
    }
    Shortcut {
        sequence: "Ctrl+S"
        onActivated: root.requestSave(false)
    }
    Shortcut {
        sequence: "Ctrl+O"
        onActivated: loadFile.open()
    }
    Shortcut {
        sequence: "Ctrl+A"
        enabled: root.canSelect
        onActivated: root.backend.action("select", "all")
    }
    Shortcut {
        sequence: "Esc"
        enabled: !inspector.popupVisible && !unicode.visible && !replace.visible && !externalSave.visible && !embedImages.visible && !missingDetails.visible && !saveFile.visible && !loadFile.visible && !imageFile.visible && surface.typing < 0
        onActivated: if (root.tool !== "select" || surface.viewport)
            root.choose("select")
        else
            root.finish(0)
    }
    component Tool: Wunjo.SettingsIconButton {
        implicitWidth: 30
    }
    component PositionField: RowLayout {
        required property string axis
        readonly property bool horizontal: axis === "x"
        readonly property string reverseKey: horizontal ? "reverseX" : "reverseY"
        readonly property bool reversed: !root.framing && !!root.item[reverseKey]
        readonly property real edge: horizontal ? root.doc.width - (root.item.bounds?.width || 0) : root.doc.height - (root.item.bounds?.height || 0)
        spacing: 2
        ToolButton {
            text: (parent.reversed ? "−" : "+") + parent.axis.toUpperCase()
            enabled: !root.framing
            checked: parent.reversed
            ToolTip.visible: hovered
            ToolTip.text: KI18n.i18n("Switch coordinate origin")
            onClicked: {
                const change = {};
                change[parent.reverseKey] = !parent.reversed;
                root.backend.change(change);
            }
        }
        Wunjo.SettingsSpinBox {
            from: -99999
            to: 99999
            Layout.preferredWidth: 89
            number: Math.round(root.framing ? surface.viewRect[parent.axis] : parent.reversed ? parent.edge - root.item[parent.axis] : root.item[parent.axis] || 0)
            onNumberEdited: n => {
                const change = {};
                if (root.framing) {
                    const v = surface.viewRect;
                    surface.updateViewport(Qt.rect(parent.horizontal ? n : v.x, parent.horizontal ? v.y : n, v.width, v.height));
                    return;
                }
                change[parent.axis] = parent.reversed ? parent.edge - n : n;
                root.backend.change(change);
            }
        }
    }
    ColumnLayout {
        id: editorBody
        // Reserve the tool keys before desktop menu mnemonics can consume them.
        readonly property var tools: ({
                S: "select",
                T: "text",
                R: "rect",
                E: "ellipse",
                I: "image",
                D: "templates"
            })
        function toolForKey(event) {
            if (event.modifiers !== Qt.AltModifier)
                return "";
            return tools[String.fromCharCode(event.key)] || "";
        }
        Keys.onShortcutOverride: event => {
            if (editorBody.toolForKey(event))
                event.accepted = true;
        }
        Keys.onPressed: event => {
            const tool = editorBody.toolForKey(event);
            if (!tool)
                return;
            event.accepted = true;
            if (tool === "templates")
                root.backend.action("templates");
            else
                root.choose(tool);
        }
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8
        RowLayout {
            spacing: 3
            Repeater {
                model: [["select", "edit-select", KI18n.i18n("Select"), "Alt+S"], ["text", "draw-text", KI18n.i18n("Text"), "Alt+T"], ["rect", "wunjo-insert-rect", KI18n.i18n("Rectangle"), "Alt+R"], ["ellipse", "draw-ellipse", KI18n.i18n("Ellipse"), "Alt+E"], ["image", "insert-image", KI18n.i18n("Add image"), "Alt+I"]]
                Tool {
                    required property var modelData
                    symbol: modelData[1]
                    label: modelData[2] + " (" + modelData[3] + ")"
                    checked: root.tool === modelData[0]
                    onClicked: root.choose(modelData[0])
                }
            }
            Tool {
                symbol: "edit-select-all"
                label: KI18n.i18n("Select by type")
                onClicked: selectMenu.popup()
                EditorMenu {
                    id: selectMenu
                    MenuItem {
                        text: KI18n.i18n("Deselect all")
                        onTriggered: root.backend.select(-1)
                    }
                    MenuItem {
                        text: KI18n.i18n("All")
                        onTriggered: root.backend.action("select", "all")
                    }
                    MenuItem {
                        text: KI18n.i18n("Text")
                        onTriggered: root.backend.action("select", "text")
                    }
                    MenuItem {
                        text: KI18n.i18n("Rectangles")
                        onTriggered: root.backend.action("select", "rect")
                    }
                    MenuItem {
                        text: KI18n.i18n("Ellipses")
                        onTriggered: root.backend.action("select", "ellipse")
                    }
                    MenuItem {
                        text: KI18n.i18n("Images")
                        onTriggered: root.backend.action("select", "image")
                    }
                }
            }
            ToolSeparator {}
            Repeater {
                model: [["undo", KI18n.i18n("Undo"), "Ctrl+Z"], ["redo", KI18n.i18n("Redo"), "Ctrl+Shift+Z"], ["cut", KI18n.i18n("Cut"), "Ctrl+X"], ["copy", KI18n.i18n("Copy"), "Ctrl+C"], ["paste", KI18n.i18n("Paste"), "Ctrl+V"], ["delete", KI18n.i18n("Delete"), "Delete"]]
                Tool {
                    id: editButton
                    required property var modelData
                    readonly property string command: modelData[0]
                    symbol: "edit-" + command
                    label: modelData[1] + " (" + modelData[2] + ")"
                    enabled: command === "undo" ? root.doc.undo : command === "redo" ? root.doc.redo : command === "paste" || root.doc.selected > 0
                    onClicked: root.run(command === "delete" ? "remove" : command)
                    Shortcut {
                        sequence: editButton.modelData[2]
                        enabled: root.canSelect && editButton.enabled
                        onActivated: root.run(editButton.command === "delete" ? "remove" : editButton.command)
                    }
                }
            }
            Item {
                Layout.fillWidth: true
            }
            Tool {
                symbol: "document-open"
                label: KI18n.i18n("Open title")
                onClicked: loadFile.open()
            }
            Tool {
                symbol: "document-save-as"
                label: KI18n.i18n("Save title as")
                onClicked: root.requestSave(false)
            }
        }
        RowLayout {
            enabled: root.framing || root.doc.selected === 1
            spacing: 6
            PositionField {
                axis: "x"
            }
            PositionField {
                axis: "y"
            }
            Label {
                text: KI18n.i18n("Width")
            }
            Wunjo.SettingsSpinBox {
                Layout.preferredWidth: 90
                from: 1
                to: 99999
                number: Math.round(root.objectWidth)
                onNumberEdited: n => surface.resizeItem(n, root.objectHeight, false)
            }
            Tool {
                symbol: "edit-link"
                label: KI18n.i18n("Keep aspect ratio")
                checked: root.linked
                enabled: root.framing || !inspector.isText
                onClicked: {
                    if (root.framing)
                        surface.toggleAspect();
                    else
                        root.backend.change({
                            linked: !root.linked
                        });
                }
            }
            Label {
                text: KI18n.i18n("Height")
            }
            Wunjo.SettingsSpinBox {
                Layout.preferredWidth: 90
                from: 1
                to: 99999
                number: Math.round(root.objectHeight)
                onNumberEdited: n => surface.resizeItem(root.objectWidth, n, true)
            }
            Item {
                Layout.fillWidth: true
            }
            Label {
                visible: !root.framing
                text: KI18n.i18n("Z-Index")
            }
            Wunjo.SettingsSpinBox {
                Layout.preferredWidth: 75
                visible: !root.framing
                from: -5000
                to: 5000
                number: Math.round(root.item.z || 0)
                onNumberEdited: n => root.backend.action("z", n)
            }
        }
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 14
            ColumnLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                Wunjo.TitleCanvas {
                    id: surface
                    editor: root
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                }
                RowLayout {
                    spacing: 4
                    Tool {
                        symbol: "zoom-fit-best"
                        label: KI18n.i18n("Fit to window")
                        onClicked: surface.scaleTo(0)
                    }
                    Tool {
                        symbol: "zoom-original"
                        label: KI18n.i18n("Actual size")
                        onClicked: surface.scaleTo(1)
                    }
                    Slider {
                        from: .01
                        to: 10
                        value: surface.ratio
                        Layout.fillWidth: true
                        Layout.minimumWidth: 50
                        onMoved: surface.scaleTo(value)
                    }
                    Wunjo.SettingsSpinBox {
                        from: 1
                        to: 1000
                        number: Math.round(surface.ratio * 100)
                        Layout.preferredWidth: 75
                        onNumberEdited: n => surface.scaleTo(n / 100)
                    }
                    Label {
                        text: "%"
                    }
                    CheckBox {
                        text: KI18n.i18n("Use grid")
                        checked: root.options.grid
                        onToggled: root.option("grid", checked)
                    }
                    CheckBox {
                        text: KI18n.i18n("Guides")
                        checked: root.options.guides
                        onToggled: root.option("guides", checked)
                    }
                }
            }
            Wunjo.TitleProperties {
                id: inspector
                editor: root
                Layout.fillWidth: false
                Layout.preferredWidth: 398
                Layout.minimumWidth: 384
                Layout.maximumWidth: 398
                Layout.fillHeight: true
            }
        }
        RowLayout {
            visible: root.notice !== "" || root.doc.missing > 0
            Label {
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                text: root.notice || KI18n.i18n("Missing images in this title: %1", root.doc.missing)
            }
            Button {
                visible: !root.notice
                text: KI18n.i18n("Details")
                onClicked: missingDetails.open()
            }
            Button {
                visible: !root.notice
                text: KI18n.i18n("Remove missing images")
                onClicked: root.backend.action("missing")
            }
            Button {
                visible: !!root.notice
                text: KI18n.i18n("Dismiss")
                onClicked: root.notice = ""
            }
        }
        RowLayout {
            CheckBox {
                text: KI18n.i18n("Show timeline")
                checked: root.live
                onToggled: {
                    root.option("live", checked);
                    root.backend.seek(root.options.position, checked);
                }
            }
            Wunjo.MarkerTimecodeField {
                backend: root.backend
                enabled: root.live
                frame: root.options.position
                onFrameEdited: n => {
                    root.option("position", n);
                    root.backend.seek(n, true);
                }
            }
            Item {
                Layout.fillWidth: true
            }
            CheckBox {
                id: replaceTimeline
                visible: root.timeline
                text: KI18n.i18n("Replace on timeline")
            }
            Button {
                visible: root.editing
                text: KI18n.i18n("Create New Title")
                onClicked: root.finish(2)
            }
            Button {
                visible: !root.editing
                text: KI18n.i18n("Save and add to project")
                onClicked: root.requestSave(true)
            }
            Button {
                text: root.editing ? KI18n.i18n("Update Title") : KI18n.i18n("Create Title")
                onClicked: root.external ? externalSave.open() : root.finish(1)
            }
            Button {
                text: KI18n.i18n("Cancel")
                onClicked: root.finish(0)
            }
        }
    }
    Wunjo.TitleUnicode {
        id: unicode
        backend: root.backend
        initial: root.options.unicode
        onInsert: (c, code) => {
            root.option("unicode", code);
            surface.insertCharacter(c);
        }
    }
    Dialogs.FileDialog {
        id: imageFile
        nameFilters: ["Images (*.png *.jpg *.jpeg *.webp *.svg *.gif *.bmp *.tiff)", "*"]
        onAccepted: root.backend.insert("image", Qt.rect(0, 0, 0, 0), selectedFile.toString())
    }
    Dialogs.FileDialog {
        id: loadFile
        currentFolder: root.options.directory
        nameFilters: ["Titles (*.kdenlivetitle)"]
        onAccepted: root.openFile(selectedFile.toString())
    }
    Dialogs.FileDialog {
        id: saveFile
        property bool addToProject: false
        property bool overwrite: false
        property bool embed: false
        currentFolder: root.options.directory
        fileMode: Dialogs.FileDialog.SaveFile
        defaultSuffix: "kdenlivetitle"
        nameFilters: ["Titles (*.kdenlivetitle)"]
        onAccepted: {
            if (addToProject)
                root.finish(3, selectedFile.toString());
            else
                root.backend.save(selectedFile.toString(), embed);
        }
    }
    EditorDialog {
        id: missingDetails
        anchors.centerIn: parent
        modal: true
        padding: 16
        width: Math.min(520, root.width - 48)
        height: Math.min(320, root.height - 48)
        title: KI18n.i18n("Missing images")
        standardButtons: Dialog.Close
        contentItem: ScrollView {
            clip: true
            TextArea {
                readOnly: true
                selectByMouse: true
                wrapMode: TextEdit.WrapAnywhere
                rightPadding: 20
                leftPadding: 8
                text: root.doc.items.filter(layer => layer.missing).map(layer => layer.label).join("\n")
            }
        }
    }
    EditorDialog {
        id: embedImages
        anchors.centerIn: parent
        modal: true
        padding: 16
        title: KI18n.i18n("Save Title")
        contentItem: ColumnLayout {
            spacing: 12
            Label {
                Layout.fillWidth: true
                Layout.preferredWidth: 400
                wrapMode: Text.Wrap
                text: KI18n.i18n("Embed images in this title to share it without the original image files?")
            }
            RowLayout {
                Button {
                    text: KI18n.i18n("Embed Images")
                    onClicked: {
                        embedImages.close();
                        root.continueSave(true);
                    }
                }
                Button {
                    text: KI18n.i18n("Continue without")
                    onClicked: {
                        embedImages.close();
                        root.continueSave(false);
                    }
                }
                Button {
                    text: KI18n.i18n("Cancel")
                    onClicked: embedImages.reject()
                }
            }
        }
    }
    EditorDialog {
        id: replace
        anchors.centerIn: parent
        modal: true
        title: KI18n.i18n("Replace the current title?")
        standardButtons: Dialog.Yes | Dialog.Cancel
        onAccepted: root.backend.load(root.pendingFile)
    }
    EditorDialog {
        id: externalSave
        anchors.centerIn: parent
        modal: true
        title: KI18n.i18n("Save Title")
        padding: 16
        contentItem: ColumnLayout {
            spacing: 12
            Label {
                Layout.fillWidth: true
                wrapMode: Text.WrapAnywhere
                text: KI18n.i18n("You are editing an external title clip.") + "\n" + root.external
            }
            RowLayout {
                Button {
                    text: KI18n.i18n("Save to title file")
                    onClicked: {
                        externalSave.close();
                        root.requestSave(false, true);
                    }
                }
                Button {
                    text: KI18n.i18n("Save in project only")
                    onClicked: root.finish(1)
                }
                Button {
                    text: KI18n.i18n("Cancel")
                    onClicked: externalSave.reject()
                }
            }
        }
    }
}
