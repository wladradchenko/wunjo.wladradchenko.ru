// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ApplicationWindow {
    id: window
    palette: EditorPalette {}
    required property var backend
    readonly property var info: backend.initial
    readonly property bool properties: info.properties
    readonly property bool many: info.files.length > 1
    readonly property bool replacing: many && method.currentIndex === 1
    readonly property int position: many && method.currentIndex === 2 ? placement.currentIndex + 1 : 0
    readonly property var preview: properties && many ? null
        : backend.preview(pattern.text, start.value, replacing ? find.text : "", position)
    property int mask: 0
    property int mode: info.mode
    property string failure: ""
    objectName: properties ? "mediaProperties" : "mediaRename"
    title: properties ? KI18n.i18n("Properties") : KI18n.i18n("Rename")
    minimumWidth: 390
    minimumHeight: properties ? 365 : many ? 330 : layout.implicitHeight + 28
    width: properties || many ? 550 : 420
    height: properties ? 398 : many ? 360 : minimumHeight
    color: palette.window

    function save() {
        if (preview?.changed) {
            failure = backend.accept(pattern.text, start.value, replacing ? find.text : "", position)
            if (failure) return
        }
        if (properties) {
            if (apps.currentIndex > 0) backend.prefer(apps.currentIndex)
            if (info.permissions) backend.access(mode, mask, owner.text !== info.owner ? owner.text : "",
                                                 group.text !== info.group ? group.text : "", recursive.checked)
        }
        close()
    }
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: window.close() }
    onVisibleChanged: if (visible && !properties) {
        pattern.forceActiveFocus()
        pattern.select(0, many ? pattern.text.length - 2 : info.stem)
    }

    ColumnLayout {
        id: layout
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10
        TabBar {
            id: tabs
            objectName: "fileTabs"
            visible: window.properties
            Layout.fillWidth: true
            background: Item {}
            UnderlineTabButton { text: KI18n.i18n("General") }
            UnderlineTabButton { text: KI18n.i18n("Permissions") }
            UnderlineTabButton { text: KI18n.i18n("Checksums"); visible: window.info.checksum }
        }
        ColumnLayout {
            visible: tabs.currentIndex === 0
            Layout.fillWidth: true
            spacing: 8
            Label {
                visible: !window.properties || window.many
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                textFormat: Text.PlainText
                text: window.many ? KI18n.i18np("%1 item", "%1 items", window.info.files.length)
                    : KI18n.i18n("Rename “%1” to", window.info.files[0].name)
            }
            EditorComboBox {
                id: method
                objectName: "renameMethod"
                visible: window.many && !window.properties
                Layout.fillWidth: true
                model: [KI18n.i18n("Enumerate"), KI18n.i18n("Replace text"), KI18n.i18n("Add text")]
                onActivated: {
                    pattern.text = currentIndex ? "" : KI18n.i18n("New name") + " #"
                    window.failure = ""
                }
            }
            EditorComboBox {
                id: placement
                visible: window.position !== 0
                Layout.fillWidth: true
                model: [KI18n.i18n("Before filename"), KI18n.i18n("After filename")]
            }
            SettingsField {
                id: find
                visible: window.replacing
                placeholderText: KI18n.i18n("Find")
                onTextChanged: window.failure = ""
            }
            SettingsField {
                id: pattern
                objectName: "fileName"
                visible: !window.properties || !window.many
                text: window.many ? KI18n.i18n("New name") + " #" : window.info.files[0].name
                placeholderText: window.replacing ? KI18n.i18n("Replace with") : KI18n.i18n("Name")
                onTextChanged: window.failure = ""
                onAccepted: if (accept.enabled) window.save()
            }
            RowLayout {
                visible: window.many && !window.properties && method.currentIndex === 0
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    text: KI18n.i18n("Replace # with numbers starting at")
                }
                NumberInput {
                    id: start
                    from: 0
                    to: 999999999
                    value: 1
                    editable: true
                    Layout.preferredWidth: 120
                    onValueChanged: window.failure = ""
                }
            }
            Label { visible: window.many && !window.properties; text: KI18n.i18n("Preview"); font.bold: true }
            ListView {
                id: files
                visible: window.many
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                model: window.info.files
                boundsBehavior: Flickable.StopAtBounds
                ScrollBar.vertical: ScrollBar { width: 10 }
                delegate: RowLayout {
                    required property var modelData
                    required property int index
                    width: files.width - 14
                    height: Math.max(30, implicitHeight)
                    Label {
                        text: window.properties ? parent.modelData.url : parent.modelData.name
                        Layout.fillWidth: true
                        Layout.preferredWidth: 1
                        elide: Text.ElideMiddle
                        textFormat: Text.PlainText
                        opacity: window.properties ? 1 : 0.72
                    }
                    Label {
                        visible: !window.properties
                        text: window.preview?.names?.[parent.index] ?? ""
                        Layout.fillWidth: true
                        Layout.preferredWidth: 1
                        elide: Text.ElideMiddle
                        textFormat: Text.PlainText
                    }
                }
            }
            RowLayout {
                visible: window.properties && window.info.apps.length > 0
                Label { text: KI18n.i18n("Open with"); Layout.preferredWidth: 110 }
                EditorComboBox { id: apps; Layout.fillWidth: true; model: window.info.apps }
            }
            ScrollView {
                id: details
                visible: window.properties
                clip: true
                Layout.fillWidth: true
                Layout.fillHeight: true
                contentWidth: availableWidth
                ColumnLayout {
                    width: details.availableWidth - 14
                    spacing: 10
                    Repeater {
                        model: window.info.details
                        delegate: RowLayout {
                            required property var modelData
                            Layout.fillWidth: true
                            Label { text: parent.modelData.label; Layout.preferredWidth: 110; wrapMode: Text.Wrap; opacity: 0.75 }
                            Label {
                                text: parent.modelData.value
                                Layout.fillWidth: true
                                textFormat: Text.PlainText
                                elide: Text.ElideMiddle
                                ToolTip.visible: detailsHover.hovered && truncated
                                ToolTip.text: text
                                HoverHandler { id: detailsHover }
                            }
                        }
                    }
                }
            }
        }
        ScrollView {
            id: permissions
            visible: tabs.currentIndex === 1
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            contentWidth: availableWidth
            ColumnLayout {
                width: permissions.availableWidth - 14
                spacing: 8
                Label {
                    visible: !window.info.permissions
                    text: KI18n.i18n("Permissions cannot be changed for this selection.")
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                }
                GridLayout {
                    columns: 2
                    Layout.fillWidth: true
                    enabled: window.info.permissions
                    Label { text: KI18n.i18n("Owner") }
                    SettingsField { id: owner; text: window.info.owner }
                    Label { text: KI18n.i18n("Group") }
                    SettingsField { id: group; text: window.info.group }
                }
                GridLayout {
                    columns: 4
                    Layout.fillWidth: true
                    enabled: window.info.permissions
                    Repeater {
                        model: ["", KI18n.i18n("Read"), KI18n.i18n("Write"), KI18n.i18n("Execute")]
                        delegate: Label { required property string modelData; text: modelData; Layout.alignment: Qt.AlignHCenter }
                    }
                    Repeater {
                        model: 12
                        delegate: Item {
                            id: cell
                            required property int index
                            readonly property int row: Math.floor(index / 4)
                            readonly property int flag: 1 << (9 - row * 3 - index % 4)
                            Layout.fillWidth: true
                            implicitHeight: 32
                            Label {
                                visible: !(cell.index % 4)
                                anchors.verticalCenter: parent.verticalCenter
                                text: [KI18n.i18n("Owner"), KI18n.i18n("Group"), KI18n.i18n("Others")][cell.row]
                            }
                            CheckBox {
                                visible: !!(cell.index % 4)
                                anchors.centerIn: parent
                                checkState: window.info.mixed & cell.flag && !(window.mask & cell.flag) ? Qt.PartiallyChecked
                                    : window.mode & cell.flag ? Qt.Checked : Qt.Unchecked
                                onToggled: {
                                    window.mask |= cell.flag
                                    if (checked) window.mode |= cell.flag
                                    else window.mode &= ~cell.flag
                                }
                            }
                        }
                    }
                }
                RowLayout {
                    visible: window.info.permissions
                    Repeater {
                        model: ["Set UID", "Set GID", KI18n.i18n("Sticky bit")]
                        delegate: CheckBox {
                            required property int index
                            required property string modelData
                            readonly property int flag: 1 << (11 - index)
                            text: modelData
                            checkState: window.info.mixed & flag && !(window.mask & flag) ? Qt.PartiallyChecked
                                : window.mode & flag ? Qt.Checked : Qt.Unchecked
                            onToggled: {
                                window.mask |= flag
                                if (checked) window.mode |= flag
                                else window.mode &= ~flag
                            }
                        }
                    }
                }
                CheckBox {
                    id: recursive
                    visible: window.info.folders && window.info.permissions
                    text: KI18n.i18n("Apply changes to subfolders and files")
                }
            }
        }
        ColumnLayout {
            visible: tabs.currentIndex === 2
            Layout.fillWidth: true
            RowLayout {
                EditorComboBox {
                    id: algorithm
                    Layout.fillWidth: true
                    model: ["SHA-256", "SHA-512", "SHA-1", "MD5"]
                    enabled: !calculate.busy
                    onActivated: result.text = ""
                }
                SettingsActionButton {
                    id: calculate
                    objectName: "calculateChecksum"
                    property bool busy: false
                    enabled: !busy
                    text: busy ? KI18n.i18n("Calculating…") : KI18n.i18n("Calculate")
                    onClicked: { busy = true; window.backend.calculate(algorithm.currentIndex) }
                }
            }
            SettingsField { id: result; objectName: "checksumValue"; readOnly: true }
            RowLayout {
                SettingsField { id: expected; placeholderText: KI18n.i18n("Paste a checksum to compare") }
                SettingsActionButton { text: KI18n.i18n("Paste"); onClicked: { expected.selectAll(); expected.paste() } }
            }
            Label {
                visible: !!result.text && !!expected.text
                text: result.text === expected.text.trim().toLowerCase() ? KI18n.i18n("Checksums match") : KI18n.i18n("Checksums differ")
            }
            Connections {
                target: window.backend
                function onChecksumReady(value) {
                    result.text = value
                    calculate.busy = false
                    window.failure = value ? "" : KI18n.i18n("Could not read the file.")
                }
            }
        }
        Item { Layout.fillHeight: true; visible: tabs.currentIndex === 2 }
        Label {
            visible: !!text
            Layout.fillWidth: true
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
            text: window.failure || window.preview?.error || ""
        }
        RowLayout {
            Item { Layout.fillWidth: true }
            SettingsActionButton {
                id: accept
                objectName: "acceptFile"
                enabled: !window.preview?.error && (window.properties || (!!window.preview?.changed && (!window.replacing || !!find.text)))
                text: window.properties ? KI18n.i18n("OK") : KI18n.i18n("Rename")
                onClicked: window.save()
            }
            SettingsActionButton { objectName: "cancelFile"; text: KI18n.i18n("Cancel"); onClicked: window.close() }
        }
    }
}
