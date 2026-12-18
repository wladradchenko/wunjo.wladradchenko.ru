// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

ColumnLayout {
    id: root
    required property var host
    required property Item ruler
    required property var controller
    required property var types
    required property bool linearOnly
    required property bool allowImport
    required property int defaultType
    required property bool seekOnSelect
    required property bool limitAutomatic
    property var channels: []
    property var parameters: []
    property int frame
    property int lastFrame
    property int interpolation
    property bool atKey: true
    property bool canEdit: true
    property bool canToggle
    property bool graphMode
    property int channel
    readonly property bool narrow: width < 298
    readonly property bool compact: width < 340
    readonly property var currentType: types.find(t => t.value === interpolation)
    spacing: 2

    function selectChannel(index) {
        channel = index
        controller.select(graphMode ? channel : -1)
    }

    Flow {
        visible: root.graphMode && root.channels.length > 1
        Layout.fillWidth: true
        Layout.preferredHeight: childrenRect.height
        Repeater {
            model: root.channels
            Wunjo.UnderlineTabButton {
                required property int index
                required property string modelData
                text: modelData
                checked: root.channel === index
                leftPadding: 8
                rightPadding: 8
                height: 26
                width: Math.min(root.width, implicitContentWidth + 16)
                onClicked: root.selectChannel(index)
            }
        }
    }
    Wunjo.GraphViewport {
        visible: !root.graphMode
        Layout.fillWidth: true
        Layout.preferredHeight: root.ruler?.implicitHeight ?? 39
        graph: root.ruler
    }
    Wunjo.KeyframeGraph {
        Layout.fillWidth: true
        Layout.preferredHeight: 148
        visible: root.graphMode
        controller: root.controller
        frame: root.frame
        lastFrame: root.lastFrame
        onSeek: pos => root.host.command("seek", pos)
    }
    component ActionButton: Wunjo.SettingsIconButton {
        implicitWidth: root.compact ? 21 : 24
        implicitHeight: 27
        padding: 3
    }
    GridLayout {
        Layout.fillWidth: true
        columns: root.narrow ? 3 : 4
        rowSpacing: 2
        columnSpacing: 2
        Row {
            Layout.columnSpan: root.narrow ? 3 : 1
            ActionButton {
                symbol: "keyframe-previous"
                label: KI18n.i18n("Go to previous keyframe")
                onClicked: root.host.command("previous", true)
            }
            ActionButton {
                enabled: root.canToggle
                symbol: root.atKey ? "keyframe-remove" : "keyframe-add"
                label: root.atKey ? KI18n.i18n("Delete keyframe") : KI18n.i18n("Add keyframe")
                onClicked: root.host.command("toggle", true)
            }
            ActionButton {
                symbol: "keyframe-next"
                label: KI18n.i18n("Go to next keyframe")
                onClicked: root.host.command("next", true)
            }
            ActionButton {
                symbol: "align-horizontal-center"
                label: KI18n.i18n("Move selected keyframe to cursor")
                enabled: !root.atKey && !root.graphMode
                onClicked: root.host.command("center", true)
            }
            ActionButton {
                symbol: "edit-copy"
                label: KI18n.i18n("Copy keyframes")
                onClicked: root.host.command("copy", true)
            }
            ActionButton {
                symbol: "edit-paste"
                label: KI18n.i18n("Paste keyframes")
                onClicked: root.host.command("paste", true)
            }
            ActionButton {
                visible: !root.linearOnly
                enabled: root.canEdit
                symbol: root.currentType?.symbol ?? "linear"
                label: KI18n.i18n("Keyframe interpolation") + "\n" + (root.currentType?.label ?? "")
                onClicked: interpolationMenu.popup(this, 0, height)
                EditorMenu {
                    id: interpolationMenu
                    popupType: Popup.Window
                    Instantiator {
                        model: root.types
                        delegate: MenuItem {
                            required property var modelData
                            text: modelData.label
                            checkable: true
                            checked: root.interpolation === modelData.value
                            onTriggered: root.host.command("type", modelData.value)
                        }
                        onObjectAdded: (index, object) => interpolationMenu.insertItem(index, object)
                        onObjectRemoved: (index, object) => interpolationMenu.removeItem(object)
                    }
                }
            }
            ActionButton {
                symbol: "application-menu"
                label: KI18n.i18n("Options")
                onClicked: options.popup(this, 0, height)
                EditorMenu {
                    id: options
                    popupType: Popup.Window
                    MenuItem {
                        text: KI18n.i18n("Seek to Keyframe on Select")
                        checkable: true
                        checked: root.seekOnSelect
                        onTriggered: root.host.command("seekOnSelect", checked)
                    }
                    MenuItem {
                        text: KI18n.i18n("Copy All Keyframes to Clipboard")
                        visible: root.allowImport
                        height: visible ? implicitHeight : 0
                        onTriggered: root.host.command("copyAll", true)
                    }
                    MenuItem {
                        text: KI18n.i18n("Import Keyframes from Clipboard…")
                        visible: root.allowImport
                        height: visible ? implicitHeight : 0
                        onTriggered: root.host.command("import", true)
                    }
                    MenuItem {
                        text: KI18n.i18n("Apply current position value to selected keyframes")
                        onTriggered: {
                            if (root.parameters.length === 1)
                                root.host.command("apply", [0])
                            else
                                choose.open()
                        }
                    }
                    MenuSeparator {}
                    EditorMenu {
                        id: defaults
                        title: KI18n.i18n("Default Keyframe Type")
                        enabled: !root.linearOnly
                        popupType: Popup.Window
                        Instantiator {
                            model: root.types.filter(t => t.standard)
                            delegate: MenuItem {
                                required property var modelData
                                text: modelData.label
                                checkable: true
                                checked: root.defaultType === modelData.value
                                onTriggered: {
                                    root.defaultType = modelData.value
                                    root.host.command("default", modelData.value)
                                }
                            }
                            onObjectAdded: (index, object) => defaults.insertItem(index, object)
                            onObjectRemoved: (index, object) => defaults.removeItem(object)
                        }
                    }
                    MenuItem {
                        text: KI18n.i18n("Remove all Keyframes After Cursor")
                        onTriggered: root.host.command("removeNext", true)
                    }
                    MenuItem {
                        text: KI18n.i18n("Limit automatic keyframes")
                        checkable: true
                        checked: root.limitAutomatic
                        onTriggered: root.host.command("limit", checked)
                    }
                }
            }
        }
        Wunjo.MarkerTimecodeField {
            id: time
            Layout.preferredWidth: root.compact ? 102 : 118
            Layout.minimumWidth: 0
            leftPadding: 3
            rightPadding: 24
            background: Rectangle {
                radius: 5
                color: time.palette.base
                border.color: time.activeFocus ? time.palette.highlight : Qt.alpha(time.palette.text, 0.18)
            }
            Layout.preferredHeight: 27
            font.pixelSize: root.compact ? 12 : 13
            backend: root.host
            frame: root.frame
            maximumFrame: root.lastFrame
            onFrameEdited: value => root.host.command("seek", value)
        }
        Item { Layout.fillWidth: true }
        ActionButton {
            enabled: root.channels.length > 0
            symbol: root.graphMode ? "measure" : "tool_curve"
            label: root.graphMode ? KI18n.i18n("Switch to timeline view") : KI18n.i18n("Switch to curve editor view")
            onClicked: {
                root.graphMode = !root.graphMode
                root.selectChannel(root.channel)
            }
        }
    }
    EditorDialog {
        id: choose
        title: KI18n.i18n("Select parameters to copy")
        popupType: Popup.Window
        modal: true
        standardButtons: Dialog.Ok | Dialog.Cancel
        implicitWidth: 300
        contentItem: Column {
            Repeater {
                id: choices
                model: root.parameters
                CheckBox {
                    required property string modelData
                    text: modelData
                    width: parent.width
                }
            }
        }
        onAboutToShow: {
            for (let i = 0; i < choices.count; ++i)
                (choices.itemAt(i) as CheckBox).checked = false
        }
        onAccepted: {
            const selected = []
            for (let i = 0; i < choices.count; ++i)
                if ((choices.itemAt(i) as CheckBox).checked)
                    selected.push(i)
            root.host.command("apply", selected)
        }
    }
}
