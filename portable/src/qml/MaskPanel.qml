// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo
import QtQuick.Dialogs as Dialogs
import org.kde.kirigami as Kirigami

ColumnLayout {
    id: root
    required property var host
    required property color fillColor
    required property color strokeColor
    required property int strokeWidth
    property var masks: []
    property int selected: -1
    property bool configured
    property bool creating
    property bool busy
    property bool preview
    property int progress: 100
    property string message
    property string action
    property bool warning
    readonly property bool compact: width < 405
    readonly property bool valid: !!masks[selected]?.valid
    spacing: compact ? 4 : 6

    function choose(index) {
        selected = index
        host.command("select", index)
    }

    Wunjo.SettingsNotice {
        objectName: "maskNotice"
        visible: text.length > 0
        showIcon: false
        text: root.message
        warning: root.warning
        actionText: root.action === "log" ? KI18n.i18n("Show log") : root.action === "configure" ? KI18n.i18n("Configure") : ""
        onActionTriggered: root.host.command(root.action, true)
    }
    Wunjo.SettingsActionButton {
        objectName: "createFirstMask"
        visible: !root.creating && root.configured && root.masks.length === 0
        enabled: !root.busy
        Layout.fillWidth: true
        icon.name: "list-add"
        text: KI18n.i18n("Create New Mask")
        onClicked: root.host.command("add", true)
    }
    RowLayout {
        visible: !root.creating && root.masks.length > 0
        Layout.fillWidth: true
        Layout.leftMargin: 6
        spacing: 2
        Label { text: KI18n.i18n("Mask"); Layout.fillWidth: true }
        Label { visible: !root.compact; text: KI18n.i18n("Zone"); Layout.preferredWidth: 90 }
        Wunjo.SettingsIconButton {
            symbol: "list-add"
            label: KI18n.i18n("Create New Mask")
            enabled: root.configured && !root.busy
            onClicked: root.host.command("add", true)
        }
        Wunjo.SettingsIconButton {
            symbol: "edit-delete"
            label: KI18n.i18n("Delete Mask")
            enabled: root.selected >= 0
            onClicked: root.host.command("delete", true)
        }
        Wunjo.SettingsIconButton {
            symbol: "document-import"
            label: KI18n.i18n("Import Mask in Project")
            enabled: root.valid
            onClicked: root.host.command("import", true)
        }
    }
    ListView {
        id: list
        Layout.fillHeight: true
        Layout.fillWidth: true
        visible: !root.creating
        clip: true
        model: root.masks
        currentIndex: root.selected
        boundsBehavior: Flickable.StopAtBounds
        ScrollBar.vertical: ScrollBar { width: 9 }
        delegate: ItemDelegate {
            id: entry
            required property var modelData
            required property int index
            highlighted: root.selected === index
            width: list.width - 10
            height: Math.max(48, details.implicitHeight + 2)
            verticalPadding: 1
            contentItem: RowLayout {
                Item {
                    Layout.preferredWidth: 68
                    Layout.fillHeight: true
                    Image {
                        id: thumbnail
                        anchors.fill: parent
                        source: entry.modelData.image
                        fillMode: Image.PreserveAspectFit
                        cache: false
                    }
                    Kirigami.Icon {
                        anchors.centerIn: parent
                        width: 18
                        height: 18
                        visible: !entry.modelData.valid || thumbnail.status !== Image.Ready
                        source: "image-missing"
                        isMask: true
                        color: entry.palette.text
                    }
                }
                GridLayout {
                    id: details
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    columns: root.compact ? 1 : 2
                    rowSpacing: 0
                    Label {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        text: entry.modelData.name
                        textFormat: Text.PlainText
                        elide: Text.ElideMiddle
                        ToolTip.visible: truncated && entry.hovered
                        ToolTip.text: text
                    }
                    Label {
                        Layout.preferredWidth: root.compact ? -1 : 174
                        text: root.compact ? KI18n.i18n("Zone") + " " + entry.modelData.zone : entry.modelData.zone
                        opacity: root.compact ? 0.75 : 1
                    }
                }
            }
            onClicked: root.choose(index)
            onDoubleClicked: {
                root.choose(index)
                if (root.valid)
                    root.host.command("preview", true)
            }
            TapHandler {
                acceptedButtons: Qt.RightButton
                onTapped: {
                    root.choose(entry.index)
                    folderMenu.popup()
                }
            }
        }
        EditorMenu {
            id: folderMenu
            popupType: Popup.Window
            MenuItem {
                text: KI18n.i18n("Open Containing Folder")
                onTriggered: root.host.command("folder", true)
            }
        }
    }
    Flow {
        Layout.fillWidth: true
        Layout.preferredHeight: childrenRect.height
        spacing: 4
        visible: !root.creating && root.masks.length > 0
        Button {
            text: KI18n.i18n("Apply Mask")
            enabled: root.valid
            onClicked: root.host.command("apply", true)
        }
        Button {
            text: KI18n.i18n("Edit Mask")
            enabled: root.selected >= 0 && root.configured && !root.busy
            onClicked: root.host.command("edit", true)
        }
        Button {
            text: KI18n.i18n("Preview Mask")
            enabled: root.valid
            checked: root.preview
            onClicked: root.host.command("preview", !root.preview)
        }
    }

    component Swatch: Button {
        id: swatch
        required property bool fill
        implicitWidth: 64
        implicitHeight: 28
        contentItem: Rectangle { color: swatch.fill ? root.fillColor : root.strokeColor; radius: 3 }
        onClicked: {
            picker.fill = fill
            picker.selectedColor = fill ? root.fillColor : root.strokeColor
            picker.open()
        }
    }
    Dialogs.ColorDialog {
        id: picker
        property bool fill
        options: Dialogs.ColorDialog.ShowAlphaChannel
        onAccepted: {
            if (fill)
                root.fillColor = selectedColor
            else
                root.strokeColor = selectedColor
            root.host.command("style", true)
        }
    }

    GridLayout {
        visible: root.creating
        Layout.fillWidth: true
        columns: 4
        Label { text: KI18n.i18n("Creating Mask"); Layout.columnSpan: 4 }
        Label { text: KI18n.i18n("Mask") }
        Swatch { fill: true; Layout.columnSpan: 3 }
        Label { text: KI18n.i18n("Border") }
        Swatch { fill: false }
        NumberInput {
            from: 0
            to: 99
            value: root.strokeWidth
            onValueModified: {
                root.strokeWidth = value
                root.host.command("style", true)
            }
        }
        Wunjo.SettingsIconButton {
            symbol: "edit-reset"
            label: KI18n.i18n("Reset")
            onClicked: {
                root.fillColor = "#b4ff6464"
                root.strokeColor = "#64ff6464"
                root.strokeWidth = 0
                root.host.command("style", true)
            }
        }
        Button {
            Layout.columnSpan: 4
            text: KI18n.i18n("Abort Mask")
            onClicked: root.host.command("abort", true)
        }
    }
    Item { visible: root.creating; Layout.fillHeight: true }
    RowLayout {
        visible: root.progress < 100
        ProgressBar { Layout.fillWidth: true; to: 100; value: root.progress }
        Wunjo.SettingsIconButton {
            symbol: "dialog-close"
            label: KI18n.i18n("Abort Mask")
            onClicked: root.host.command("abort", true)
        }
    }
}
