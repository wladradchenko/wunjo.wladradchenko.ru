// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Pane {
    id: root
    Binding {
        target: root.Window.window
        property: "palette"
        value: EditorPalette {}
        when: !!root.Window.window
    }
    required property var backend
    required property bool shortcuts
    objectName: shortcuts ? "shortcutSettings" : "toolbarSettings"
    padding: 14
    focus: true
    Keys.onEscapePressed: Window.window.close()
    // Both editor components implement save(), reset() and dirty.
    readonly property var activeEditor: editor.item
    function apply() {
        notice.text = ""
        return activeEditor.save()
    }
    Connections {
        target: root.backend
        function onFailed(message) { notice.text = message }
    }
    ColumnLayout {
        anchors.fill: parent
        spacing: 10
        Loader {
            id: editor
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 150
            sourceComponent: root.shortcuts ? keyboard : toolbars
            Component { id: keyboard; ShortcutEditor { backend: root.backend } }
            Component { id: toolbars; ToolbarEditor { backend: root.backend } }
        }
        Label {
            id: notice
            Layout.fillWidth: true
            visible: text.length > 0
            wrapMode: Text.Wrap
            color: palette.windowText
            padding: 8
            background: Rectangle { color: Qt.alpha("#dc9633", 0.23); radius: 4; border.color: "#b88a44" }
        }
        RowLayout {
            spacing: 6
            SettingsActionButton {
                objectName: "resetCommands"
                text: KI18n.i18n("Defaults")
                icon.name: "edit-undo"
                onClicked: root.activeEditor.reset()
            }
            SettingsIconButton {
                visible: root.shortcuts
                symbol: "document-print"
                label: KI18n.i18n("Save a printable PDF")
                onClicked: root.backend.printKeys()
            }
            Item { Layout.fillWidth: true }
            SettingsActionButton {
                objectName: "confirmCommands"
                highlighted: true
                text: KI18n.i18n("OK")
                icon.name: "dialog-ok"
                onClicked: if (root.apply()) root.Window.window.close()
            }
            SettingsActionButton {
                objectName: "cancelCommands"
                text: KI18n.i18n("Cancel")
                onClicked: root.Window.window.close()
            }
            SettingsActionButton {
                objectName: "applyCommands"
                text: KI18n.i18n("Apply")
                enabled: root.activeEditor?.dirty ?? false
                onClicked: root.apply()
            }
        }
    }
}
