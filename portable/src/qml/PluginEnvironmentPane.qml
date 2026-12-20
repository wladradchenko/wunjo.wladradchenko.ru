/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ColumnLayout {
    id: root
    required property var environment
    property string title: KI18n.i18n("Plugin environment")
    property string removeTitle: KI18n.i18n("Uninstall plugin environment")
    property string removePrompt: KI18n.i18n("This deletes the Python environment from %1. The plugin and its downloaded models stay on disk.", state.path)
    readonly property var state: environment.state
    readonly property string installTitle: state.update ? KI18n.i18n("Update Python packages")
                                         : state.installed ? KI18n.i18n("Install missing packages") : KI18n.i18n("Install plugin")
    Layout.fillWidth: true
    visible: state.required || state.installed

    SettingsNotice {
        visible: text.length > 0
        text: root.state.message || (root.state.canInstall ? KI18n.i18n("Install the Python environment to use this plugin.") : "")
        warning: root.state.warning
        positive: root.state.ready && !root.state.update
        actionText: root.state.canInstall && !root.state.busy ? root.installTitle : ""
        actionIcon: "download"
        onActionTriggered: confirmation.ask(root.installTitle,
                                            KI18n.i18n("Download and install the Python packages for this plugin?"),
                                            root.state.update ? KI18n.i18n("Update") : KI18n.i18n("Install"),
                                            () => root.environment.install())
    }

    RowLayout {
        Layout.fillWidth: true
        visible: root.state.installed
        Label { text: root.title }
        Label { text: root.state.size; visible: text.length > 0 }
        Label {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            elide: Text.ElideMiddle
            textFormat: Text.PlainText
            text: root.state.path
        }
        SettingsActionButton {
            icon.name: "edit-delete"
            text: KI18n.i18n("Uninstall plugin")
            enabled: !root.state.busy
            onClicked: confirmation.ask(root.removeTitle, root.removePrompt, KI18n.i18n("Uninstall plugin"), () => root.environment.uninstall(), true)
        }
    }

    RowLayout {
        Layout.fillWidth: true
        SettingsActionButton {
            visible: root.state.required
            icon.name: "view-refresh"
            text: KI18n.i18n("Check configuration")
            enabled: !root.state.busy
            onClicked: root.environment.check()
        }
        SettingsActionButton {
            visible: root.state.canCancel
            icon.name: "process-stop"
            text: KI18n.i18n("Cancel installation")
            onClicked: root.environment.cancel()
        }
        Item { Layout.fillWidth: true }
        SettingsActionButton {
            visible: root.environment.log.length > 0
            text: KI18n.i18n("Show log")
            onClicked: logDialog.open()
        }
    }

    SettingsConfirmation { id: confirmation }
    SettingsLogDialog { id: logDialog; logText: root.environment.log }

}
