// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ApplicationWindow {
    id: root
    required property string provider
    required property string code
    required property url page
    required property int seconds
    property bool manual: false
    readonly property double deadline: Date.now() + seconds * 1000
    property int remaining: seconds
    title: KI18n.i18n("Connect to %1", provider)
    flags: Qt.Dialog
    modality: Qt.ApplicationModal
    palette: EditorPalette {}
    color: palette.window
    width: 390
    minimumWidth: 300
    height: content.implicitHeight + 40
    minimumHeight: content.implicitHeight + 40
    Timer {
        interval: 1000
        running: root.visible
        repeat: true
        onTriggered: {
            root.remaining = Math.max(0, Math.ceil((root.deadline - Date.now()) / 1000))
            if (!root.remaining) root.close()
        }
    }
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: root.close() }
    ColumnLayout {
        id: content
        anchors.centerIn: parent
        width: parent.width - 40
        spacing: 12
        Label {
            Layout.fillWidth: true
            text: root.title
            textFormat: Text.PlainText
            font.pixelSize: 19
            font.bold: true
            wrapMode: Text.Wrap
        }
        Label {
            Layout.fillWidth: true
            text: KI18n.i18n("Confirm in your browser only if the codes match.")
            wrapMode: Text.Wrap
        }
        Label {
            Layout.fillWidth: true
            horizontalAlignment: Text.AlignHCenter
            padding: 14
            text: root.code.slice(0, 3) + " " + root.code.slice(3)
            font.pixelSize: 30
            font.bold: true
            font.letterSpacing: 3
            background: Rectangle { radius: 10; color: Qt.alpha(root.palette.link, 0.1) }
        }
        Label {
            Layout.fillWidth: true
            horizontalAlignment: Text.AlignHCenter
            text: KI18n.i18n("Waiting for confirmation, %1 remaining",
                             Math.floor(root.remaining / 60) + ":" + String(root.remaining % 60).padStart(2, "0"))
            wrapMode: Text.Wrap
        }
        SettingsActionButton {
            Layout.fillWidth: true
            text: KI18n.i18n("Reopen browser")
            onClicked: Qt.openUrlExternally(root.page)
        }
        SettingsActionButton {
            Layout.fillWidth: true
            text: KI18n.i18n("Enter API key manually")
            onClicked: {
                root.manual = true
                root.close()
            }
        }
        SettingsActionButton {
            Layout.fillWidth: true
            text: KI18n.i18n("Cancel")
            onClicked: root.close()
        }
    }
}
