// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    property int maximum: 0
    property int completed: 0
    property string message
    flags: Qt.Dialog | Qt.CustomizeWindowHint | Qt.WindowTitleHint
    modality: Qt.ApplicationModal
    color: palette.window
    width: 400
    height: content.implicitHeight + 36
    onClosing: event => event.accepted = false
    ColumnLayout {
        id: content
        anchors.centerIn: parent
        width: parent.width - 36
        spacing: 12
        Label {
            Layout.fillWidth: true
            text: root.message || root.title
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
        }
        ProgressBar {
            Layout.fillWidth: true
            indeterminate: root.maximum <= 0
            from: 0
            to: Math.max(1, root.maximum)
            value: root.completed
        }
    }
}
