// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ApplicationWindow {
    id: window
    palette: EditorPalette {}
    required property string message
    required property string details
    objectName: "jobLog"
    title: KI18n.i18n("Job Log")
    modality: Qt.ApplicationModal
    width: 600
    height: 360
    minimumWidth: 320
    minimumHeight: 180
    color: palette.window
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: window.close() }
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 12
        JobTextArea {
            objectName: "details"
            label: window.title
            readOnly: true
            text: window.details
            Layout.fillHeight: true
        }
        SettingsActionButton {
            Layout.alignment: Qt.AlignRight
            text: KI18n.i18n("Close")
            onClicked: window.close()
        }
    }
}
