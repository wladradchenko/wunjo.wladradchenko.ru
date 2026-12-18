/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
import QtQuick
import QtQuick.Controls
import org.kde.ki18n

EditorDialog {
    id: dialog
    required property string logText
    parent: Overlay.overlay
    anchors.centerIn: parent
    width: Math.min(520, parent.width - 20)
    height: Math.min(420, parent.height - 20)
    modal: true
    title: KI18n.i18n("Python environment log")
    standardButtons: Dialog.Close
    contentItem: ScrollView {
        clip: true
        rightPadding: 14
        TextArea {
            text: dialog.logText
            textFormat: TextEdit.PlainText
            readOnly: true
            selectByMouse: true
            wrapMode: TextEdit.Wrap
        }
    }
}
