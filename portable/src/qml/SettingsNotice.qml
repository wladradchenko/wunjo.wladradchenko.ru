/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami

Frame {
    id: notice
    required property string text
    property bool showIcon: true
    property bool warning: false
    property bool positive: false
    property string actionText
    property string actionIcon
    property color accent: warning ? Kirigami.Theme.neutralTextColor
                                   : positive ? Kirigami.Theme.positiveTextColor : Kirigami.Theme.activeTextColor
    signal actionTriggered()

    SystemPalette { id: colors }

    Layout.fillWidth: true
    padding: 7
    Accessible.role: Accessible.AlertMessage
    Accessible.name: text
    background: Rectangle {
        radius: 4
        color: Qt.tint(colors.window, Qt.rgba(notice.accent.r, notice.accent.g, notice.accent.b, 0.12))
        border.color: Qt.tint(colors.window, Qt.rgba(notice.accent.r, notice.accent.g, notice.accent.b, 0.65))
    }
    contentItem: GridLayout {
        readonly property bool stackAction: notice.availableWidth < 235 + action.implicitWidth
        columns: (notice.showIcon ? 2 : 1) + (stackAction ? 0 : 1)
        columnSpacing: 8
        Kirigami.Icon {
            visible: notice.showIcon
            Layout.preferredWidth: 16
            Layout.preferredHeight: 16
            source: notice.warning ? "dialog-warning" : notice.positive ? "dialog-ok" : "dialog-information"
            color: colors.text
            isMask: true
        }
        Label {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            text: notice.text
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
        }
        SettingsActionButton {
            id: action
            Layout.columnSpan: parent.stackAction ? parent.columns : 1
            Layout.alignment: Qt.AlignRight
            Layout.minimumWidth: 0
            Layout.maximumWidth: Math.max(0, notice.availableWidth)
            visible: notice.actionText.length > 0
            text: notice.actionText
            icon.name: notice.actionIcon
            onClicked: notice.actionTriggered()
        }
    }
}
