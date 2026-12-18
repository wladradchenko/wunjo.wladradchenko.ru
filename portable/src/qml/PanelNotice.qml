// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami
import org.kde.ki18n

Frame {
    id: notice
    required property var messageData
    signal dismissed()
    visible: !!notice.messageData.text
    Layout.fillWidth: true
    Layout.minimumWidth: 0
    readonly property int margin: 5
    padding: margin + 8
    readonly property color accent: notice.messageData.error ? Kirigami.Theme.negativeTextColor
            : notice.messageData.warning ? Kirigami.Theme.neutralTextColor
            : notice.messageData.positive ? Kirigami.Theme.positiveTextColor : Kirigami.Theme.activeTextColor
    background: Rectangle {
        color: notice.palette.window
        Rectangle {
            anchors.fill: parent
            anchors.margins: notice.margin
            color: Qt.tint(notice.palette.window, Qt.alpha(notice.accent, 0.12))
            border.color: Qt.alpha(notice.accent, 0.65)
            radius: 4
        }
    }
    contentItem: ColumnLayout {
        spacing: 5
        RowLayout {
            Layout.fillWidth: true
            ScrollView {
                id: scroll
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                Layout.preferredHeight: Math.min(120, message.implicitHeight)
                contentWidth: availableWidth
                clip: true
                ScrollBar.vertical: ScrollBar { id: scrollbar }
                Label {
                    id: message
                    Accessible.role: Accessible.AlertMessage
                    width: Math.max(0, scroll.availableWidth - (scrollbar.visible ? scrollbar.width + 4 : 0))
                    text: notice.messageData.text || ""
                    wrapMode: Text.Wrap
                }
            }
            SettingsIconButton {
                visible: !!notice.messageData.closable
                symbol: "window-close"
                implicitWidth: 24
                implicitHeight: 24
                symbolSize: 13
                label: KI18n.i18n("Close")
                onClicked: notice.dismissed()
            }
        }
        Flow {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            spacing: 4
            visible: buttons.count > 0
            Repeater {
                id: buttons
                model: notice.messageData.actions || []
                delegate: SettingsActionButton {
                    required property var modelData
                    text: modelData ? modelData.text.replace(/&(?!&)/g, "") : ""
                    enabled: !!modelData && modelData.enabled
                    width: Math.min(implicitWidth, Math.max(0, notice.availableWidth))
                    ToolTip.visible: hovered
                    ToolTip.text: text
                    onClicked: Qt.callLater(modelData.trigger)
                }
            }
        }
    }
}
