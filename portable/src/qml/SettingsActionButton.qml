/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami

Button {
    id: button
    property bool alignToStart: false
    property bool accentIcon: false
    implicitHeight: Math.max(34, Math.max(Math.ceil(metrics.height), implicitContentHeight) + 10)
    icon.width: 16
    icon.height: 16
    FontMetrics { id: metrics; font: button.font }

    spacing: 5
    horizontalPadding: 9
    implicitWidth: display === AbstractButton.IconOnly ? implicitHeight : Math.max(82, implicitContentWidth + leftPadding + rightPadding)

    // Keep the icon and caption on the same palette when switching themes.
    background: Rectangle {
        anchors.fill: parent
        anchors.margins: 1
        radius: 6
        visible: !button.flat || button.hovered || button.down || button.visualFocus || button.checked
        color: button.highlighted ? button.palette.highlight : button.down || button.checked ? Qt.tint(button.palette.button, Qt.alpha(button.palette.link, 0.17)) : button.palette.button
        border.color: button.visualFocus || button.hovered || button.checked ? button.palette.link : Qt.alpha(button.palette.text, 0.1)
        opacity: button.enabled ? 1 : 0.5
    }

    contentItem: Item {
        implicitWidth: contents.implicitWidth
        implicitHeight: contents.implicitHeight
        RowLayout {
            id: contents
            anchors.centerIn: parent
            width: button.alignToStart ? parent.width : Math.min(implicitWidth, parent.width)
            spacing: button.spacing
            Kirigami.Icon {
                visible: button.icon.name.length > 0 && button.display !== AbstractButton.TextOnly
                Layout.preferredWidth: button.icon.width
                Layout.preferredHeight: button.icon.height
                source: button.icon.name
                isMask: true
                color: button.accentIcon ? button.palette.link : caption.color
            }
            Label {
                id: caption
                visible: button.display !== AbstractButton.IconOnly && button.text.length > 0
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                font: button.font
                // Some themes supply black disabled text even on dark buttons.
                color: button.highlighted ? button.palette.highlightedText : button.enabled ? button.palette.buttonText : button.palette.active.buttonText
                opacity: button.enabled ? 1 : 0.62
                text: button.text
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
                horizontalAlignment: button.alignToStart ? Text.AlignLeft : Text.AlignHCenter
            }
        }
    }
}
