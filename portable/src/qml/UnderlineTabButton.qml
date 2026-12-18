/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Templates as T
import org.kde.kirigami as Kirigami

T.TabButton {
    id: tab
    implicitWidth: Math.max(74, implicitContentWidth + leftPadding + rightPadding)
    implicitHeight: 34
    width: implicitWidth
    height: implicitHeight
    leftPadding: 14
    rightPadding: 14
    bottomPadding: 4
    hoverEnabled: true
    focusPolicy: Qt.StrongFocus
    ToolTip.text: text
    ToolTip.visible: hovered && (display === AbstractButton.IconOnly || width < implicitWidth)

    Keys.onShortcutOverride: event => {
        if (event.modifiers === Qt.NoModifier && (event.key === Qt.Key_Left || event.key === Qt.Key_Right))
            event.accepted = true
    }

    contentItem: Item {
        implicitWidth: caption.implicitWidth
        implicitHeight: caption.implicitHeight

        RowLayout {
            id: caption
            anchors.centerIn: parent
            width: Math.min(implicitWidth, parent.width)
            spacing: 6

            Kirigami.Icon {
                visible: tab.icon.name.length > 0
                Layout.preferredWidth: 16
                Layout.preferredHeight: 16
                source: tab.icon.name
                color: !tab.enabled ? tab.palette.placeholderText : tab.checked ? tab.palette.link : tab.palette.windowText
                isMask: true
            }

            Label {
                visible: tab.text.length > 0 && tab.display !== AbstractButton.IconOnly
                Layout.fillWidth: true
                text: tab.text
                font: tab.font
                color: !tab.enabled ? tab.palette.placeholderText : tab.checked ? tab.palette.link : tab.palette.windowText
                elide: Text.ElideRight
                Accessible.ignored: true
            }
        }
    }

    background: Item {
        Rectangle {
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.bottom: parent.bottom
            width: Math.max(0, parent.width - 16)
            height: tab.visualFocus ? 3 : 2
            radius: 1
            visible: tab.checked || tab.visualFocus
            color: tab.checked ? tab.palette.link : tab.palette.mid
        }
    }
}
