// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import org.kde.kirigami as Kirigami
import org.kde.ki18n

Row {
    id: bar
    required property var backend
    spacing: 2
    Item {
        height: 26
        width: 28
        Kirigami.Icon {
            visible: bar.backend.saving
            anchors.centerIn: parent
            width: 16
            height: 16
            source: "document-save"
            isMask: true
            color: Kirigami.Theme.highlightColor
            Accessible.name: KI18n.i18n("Auto Save")
            HoverHandler { id: hover }
            ToolTip.visible: hover.hovered
            ToolTip.text: Accessible.name
        }
    }
    Repeater {
        model: bar.backend.shortcuts
        delegate: ToolButton {
            id: tab
            required property var modelData
            objectName: "layout-" + modelData.id
            text: modelData.name
            readonly property bool active: bar.backend.currentLayout === modelData.id
            Accessible.selected: active
            leftPadding: 12
            rightPadding: 12
            verticalPadding: 3
            focusPolicy: Qt.NoFocus
            height: Math.max(26, implicitContentHeight + 6)
            width: Math.min(142, implicitContentWidth + 24)
            ToolTip.visible: hovered && title.truncated
            ToolTip.text: text
            contentItem: Label {
                id: title
                text: tab.text
                elide: Text.ElideRight
                verticalAlignment: Text.AlignVCenter
                horizontalAlignment: Text.AlignHCenter
            }
            background: Rectangle {
                radius: 5
                color: tab.active ? Qt.alpha(tab.palette.highlight, 0.26)
                      : tab.hovered ? Qt.alpha(tab.palette.windowText, 0.08) : "transparent"
            }
            onClicked: bar.backend.slotLoadLayoutById(modelData.id)
        }
    }
}
