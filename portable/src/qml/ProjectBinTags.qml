/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Templates as T
import org.kde.ki18n
import online.wunjo.make as Wunjo

Control {
    id: root
    required property Wunjo.TagWidget tagPanel
    padding: 4
    implicitHeight: tags.implicitHeight + topPadding + bottomPadding

    background: Rectangle {
        color: root.palette.window
    }

    contentItem: Flow {
        id: tags
        spacing: 2

        Repeater {
            model: root.tagPanel.tagButtons
            T.ToolButton {
                id: tag
                required property int index
                required property var modelData
                text: modelData.title
                checked: modelData.checked
                checkable: true
                padding: 4
                hoverEnabled: true
                implicitWidth: Math.max(42, contentItem.implicitWidth + leftPadding + rightPadding)
                implicitHeight: contentItem.implicitHeight + topPadding + bottomPadding
                onClicked: root.tagPanel.toggleTag(index)

                background: Rectangle {
                    color: tag.checked || tag.down ? tag.palette.mid : tag.hovered ? tag.palette.alternateBase : "transparent"
                    border.width: tag.visualFocus ? 1 : 0
                    border.color: tag.palette.highlight
                    radius: 4
                }

                contentItem: Column {
                    spacing: 4
                    Rectangle {
                        anchors.horizontalCenter: parent.horizontalCenter
                        width: 12
                        height: width
                        radius: width / 2
                        color: tag.modelData.tint
                    }
                    Label {
                        anchors.horizontalCenter: parent.horizontalCenter
                        text: tag.text
                        color: tag.palette.buttonText
                    }
                }

                DragHandler {
                    target: null
                    onActiveChanged: {
                        if (active)
                            root.tagPanel.dragTag(tag.index)
                    }
                }
            }
        }

        ToolButton {
            text: KI18n.i18n("Configure")
            display: AbstractButton.IconOnly
            icon.name: "configure"
            ToolTip.visible: hovered
            ToolTip.text: text
            onClicked: root.tagPanel.showTagsConfig()
        }
    }
}
