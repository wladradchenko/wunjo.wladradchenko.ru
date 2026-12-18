// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami

Rectangle {
    id: root
    required property var model
    required property bool thumbnails
    readonly property alias count: list.count
    color: palette.base
    radius: 4
    border.color: palette.mid

    ListView {
        id: list
        objectName: "sequenceFiles"
        anchors.fill: parent
        anchors.margins: 6
        clip: true
        model: root.model
        activeFocusOnTab: true
        onCountChanged: if (count) currentIndex = 0
        boundsBehavior: Flickable.StopAtBounds
        ScrollBar.vertical: ScrollBar { id: bar }
        delegate: ItemDelegate {
            id: row
            required property int index
            required property string fileName
            required property url thumbnail
            width: list.width - (bar.visible ? bar.width + 5 : 0)
            height: Math.max(root.thumbnails ? 62 : 32, caption.implicitHeight + 12)
            horizontalPadding: 8
            verticalPadding: 6
            highlighted: ListView.isCurrentItem
            Accessible.name: fileName
            onClicked: {
                list.currentIndex = index
                list.forceActiveFocus()
            }
            background: Rectangle {
                color: row.highlighted ? palette.highlight : row.hovered ? palette.alternateBase : "transparent"
                radius: 3
            }
            contentItem: RowLayout {
                spacing: 10
                Item {
                    visible: root.thumbnails
                    Layout.preferredWidth: 80
                    Layout.preferredHeight: 50
                    Image {
                        id: preview
                        anchors.fill: parent
                        source: row.thumbnail
                        asynchronous: true
                        sourceSize: Qt.size(160, 100)
                        fillMode: Image.PreserveAspectFit
                    }
                    Kirigami.Icon {
                        anchors.centerIn: parent
                        width: 18
                        height: 18
                        visible: preview.status !== Image.Ready
                        source: "image-x-generic"
                        color: caption.color
                        isMask: true
                    }
                }
                Label {
                    id: caption
                    Layout.fillWidth: true
                    text: row.fileName
                    textFormat: Text.PlainText
                    color: row.highlighted ? palette.highlightedText : palette.text
                    elide: Text.ElideMiddle
                }
            }
        }
    }
}
