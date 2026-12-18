// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: bar
    required property var shell
    required property var menus
    required property var layouts
    property bool menusVisible: true
    function findAction() { search.open() }
    CommandSearch {
        id: search
        shell: bar.shell
        x: Math.round((bar.width - width) / 2)
        y: bar.height + 8
    }
    implicitWidth: content.implicitWidth
    implicitHeight: Math.max(32, switcher.implicitHeight)
    RowLayout {
        id: content
        anchors.fill: parent
        spacing: 8
        Flickable {
            id: strip
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumWidth: 0
            visible: bar.menusVisible
            clip: true
            contentWidth: row.width
            boundsBehavior: Flickable.StopAtBounds
            Row {
                id: row
                anchors.verticalCenter: parent.verticalCenter
                Repeater {
                    model: bar.menus
                    delegate: ToolButton {
                        id: entry
                        required property var modelData
                        visible: !!modelData?.visible && !modelData.separator && text.length > 0
                        enabled: !!modelData?.enabled
                        text: modelData?.text || ""
                        horizontalPadding: 9
                        implicitWidth: implicitContentWidth + leftPadding + rightPadding
                        implicitHeight: bar.height
                        background: Rectangle {
                            radius: 4
                            color: entry.down ? entry.palette.highlight : entry.hovered ? Qt.alpha(entry.palette.highlight, 0.18) : "transparent"
                        }
                        focusPolicy: Qt.NoFocus
                        function openMenu() {
                            if (x < strip.contentX || x + width > strip.contentX + strip.width)
                                strip.contentX = Math.max(0, Math.min(x, row.width - strip.width))
                            bar.shell.menu(modelData, mapToGlobal(0, height))
                        }
                        onClicked: openMenu()
                        contentItem: Label {
                            text: entry.text.replace(/&&|&/g, match => match === "&&" ? "&" : "")
                            textFormat: Text.PlainText
                            color: entry.down ? entry.palette.highlightedText : entry.palette.windowText
                            verticalAlignment: Text.AlignVCenter
                        }
                    }
                }
            }
        }
        Item { Layout.fillWidth: true; visible: !bar.menusVisible }
        Flickable {
            Layout.preferredWidth: Math.min(switcher.implicitWidth, bar.width * 0.44)
            Layout.fillHeight: true
            contentWidth: switcher.implicitWidth
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            LayoutBar {
                id: switcher
                anchors.verticalCenter: parent.verticalCenter
                backend: bar.layouts
            }
        }
    }
}
