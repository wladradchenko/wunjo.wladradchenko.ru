/*
    SPDX-FileCopyrightText: 2025 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

import QtQuick
import QtQuick.Window

Item {
    id: overlayFrame

    property color color
    property int overlayType: 0
    property size dimensions: Qt.size(0, 0)
    property bool inspect: false

    // The video is a native child window. Keep the outline in the frame's
    // coordinate space so letterboxing, zoom and the ruler remain accurate.
    SystemPalette { id: colors }
    HoverHandler { id: hoverFrame }
    Rectangle {
        anchors.fill: parent
        color: "transparent"
        border.color: colors.accent
        opacity: overlayFrame.inspect && hoverFrame.hovered && overlayFrame.dimensions.width > 0
                 && overlayFrame.dimensions.height > 0 && overlayFrame.Window.visibility !== Window.FullScreen ? 1 : 0
        Behavior on opacity { NumberAnimation { duration: 100 } }
        Rectangle {
            visible: parent.width >= width + 24 && parent.height >= 80
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.bottom: parent.bottom
            anchors.bottomMargin: 7
            radius: 4
            color: "#cc141519"
            width: sizeLabel.implicitWidth + 14
            height: sizeLabel.implicitHeight + 6
            Text {
                id: sizeLabel
                anchors.centerIn: parent
                color: "white"
                font.pixelSize: 11
                font.weight: Font.Medium
                text: overlayFrame.dimensions.width + " × " + overlayFrame.dimensions.height
            }
        }
    }

    function update() {
        var source = "";
         switch (overlayFrame.overlayType) {
              case 1:
                source = "OverlayStandard.qml";
                break;
              case 2:
                source = "OverlayMinimal.qml";
                break;
              case 3:
                source = "OverlayCenter.qml";
                break;
              case 4:
                source = "OverlayCenterDiagonal.qml";
                break;
              case 5:
                source = "OverlayThirds.qml";
                break;
              case 0:
              default:
                 source = ''
        }
        loader.setSource(source, { "color": overlayFrame.color })
    }

    onOverlayTypeChanged: overlayFrame.update()
    onColorChanged: overlayFrame.update()

    Loader {
        id: loader
        anchors.fill: parent
    }
}
