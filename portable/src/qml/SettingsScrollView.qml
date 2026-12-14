/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Control {
    id: root
    default property alias items: body.data
    padding: 10
    contentItem: Item {
        id: viewport
        Flickable {
            anchors.fill: parent
            anchors.rightMargin: 14
            contentWidth: width
            contentHeight: body.implicitHeight
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            flickableDirection: Flickable.VerticalFlick

            ColumnLayout {
                id: body
                width: parent.width
                spacing: 10
            }

            ScrollBar.vertical: ScrollBar {
                parent: viewport
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                anchors.right: parent.right
                width: 10
                policy: ScrollBar.AsNeeded
            }
        }
    }
}
