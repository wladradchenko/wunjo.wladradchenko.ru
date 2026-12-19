// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Effects

Item {
    id: cover
    property real radius: 8
    property url source: "qrc:/pics/welcome.webp"
    property bool shaded: true
    property real focusY: 0.78
    property real focusX: 0.5
    property real zoom: 1
    Rectangle {
        id: mask
        anchors.fill: parent
        radius: cover.radius
        layer.enabled: picture.layer.enabled
        visible: false
    }
    Item {
        id: picture
        anchors.fill: parent
        clip: true
        layer.enabled: GraphicsInfo.api !== GraphicsInfo.Software
        layer.effect: MultiEffect {
            maskEnabled: true
            maskSource: mask
        }
        Image {
            source: cover.source
            readonly property real ratio: sourceSize.width / Math.max(1, sourceSize.height)
            width: Math.max(parent.width * cover.zoom, parent.height * ratio)
            height: width / Math.max(0.01, ratio)
            x: (parent.width - width) * cover.focusX
            // Keep the subject in view across different banner sizes.
            y: Math.round((parent.height - height) * cover.focusY)
        }
        Rectangle {
            visible: cover.shaded
            anchors.fill: parent
            gradient: Gradient {
                GradientStop { position: 0; color: "#100e0817" }
                GradientStop { position: 0.35; color: "#020e0817" }
                GradientStop { position: 1; color: "#d9100b1b" }
            }
        }
    }
}
