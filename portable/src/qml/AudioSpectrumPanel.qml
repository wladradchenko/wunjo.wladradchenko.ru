// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Pane {
    id: root
    required property var frequencies
    property var bands: []
    property bool available: true
    property bool active: true
    signal activationRequested(bool enabled)
    implicitWidth: 340
    implicitHeight: 240
    padding: 10
    background: Rectangle { color: root.palette.window }
    contentItem: ColumnLayout {
        spacing: 6
        Item {
            id: plot
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.leftMargin: 31
            Layout.rightMargin: 9
            Layout.bottomMargin: 22
            readonly property real step: width / Math.max(1, root.frequencies.length)
            readonly property int stride: Math.max(1, Math.ceil(32 / step))
            Repeater {
                model: [-45, -30, -20, -15, -10, -5, -2, 0]
                delegate: Rectangle {
                    required property int modelData
                    width: plot.width
                    height: 1
                    y: Math.round(plot.height * (1 - Math.pow(10, modelData / 50) * 40 / 42))
                    color: Qt.alpha(root.palette.link, 0.22)
                    visible: (modelData !== -2 || plot.height > 215) && (modelData !== -15 || plot.height > 170)
                    Label {
                        anchors.right: parent.left
                        anchors.rightMargin: 7
                        anchors.verticalCenter: parent.verticalCenter
                        font.pixelSize: 11
                        opacity: 0.86
                        text: parent.modelData
                    }
                }
            }
            Repeater {
                model: root.frequencies
                delegate: Item {
                    id: bin
                    required property int index
                    required property string modelData
                    x: Math.round(index * plot.step)
                    height: plot.height
                    width: Math.max(1, Math.round((index + 1) * plot.step) - x - (plot.step < 6 ? 1 : 2))
                    Rectangle {
                        anchors.bottom: parent.bottom
                        width: parent.width
                        height: Math.round(parent.height * Math.max(0, Math.min(1, (0.5 + (root.bands[bin.index] ?? -100)) / 1.5)))
                        visible: root.available && root.active
                        color: root.palette.windowText
                        opacity: 0.73
                        radius: 1
                    }
                    Label {
                        visible: bin.index % plot.stride === 0
                        anchors.horizontalCenter: parent.horizontalCenter
                        anchors.top: parent.bottom
                        anchors.topMargin: 6
                        font.pixelSize: 11
                        text: bin.modelData
                    }
                }
            }
        }
        SettingsNotice {
            visible: !root.available || !root.active
            showIcon: false
            text: root.available ? KI18n.i18n("Audio Spectrum is disabled.") : KI18n.i18n("MLT must be compiled with libfftw3 to enable Audio Spectrum")
            actionText: root.available ? KI18n.i18n("Enable") : ""
            onActionTriggered: root.activationRequested(true)
        }
    }
    TapHandler { acceptedButtons: Qt.RightButton; onTapped: menu.popup() }
    EditorMenu {
        id: menu
        MenuItem {
            text: KI18n.i18n("Enable Audio Spectrum")
            enabled: root.available
            checkable: true
            checked: root.active
            onTriggered: root.activationRequested(checked)
        }
    }
}
