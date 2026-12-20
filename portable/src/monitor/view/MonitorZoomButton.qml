/*
    SPDX-FileCopyrightText: 2022 Julius Künzel <julius.kuenzel@kde.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

import QtQuick 2.15
import QtQuick.Layouts

import org.kde.ki18n

import online.wunjo.make as K

K.MonitorToolButton {
    id: zoomButton
    iconName: "zoom"
    toolTipText: menuVisible ? "" : KI18n.i18n("Zoom")
    required property K.MonitorProxy monitorController
    required property bool isClipMonitor
    property int popupEdge: Qt.LeftEdge
    property bool menuVisible: zoomContextMenu.visible
    onClicked: {
        if (zoomContextMenu.visible) {
            zoomContextMenu.close()
        } else {
            zoomContextMenu.open()
        }
    }
    K.EditorPopup {
        id: zoomContextMenu
        x: zoomButton.popupEdge === Qt.LeftEdge ? -width : (zoomButton.width - width) / 2
        y: zoomButton.popupEdge === Qt.TopEdge ? -height - 10
            : zoomButton.popupEdge === Qt.BottomEdge ? zoomButton.height + 10 : 0
        padding: 0
        margins: 0
        ColumnLayout {
            spacing: 0
            anchors.fill: parent
            K.MonitorToolButton {
                iconName: "zoom-in"
                toolTipText: KI18n.i18n("Zoom In")
                onClicked: {
                    zoomButton.monitorController.activateClipMonitor(zoomButton.isClipMonitor)
                    K.Core.triggerAction('monitor_zoomin')
                }
            }
            K.MonitorToolButton {
                iconName: "zoom-out"
                toolTipText: KI18n.i18n("Zoom Out")
                onClicked: {
                    zoomButton.monitorController.activateClipMonitor(zoomButton.isClipMonitor)
                    K.Core.triggerAction('monitor_zoomout')
                }
            }
            K.MonitorToolButton {
                iconName: "zoom-original"
                toolTipText: KI18n.i18n("Reset Zoom")
                onClicked: {
                    zoomButton.monitorController.activateClipMonitor(zoomButton.isClipMonitor)
                    K.Core.triggerAction('monitor_zoomreset')
                }
            }
        }
    }
}
