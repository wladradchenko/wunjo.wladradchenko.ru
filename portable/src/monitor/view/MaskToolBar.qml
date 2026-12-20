/*
    SPDX-FileCopyrightText: 2024 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

pragma ComponentBehavior: Bound

import QtQuick

import org.kde.ki18n
import org.kde.kirigami as Kirigami

import online.wunjo.make as K

K.MonitorToolBarSurface {
    id: barZone
    objectName: "effecttoolbar"
    required property K.MonitorProxy monitorController
    required property bool isClipMonitor
    required property bool preview
    required property bool canGenerate
    signal requestGeneration()
    signal requestExit()
    property bool atTop: false
    readonly property int edgeMargin: (parent?.height ?? 0) < 270 ? 6 : 14
    readonly property int available: Math.max(0, (parent?.width ?? 0) - 24)
    readonly property int buttonCount: preview ? 6 : 7
    readonly property int columns: stacked ? Math.ceil(buttonCount / 2) : buttonCount
    readonly property int buttonSize: Math.min(32, Math.floor(available / columns))
    stacked: available < buttonCount * 24
    width: columns * buttonSize + 12
    anchors.horizontalCenter: parent.horizontalCenter
    y: atTop ? edgeMargin : Math.max(0, (parent?.height ?? 0) - height - edgeMargin)

    // The native video window can retain the palette from before a theme change.
    SystemPalette { id: colors }
    component MaskButton: K.SettingsIconButton {
        palette.windowText: colors.windowText
        palette.button: colors.button
        palette.buttonText: colors.buttonText
        width: barZone.buttonSize
        height: width
        padding: 2
    }
    Grid {
        id: buttons
        anchors.centerIn: parent
        columns: barZone.columns
        MaskButton {
            id: fullscreenButton
            objectName: "fullScreen"
            symbol: "view-fullscreen"
            label: KI18n.i18n("Switch Full Screen")
            onClicked: {
                barZone.monitorController.activateClipMonitor(barZone.isClipMonitor)
                K.Core.triggerAction('monitor_fullscreen')
            }
        }
        MaskButton {
            objectName: "generateFrames"
            symbol: "media-record"
            label: KI18n.i18n("Generate Mask")
            visible: !barZone.preview
            enabled: barZone.canGenerate
            palette.windowText: enabled ? colors.accent : colors.windowText
            opacity: enabled ? 1 : 0.4
            onClicked: barZone.requestGeneration()
        }
        MaskButton {
            objectName: "switchOpacity"
            symbol: "edit-opacity"
            label: KI18n.i18n("Change Opacity (0% - 25% - 50% - 100%)")
            onClicked: {
                if (barZone.monitorController.maskOpacity == 0) {
                    barZone.monitorController.maskOpacity = 25;
                } else if (barZone.monitorController.maskOpacity == 100) {
                    barZone.monitorController.maskOpacity = 0;
                } else {
                    barZone.monitorController.maskOpacity = barZone.monitorController.maskOpacity * 2;
                }
            }
        }
        MaskButton {
            objectName: "invertMask"
            symbol: "edit-select-invert"
            label: KI18n.i18n("Invert Mask")
            onClicked: {
                barZone.monitorController.maskInverted = !barZone.monitorController.maskInverted
            }
        }
        MaskButton {
            objectName: "abortMask"
            symbol: "dialog-close"
            label: !barZone.preview ? KI18n.i18n("Exit Mask Creation") : KI18n.i18n("Exit Preview Mode")
            onClicked: barZone.requestExit()
        }
        K.MonitorZoomButton {
            objectName: "maskZoom"
            popupEdge: barZone.atTop ? Qt.BottomEdge : Qt.TopEdge
            width: barZone.buttonSize
            height: width
            padding: 2
            horizontalPadding: 2
            contentItem: Item {
                Kirigami.Icon {
                    anchors.centerIn: parent
                    width: 16
                    height: 16
                    source: "zoom"
                    isMask: true
                    color: colors.windowText
                }
            }
            monitorController: barZone.monitorController
            isClipMonitor: barZone.isClipMonitor
        }

        MaskButton {
            objectName: "moveBar"
            symbol: barZone.atTop ? "arrow-down" : "arrow-up"
            label: KI18n.i18n("Move Toolbar")
            onClicked: barZone.atTop = !barZone.atTop
        }
    }
}
