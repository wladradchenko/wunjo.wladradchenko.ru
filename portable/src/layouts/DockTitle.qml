// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Wunjo.Dock 1.0
import online.wunjo.make
import org.kde.ki18n

DockTitleBase {
    id: bar
    SystemPalette { id: colors }
    property bool alignHeader: false
    readonly property QtObject floatButton: detach
    readonly property QtObject closeButton: close
    readonly property bool overlay: !!editorShell?.isOverlay(titleBarCpp)
    heightWhenVisible: overlay || editorShell?.titlesVisible || !Window.window || Window.window.transientParent
                       ? Math.max(34, Math.ceil(caption.implicitHeight) + 6) : 0
    color: colors.window
    clip: true
    RowLayout {
        anchors.fill: parent
        anchors.topMargin: bar.alignHeader ? 8 : 0
        anchors.leftMargin: 10
        anchors.rightMargin: 3
        spacing: 2
        Label {
            id: caption
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            text: bar.title
            wrapMode: Text.WordWrap
            maximumLineCount: 2
            font.pixelSize: bar.width < 280 ? 13 : 14
            textFormat: Text.PlainText
            elide: Text.ElideRight
            font.weight: Font.DemiBold
            HoverHandler { id: hover }
            ToolTip.visible: truncated && hover.hovered
            ToolTip.text: text
        }
        component ControlButton: SettingsIconButton {
            implicitWidth: 26
            implicitHeight: 26
            symbolSize: 14
        }
        ControlButton {
            visible: bar.minimizeButtonVisible
            symbol: "list-remove"
            label: KI18n.i18n("Minimize")
            onClicked: bar.minimizeButtonClicked()
        }
        ControlButton {
            objectName: "autoHideTitle"
            visible: !bar.overlay && Window.window && !Window.window.transientParent
            symbol: "sidebar-expand-right"
            label: KI18n.i18n("Auto-hide panel")
            onClicked: Qt.callLater(editorShell.toggleAutoHide, bar.titleBarCpp)
        }
        SettingsActionButton {
            visible: bar.overlay
            implicitHeight: 28
            text: KI18n.i18n("Pin panel")
            onClicked: Qt.callLater(editorShell.toggleAutoHide, bar.titleBarCpp)
        }
        ControlButton {
            id: detach
            visible: bar.floatButtonVisible
            symbol: "edit-copy"
            label: Window.window?.transientParent ? KI18n.i18n("Dock panel") : KI18n.i18n("Float panel")
            onClicked: {
                if (Window.window?.transientParent)
                    editorShell?.prepareDockReturn(Window.window)
                bar.floatButtonClicked()
            }
        }
        ControlButton {
            visible: bar.maximizeButtonVisible
            symbol: bar.maximizeUsesRestoreIcon ? "edit-copy" : "view-fullscreen"
            label: bar.maximizeUsesRestoreIcon ? KI18n.i18n("Restore") : KI18n.i18n("Maximize")
            onClicked: bar.maximizeButtonClicked()
        }
        ControlButton {
            id: close
            enabled: bar.closeButtonEnabled
            symbol: "window-close"
            label: KI18n.i18n("Close")
            onClicked: bar.closeButtonClicked()
        }
    }
}
