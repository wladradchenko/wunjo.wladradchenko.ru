// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

import org.kde.kirigami as Kirigami

EditorPopup {
    id: popup
    required property var panel
    property bool choosingMode: false
    readonly property MenuPalette contrast: MenuPalette { accentColor: popup.panel.palette.link }
    readonly property bool lightTheme: panel.palette.window.hslLightness > 0.5
    readonly property var colors: lightTheme ? contrast : panel.palette
    readonly property color secondary: lightTheme ? Qt.alpha(colors.windowText, 0.72) : panel.secondary
    padding: 6
    focus: true
    modal: true
    exit: Transition {}
    dim: true
    Overlay.modal: Rectangle { color: "#33000000" }
    // Anchor to the entire composer so wrapped lines and files never sit behind the menu.
    readonly property int gap: 8
    width: Math.min(304, parent.width)
    height: Math.min(Math.max(0, panel.height - panel.bottomPadding - parent.height - 2 * gap), list.implicitHeight + 2 * padding)
    y: -height - gap
    onAboutToShow: {
        choosingMode = false
        panel.controller.refreshModes()
    }
    onChoosingModeChanged: scroll.contentY = 0
    background: Rectangle {
        objectName: "commandsBackground"
        radius: 12
        color: popup.lightTheme ? popup.colors.window : popup.panel.popupColor
        border.color: Qt.alpha(popup.colors.windowText, 0.17)
    }

    component Entry: ItemDelegate {
        id: action
        required property string symbol
        property string hint
        property string command
        property bool submenu: false
        property bool stayOpen: submenu
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        padding: 9
        horizontalPadding: 10
        Accessible.name: text
        Keys.onDownPressed: nextItemInFocusChain().forceActiveFocus(Qt.TabFocusReason)
        Keys.onUpPressed: nextItemInFocusChain(false).forceActiveFocus(Qt.BacktabFocusReason)
        ToolTip.visible: hovered && !!hint
        ToolTip.text: hint
        ToolTip.delay: 500
        background: Rectangle {
            radius: 7
            color: action.hovered || action.visualFocus || action.checked ? Qt.alpha(popup.colors.link, 0.15) : "transparent"
        }
        contentItem: RowLayout {
            spacing: 10
            Kirigami.Icon {
                Layout.preferredWidth: 16
                Layout.preferredHeight: 16
                source: action.symbol
                color: popup.colors.windowText
                isMask: true
            }
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: action.text
                color: popup.colors.windowText
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
            }
            Label {
                visible: !!text
                text: action.command
                color: popup.secondary
            }
            Kirigami.Icon {
                visible: action.submenu
                Layout.preferredWidth: 16
                Layout.preferredHeight: 16
                source: "go-next"
                color: popup.secondary
                isMask: true
            }
        }
        signal activated()
        onClicked: {
            if (!stayOpen)
                popup.close()
            activated()
        }
    }

    contentItem: Flickable {
        id: scroll
        boundsBehavior: Flickable.StopAtBounds
        clip: true
        contentHeight: list.implicitHeight
        contentWidth: width
        ScrollBar.vertical: ScrollBar { id: bar }
        ColumnLayout {
            id: list
            width: scroll.width - (bar.visible ? 16 : 0)
            spacing: 1
            ColumnLayout {
                visible: !popup.choosingMode
                Layout.fillWidth: true
                spacing: 1
                Entry {
                    objectName: "switchModel"
                    symbol: "show-all-effects"
                    text: KI18n.i18n("Switch model…")
                    onActivated: popup.panel.showModels()
                }
                Entry {
                    objectName: "motionCommand"
                    symbol: "motion_path_animations"
                    text: KI18n.i18n("Motion Graphics")
                    checked: popup.panel.motionMode
                    onActivated: popup.panel.prepareMotion()
                }
                Entry {
                    objectName: "scene3dCommand"
                    symbol: "scene-3d"
                    text: KI18n.i18n("3D Scene")
                    visible: !!popup.panel.binPanel?.scenes
                    checked: popup.panel.sceneMode
                    onActivated: popup.panel.prepareScene3D()
                }
                Entry {
                    symbol: "folder"
                    text: KI18n.i18n("External MCP…")
                    hint: KI18n.i18n("Write the folder an outside agent works in — Claude Code, Cursor, Codex — and open it")
                    onActivated: popup.panel.controller.externalMcp()
                }
                Entry {
                    objectName: "modeMenu"
                    visible: popup.panel.modes.length > 0
                    symbol: "adjustlevels"
                    text: KI18n.i18n("Mode")
                    submenu: true
                    onActivated: popup.choosingMode = true
                }
                Rectangle {
                    Layout.fillWidth: true
                    Layout.margins: 6
                    Layout.preferredHeight: 1
                    color: popup.lightTheme ? popup.colors.mid : popup.panel.divider
                }
                Entry {
                    symbol: "list-add"
                    command: "/new"
                    text: KI18n.i18n("New chat")
                    onActivated: popup.panel.startNewSession()
                }
                Entry {
                    symbol: "document-open-recent"
                    command: "/history"
                    text: KI18n.i18n("Chat history")
                    onActivated: popup.panel.page = ChatPanel.History
                }
                Entry {
                    symbol: "text-plain"
                    command: "/skills"
                    text: KI18n.i18n("Skills")
                    onActivated: popup.panel.page = ChatPanel.Skills
                }
                Entry {
                    symbol: "view-refresh"
                    command: "/loops"
                    text: KI18n.i18n("Loops")
                    onActivated: popup.panel.page = ChatPanel.Loops
                }
            }
            ColumnLayout {
                visible: popup.choosingMode
                Layout.fillWidth: true
                spacing: 1
                Entry {
                    stayOpen: true
                    symbol: "go-previous"
                    text: KI18n.i18n("Commands and settings")
                    onActivated: popup.choosingMode = false
                }
                Repeater {
                    model: popup.panel.modes
                    delegate: Entry {
                        required property var modelData
                        objectName: "mode-" + modelData.id
                        text: modelData.name || modelData.id
                        hint: modelData.description || ""
                        checked: popup.panel.currentMode === modelData.id
                        symbol: checked ? "dialog-ok-apply" : "adjustlevels"
                        onActivated: popup.panel.controller.changeMode(modelData.id)
                    }
                }
            }
        }
    }
}
