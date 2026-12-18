// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Item {
    id: bar
    required property var shell
    required property var renderAction
    required property var layouts
    property bool menusVisible: true
    function findAction() { search.open() }
    CommandSearch {
        id: search
        shell: bar.shell
        transientParent: bar.Window.window
    }
    implicitHeight: Math.max(44, switcher.implicitHeight + 10, project.implicitHeight + 8)
    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: 1
        anchors.rightMargin: 10
        spacing: 4
        ToolButton {
            id: logo
            objectName: "applicationMenuButton"
            visible: bar.menusVisible
            Layout.preferredWidth: 38
            Layout.preferredHeight: 38
            hoverEnabled: true
            Accessible.name: KI18n.i18n("Wunjo Make")
            onClicked: Qt.callLater(bar.shell.openMenu)
            background: Rectangle {
                anchors.centerIn: parent
                width: 32
                height: 32
                radius: 7
                color: logo.down ? Qt.alpha(logo.palette.link, 0.16)
                     : logo.hovered || logo.visualFocus ? Qt.alpha(logo.palette.windowText, 0.08) : "transparent"
            }
            contentItem: Item {
                Kirigami.Icon {
                    anchors.centerIn: parent
                    width: 21
                    height: 21
                    source: "qrc:/pics/logo-mark-white.svg"
                    isMask: true
                    color: logo.down ? logo.palette.link : logo.palette.windowText
                }
            }
        }
        ToolButton {
            id: project
            objectName: "projectMenuButton"
            visible: bar.menusVisible
            Layout.maximumWidth: bar.width * 0.33
            Layout.minimumWidth: 62
            horizontalPadding: 6
            hoverEnabled: true
            text: Window.window?.title ?? ""
            Accessible.name: text
            ToolTip.text: text
            ToolTip.visible: hovered && caption.truncated
            onClicked: Qt.callLater(bar.shell.openMenu)
            background: Rectangle {
                radius: 7
                color: project.down ? Qt.alpha(project.palette.link, 0.16)
                     : project.hovered || project.visualFocus ? Qt.alpha(project.palette.windowText, 0.08) : "transparent"
            }
            contentItem: RowLayout {
                spacing: 9
                Label {
                    id: caption
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    text: project.text
                    font.weight: Font.DemiBold
                    textFormat: Text.PlainText
                    elide: Text.ElideMiddle
                }
                Kirigami.Icon {
                    Layout.preferredWidth: 14
                    Layout.preferredHeight: 14
                    source: "go-down"
                    isMask: true
                    color: project.palette.windowText
                }
            }
        }
        Item { Layout.fillWidth: true }
        Kirigami.Icon {
            visible: bar.layouts.saving
            Layout.preferredWidth: 16
            Layout.preferredHeight: 16
            source: "document-save"
            isMask: true
            color: palette.link
            Accessible.name: KI18n.i18n("Auto Save")
            HoverHandler { id: hover }
            ToolTip.visible: hover.hovered
            ToolTip.text: Accessible.name
        }
        Rectangle {
            implicitHeight: switcher.implicitHeight + 2
            implicitWidth: tools.implicitWidth + 2
            Layout.maximumWidth: bar.width * 0.4
            radius: 7
            color: Qt.alpha(palette.windowText, 0.055)
            border.color: Qt.alpha(palette.windowText, 0.075)
            RowLayout {
                id: tools
                anchors.fill: parent
                anchors.margins: 1
                spacing: 2
                LayoutBar {
                    id: switcher
                    Layout.fillWidth: true
                    Layout.minimumWidth: 70
                    backend: bar.layouts
                }
                Rectangle { implicitWidth: 1; implicitHeight: 16; color: Qt.alpha(palette.windowText, 0.14) }
                SettingsIconButton {
                    symbol: "search"
                    label: search.title
                    ToolTip.visible: hovered && !search.visible
                    onClicked: bar.findAction()
                }
            }
        }
        SettingsActionButton {
            visible: !!bar.renderAction?.visible
            enabled: !!bar.renderAction?.enabled
            text: bar.renderAction?.iconText ?? ""
            icon.name: "wunjo-render"
            highlighted: true
            display: bar.width < 900 ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
            ToolTip.text: text
            ToolTip.visible: hovered
            onClicked: bar.shell.runCommand(bar.renderAction, mapToGlobal(0, height))
        }
    }
}
