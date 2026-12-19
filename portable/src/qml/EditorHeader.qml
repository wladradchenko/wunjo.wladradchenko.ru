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
    readonly property var frame: Window.window
    readonly property bool split: !!frame?.splitHeader && !!frame.topLeftGroup && !!frame.topRightGroup
    implicitHeight: Math.max(44, switcher.implicitHeight + 10, titleWidth.height + 22)
    RowLayout {
        anchors.left: parent.left
        anchors.leftMargin: 1
        height: parent.height
        width: bar.split ? bar.frame.topLeftGroup.width - 7 : bar.width * 0.4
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
            Layout.maximumWidth: parent.width - logo.width - (bar.layouts.saving ? 28 : 6)
            Layout.minimumWidth: 52
            Layout.preferredWidth: Math.ceil(titleWidth.advanceWidth) + 36
            Layout.preferredHeight: bar.height - 6
            verticalPadding: 0
            horizontalPadding: 6
            hoverEnabled: true
            text: Window.window?.title ?? ""
            Accessible.name: text
            ToolTip.text: text
            ToolTip.visible: hovered && (caption.truncated || (stacked && !profile.visible))
            readonly property int divider: text.indexOf("/ ")
            readonly property bool stacked: divider > 0 && titleWidth.advanceWidth > availableWidth - 23
            TextMetrics { id: titleWidth; font: caption.font; text: project.text }
            onClicked: Qt.callLater(bar.shell.openMenu)
            background: Rectangle {
                radius: 7
                color: project.down ? Qt.alpha(project.palette.link, 0.16)
                     : project.hovered || project.visualFocus ? Qt.alpha(project.palette.windowText, 0.08) : "transparent"
            }
            contentItem: ColumnLayout {
                spacing: 0
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 9
                    Label {
                        id: caption
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        text: project.stacked ? project.text.slice(0, project.divider).trim() : project.text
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
                Label {
                    id: profile
                    Layout.minimumWidth: 0
                    visible: project.stacked && implicitWidth <= project.availableWidth
                    text: project.text.slice(project.divider + 2)
                    font.pixelSize: 12
                    color: Qt.alpha(project.palette.windowText, 0.7)
                    textFormat: Text.PlainText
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
    }
    RowLayout {
        id: actions
        anchors.right: parent.right
        anchors.rightMargin: margin + railWidth
        height: parent.height
        readonly property int margin: railWidth ? 6 : 8
        readonly property real railWidth: bar.split ? bar.frame.topRightGroup.headerRailWidth : 0
        readonly property real available: (bar.split ? bar.frame.topRightGroup.width - railWidth : bar.width * 0.55) - 2 * margin
        readonly property real toolWidth: switcher.implicitWidth + 40
        readonly property bool compactLayout: toolWidth + (render.visible ? render.implicitHeight + spacing : 0) > available
        spacing: 4
        Rectangle {
            implicitHeight: switcher.implicitHeight + 2
            implicitWidth: actions.compactLayout ? 92 : actions.toolWidth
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
                    Layout.minimumWidth: 52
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
            id: render
            visible: !!bar.renderAction?.visible
            enabled: !!bar.renderAction?.enabled
            text: bar.renderAction?.iconText ?? ""
            icon.name: "wunjo-render"
            highlighted: true
            TextMetrics { id: renderLabel; text: render.text; font: render.font }
            display: actions.compactLayout || actions.toolWidth + Math.max(82, renderLabel.advanceWidth + 40) + actions.spacing > actions.available
                     ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
            horizontalPadding: display === AbstractButton.IconOnly ? 0 : 9
            ToolTip.text: text
            ToolTip.visible: hovered
            onClicked: bar.shell.runCommand(bar.renderAction, mapToGlobal(0, height))
        }
    }
}
