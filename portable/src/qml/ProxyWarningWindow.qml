// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    readonly property bool blocked: backend.blocked
    title: KI18n.i18nc("@title:window", "Warning")
    modality: Qt.ApplicationModal
    width: 690
    minimumWidth: 480
    minimumHeight: content.implicitHeight + 28
    height: minimumHeight
    color: colors.window
    SystemPalette { id: colors }

    function confirm() {
        backend.accept(allowOnce.checked, allowAlways.checked)
        close()
    }
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: root.close() }

    component Permission: CheckBox {
        id: control
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        implicitHeight: Math.max(30, implicitContentHeight + 8)
        padding: 0
        spacing: 8
        contentItem: Label {
            leftPadding: control.mirrored ? 0 : control.indicator.width + control.spacing
            rightPadding: control.mirrored ? control.indicator.width + control.spacing : 0
            text: control.text
            verticalAlignment: Text.AlignVCenter
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
            color: colors.windowText
            opacity: control.enabled ? 1 : 0.62
        }
    }

    ColumnLayout {
        id: content
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        Label {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
            text: root.blocked
                ? KI18n.i18n("Project file %1 contains suspicious proxy parameters. This command might be executed:", root.backend.projectName)
                : KI18n.i18n("Project file %1 contains unexpected parameters for proxy creation. This command might be executed:", root.backend.projectName)
        }
        Rectangle {
            id: panel
            Layout.fillWidth: true
            implicitHeight: Math.min(160, Math.ceil(command.contentHeight) + 20)
            color: colors.base
            border.color: colors.mid
            radius: 4
            Flickable {
                id: view
                objectName: "commandView"
                anchors.fill: parent
                anchors.margins: 10
                anchors.rightMargin: 18
                contentWidth: width
                contentHeight: command.height
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                flickableDirection: Flickable.VerticalFlick
                TextEdit {
                    id: command
                    objectName: "proxyCommand"
                    width: view.width
                    readOnly: true
                    selectByMouse: true
                    activeFocusOnTab: true
                    textFormat: TextEdit.RichText
                    text: root.backend.commandHtml
                    color: colors.text
                    selectionColor: colors.highlight
                    selectedTextColor: colors.highlightedText
                    wrapMode: TextEdit.Wrap
                    font.family: "monospace"
                    Accessible.name: KI18n.i18n("Proxy command")
                    Keys.onPressed: event => {
                        if (event.key === Qt.Key_PageDown || event.key === Qt.Key_PageUp) {
                            const delta = event.key === Qt.Key_PageDown ? view.height : -view.height
                            view.contentY = Math.max(0, Math.min(view.contentHeight - view.height, view.contentY + delta))
                            event.accepted = true
                        }
                    }
                }
                ScrollBar.vertical: ScrollBar {
                    id: bar
                    parent: panel
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    anchors.right: parent.right
                    anchors.margins: 3
                    width: 10
                    policy: ScrollBar.AsNeeded
                }
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            visible: !root.blocked
            spacing: 0
            Permission {
                id: allowOnce
                objectName: "allowOnce"
                text: KI18n.i18n("Allow using these parameters for this project")
                onCheckedChanged: if (!checked) allowAlways.checked = false
            }
            Permission {
                id: allowAlways
                objectName: "allowAlways"
                enabled: allowOnce.checked
                text: KI18n.i18n("Always allow these parameters")
            }
        }
        SettingsNotice {
            showIcon: false
            accent: root.blocked || allowOnce.checked ? Kirigami.Theme.negativeTextColor : Kirigami.Theme.neutralTextColor
            text: root.blocked ? KI18n.i18n("These parameters will be discarded.")
                : allowOnce.checked ? KI18n.i18n("If you are not the author of this project or don't understand the parameters, this might compromise your system's security.")
                : KI18n.i18n("These parameters will be discarded unless you allow them.")
        }
        RowLayout {
            Layout.alignment: Qt.AlignRight
            spacing: 6
            SettingsActionButton {
                objectName: "confirm"
                text: root.blocked ? KI18n.i18n("Continue") : KI18n.i18n("OK")
                onClicked: root.confirm()
                Keys.onReturnPressed: root.confirm()
                Keys.onEnterPressed: root.confirm()
            }
            SettingsActionButton {
                objectName: "abort"
                text: KI18n.i18n("Abort")
                onClicked: root.close()
                Keys.onReturnPressed: root.close()
                Keys.onEnterPressed: root.close()
            }
        }
    }
}
