// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

import org.kde.kirigami as Kirigami

ChatCard {
    id: root
    required property var panel
    required property string cardId
    required property string title
    required property var payload
    readonly property string plugin: payload.plugin || ""
    readonly property string generator: payload.generator || ""
    readonly property var form: {
        // Refresh the form when the installed plugins change.
        void panel.pluginRevision
        return panel.backend.form(plugin, generator)
    }
    readonly property var state: panel.backend.evaluate(payload, panel.answers[cardId] || {})
    readonly property bool collapsed: !!payload.collapsed
    readonly property bool gated: !!form.actions?.some(action => action.gate)
    component CardAction: SettingsActionButton {
        id: action
        property bool primary: false
        palette.buttonText: primary && enabled ? root.palette.window : root.palette.windowText
        background: Rectangle {
            radius: 7
            color: action.primary && action.enabled ? root.palette.link : Qt.alpha(root.palette.windowText, action.hovered ? 0.14 : 0.075)
            border.color: action.visualFocus || action.hovered ? root.palette.link : "transparent"
            opacity: action.down ? 0.8 : 1
        }
    }

    function focusPrompt() {
        for (let i = 0; i < fields.count; ++i) {
            const item = fields.itemAt(i) as ChatField
            if (item && item.visible && item.focusPrompt())
                return
        }
    }

    contentItem: ColumnLayout {
        spacing: 6
        RowLayout {
            Kirigami.Icon {
                visible: !!root.form.icon
                source: root.form.icon || ""
                Layout.preferredWidth: 16
                Layout.preferredHeight: 16
                color: root.palette.windowText
                isMask: true
            }
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: root.form.title || KI18n.i18n("%1 is not installed.", root.title)
                font.weight: Font.DemiBold
                wrapMode: Text.Wrap
                textFormat: Text.PlainText
            }
            SettingsIconButton {
                id: exampleButton
                visible: !root.collapsed && !!root.form.example?.image
                checkable: true
                symbol: "media-playback-start"
                label: KI18n.i18n("Example")
            }
            SettingsIconButton {
                visible: !!root.form.fields
                objectName: "fold-" + root.cardId
                symbol: root.collapsed ? "go-next" : "go-down"
                label: root.collapsed ? KI18n.i18n("Expand") : KI18n.i18n("Collapse")
                onClicked: root.panel.controller.foldGeneratorCard(root.cardId, !root.collapsed)
            }
        }
        PluginPreview {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            example: root.form.example || ({})
            visible: exampleButton.visible && exampleButton.checked
            collapsible: true
            onCollapse: exampleButton.checked = false
        }
        Label {
            Layout.fillWidth: true
            visible: root.payload.author === "assistant"
            text: KI18n.i18n("filled in by the assistant")
            color: root.panel.secondary
            wrapMode: Text.Wrap
        }
        Label {
            Layout.fillWidth: true
            visible: root.collapsed && !!text
            text: root.state.summary
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
        }
        ColumnLayout {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            visible: !root.collapsed && !!root.form.fields
            spacing: 8
            Repeater {
                id: fields
                model: root.form.fields || []
                delegate: ChatField {
                    required property var modelData
                    field: modelData
                    card: root
                    visible: !!root.state.visible[field.key]
                }
            }
            Label {
                visible: !!text
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: root.state.message
                textFormat: Text.RichText
                wrapMode: Text.Wrap
                onLinkActivated: link => {
                    if (/^https?:\/\//i.test(link))
                        Qt.openUrlExternally(link)
                }
            }
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                visible: !!text
                text: root.state.missing
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
                color: Kirigami.Theme.neutralTextColor
            }
            Flow {
                id: actions
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                spacing: 6
                Repeater {
                    model: root.form.actions || []
                    delegate: CardAction {
                        primary: modelData.gate
                        required property var modelData
                        objectName: "action-" + modelData.id
                        text: modelData.label
                        width: Math.min(implicitWidth, actions.width)
                        enabled: !root.state.pending && (!modelData.gate || !root.state.missing)
                        visible: !modelData.gate || root.state.gate === modelData.id
                        onClicked: root.panel.controller.askGeneratorCard(root.cardId, modelData.id)
                    }
                }
                CardAction {
                    objectName: "dropPrice"
                    text: KI18n.i18nc("@action:button drop the calculated price", "Cancel")
                    visible: root.gated && !root.state.gate
                    onClicked: root.panel.controller.dropPrice(root.cardId)
                }
                CardAction {
                    primary: true
                    objectName: "generate"
                    text: root.state.confirmLabel || KI18n.i18nc("@action:button make what the card describes", "Generate")
                    width: Math.min(implicitWidth, actions.width)
                    visible: !root.state.gate
                    enabled: visible && !root.state.missing && !root.state.pending
                    onClicked: root.panel.controller.generate(root.cardId)
                }
            }
        }
    }
}
