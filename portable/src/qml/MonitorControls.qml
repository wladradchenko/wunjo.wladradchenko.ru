// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import QtQuick.Templates as T
import org.kde.ki18n
import org.kde.kirigami as Kirigami

ColumnLayout {
    id: root
    property var notice: ({})
    property var workspace
    readonly property var timeline: workspace?.timeline ?? null
    readonly property var actions: timeline?.monitorActions ?? []
    spacing: 0
    Item {
        id: slot
        objectName: "monitorToolbar"
        readonly property bool normalMode: children.length && children[0].visible
        Layout.fillWidth: true
        Layout.preferredHeight: {
            for (const panel of children) {
                if (panel.visible) return Math.max(38, panel.implicitHeight)
            }
            return 38
        }
    }
    Row {
        id: shortcuts
        objectName: "monitorShortcuts"
        visible: root.actions.length > 0 && !!root.workspace && root.workspace.showShortcuts && slot.normalMode
        Layout.alignment: Qt.AlignHCenter
        Layout.bottomMargin: 9
        Layout.topMargin: 2
        spacing: 7
        FontMetrics { id: metrics; font.pixelSize: 13; font.weight: Font.Medium }
        // Measure translated captions at their natural size. Reserve the last
        // place for Plugins, with the full command menu on compact monitors.
        readonly property var shown: {
            const actions = root.actions
            const last = actions.length - 1
            if (last < 0) return []
            const cost = i => {
                const width = Math.ceil(metrics.advanceWidth(actions[i].label))
                return width > 192 ? Infinity : width + (actions[i].submenu ? 65 : 46)
            }
            let space = root.width - 16
            if (actions.length > 3 || actions.reduce((n, a, i) => n + cost(i) + spacing, 0) > space)
                space -= 32 + spacing
            const showPlugins = cost(last) <= space
            if (showPlugins) space -= cost(last) + spacing
            const result = []
            for (let i = 0; i < last && result.length < 2; ++i) {
                const width = cost(i)
                if (width <= space) {
                    result.push(i)
                    space -= width + spacing
                }
            }
            if (showPlugins) result.push(last)
            return result
        }
        component ActionBackground: Rectangle {
            required property T.AbstractButton control
            property bool primary: false
            radius: 7
            color: control.down ? Qt.alpha(control.palette.link, 0.26)
                 : control.hovered ? Qt.alpha(control.palette.link, 0.17)
                 : primary ? Qt.alpha(control.palette.link, 0.13) : Qt.alpha(control.palette.windowText, 0.055)
            border.color: control.visualFocus ? control.palette.link
                        : control.hovered || primary ? Qt.alpha(control.palette.link, 0.35)
                        : Qt.alpha(control.palette.windowText, 0.1)
        }
        Repeater {
            model: shortcuts.shown
            delegate: ToolButton {
                id: button
                required property int index
                required property int modelData
                readonly property var entry: root.actions[modelData]
                objectName: "monitorAction" + index
                implicitHeight: 32
                implicitWidth: implicitContentWidth + 22
                horizontalPadding: 11
                enabled: !!entry?.command?.enabled && !!entry?.command?.visible
                text: entry?.label ?? ""
                Accessible.name: entry?.fullLabel ?? text
                ToolTip.visible: hovered && ToolTip.text !== text
                ToolTip.text: entry?.fullLabel ?? text
                ToolTip.delay: 400
                onClicked: root.timeline?.triggerMonitorAction(modelData, button)
                background: ActionBackground { control: button; primary: button.index === 0 }
                contentItem: RowLayout {
                    spacing: 7
                    Kirigami.Icon {
                        Layout.preferredWidth: 16
                        Layout.preferredHeight: 16
                        source: button.entry?.symbol || "tools-wizard"
                        isMask: true
                        color: caption.color
                    }
                    Label {
                        id: caption
                        text: button.text
                        font: metrics.font
                        color: button.index === 0 ? Qt.tint(button.palette.windowText, Qt.alpha(button.palette.link, 0.74))
                                                  : button.palette.windowText
                        opacity: button.enabled ? 1 : 0.45
                        textFormat: Text.PlainText
                    }
                    Kirigami.Icon {
                        visible: !!button.entry?.submenu
                        Layout.preferredWidth: 12
                        Layout.preferredHeight: 12
                        source: "go-down"
                        isMask: true
                        color: caption.color
                    }
                }
            }
        }
        SettingsIconButton {
            id: more
            objectName: "monitorMoreActions"
            visible: root.actions.length > shortcuts.shown.length
            symbol: "view-more-symbolic"
            label: KI18n.i18n("More Options…")
            background: ActionBackground { control: more }
            onClicked: root.timeline?.triggerMonitorAction(-1, more, shortcuts.shown)
        }
    }
    PanelNotice {
        messageData: root.notice
        onDismissed: root.notice = ({})
    }
    Timer {
        id: dismiss
        onTriggered: root.notice = ({})
    }
    onNoticeChanged: {
        dismiss.stop()
        if (notice.timeout > 0) {
            dismiss.interval = notice.timeout
            dismiss.start()
        }
    }
}
