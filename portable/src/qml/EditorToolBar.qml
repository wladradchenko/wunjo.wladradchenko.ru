// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Pane {
    id: root
    // A native monitor window has its own palette. Bind individual roles
    // so switching themes also updates the controls already on screen.
    SystemPalette { id: colors }
    palette.window: colors.window
    palette.windowText: colors.windowText
    palette.text: colors.text
    palette.buttonText: colors.buttonText
    palette.button: colors.button
    palette.base: colors.base
    palette.link: colors.accent
    palette.highlight: colors.highlight
    palette.highlightedText: colors.highlightedText
    palette.mid: colors.mid
    // Each entry describes one action or a special control in the configured order.
    required property var entries
    required property var backend
    property bool monitor: false
    property var timecode
    property int offset: 0
    property int maximum: 2147483647
    property bool activeMonitor: false
    property bool showMeter: false
    property int iconSize: 16
    property var timeField
    function focusTimecode() {
        if (timeField) {
            timeField.forceActiveFocus()
            timeField.selectAll()
        }
    }
    property int frame: 0
    property int duration: 0
    property var sequenceTabs
    property var workspace
    property var meter
    property var levels: []
    property int channels: 2
    signal seek(int frame)
    signal menuRequested(int index, point anchor)
    property bool menuOpen: false
    readonly property bool floating: monitor && !workspace?.clipMonitor
    // Measure against the video surface, not the floating panel's own implicit width.
    readonly property real available: floating ? (workspace?.video?.width ?? width) - 12 : width
    readonly property bool compact: available < (monitor ? 580 : 760)
    readonly property bool stacked: monitor && available < (workspace?.clipMonitor ? 456 : 392) + (showMeter ? 62 : 0)
    readonly property int buttonWidth: compact ? (stacked && available < 250 ? 20 : 23) : Math.max(iconSize + 10, 31)
    horizontalPadding: 6
    verticalPadding: 3
    implicitHeight: floating ? surface.implicitHeight : stacked ? 70 : monitor ? 40 : 38
    implicitWidth: floating ? Math.max(row.implicitWidth, clocks.implicitWidth) + horizontalPadding * 2 : implicitContentWidth + horizontalPadding * 2
    background: MonitorToolBarSurface {
        id: surface
        floating: root.floating
        stacked: root.stacked
    }
    Component {
        id: durationLabel
        Label {
            objectName: "monitorDuration"
            text: root.timecode?.formatFrame(root.duration, 0) ?? ""
            font.pixelSize: 13
            leftPadding: root.compact ? 4 : 9
            rightPadding: root.compact ? 4 : 12
            opacity: 0.65
            HoverHandler { id: hoverDuration }
            ToolTip.visible: hoverDuration.hovered
            ToolTip.text: KI18n.i18n("Duration")
        }
    }
    Component {
        id: timeEditor
        ClipTimeField {
            id: monitorTime
            relativeEditing: true
            inlinePopup: root.floating
            // Reserve the step buttons and the bold format even on the inactive monitor.
            implicitWidth: Math.ceil(Math.max(clockMetrics.advanceWidth, contentWidth)) + leftPadding + rightPadding + 4
            TextMetrics {
                id: clockMetrics
                font.family: monitorTime.font.family
                font.pixelSize: monitorTime.font.pixelSize
                font.bold: true
                text: root.timecode?.inputMask || "8888888888"
            }
            font.pixelSize: 13
            horizontalAlignment: TextInput.AlignRight
            leftPadding: 4
            background: Rectangle {
                radius: 5
                color: monitorTime.activeFocus || monitorTime.hovered ? root.palette.base : "transparent"
                border.color: monitorTime.activeFocus ? root.palette.link : "transparent"
            }
            backend: root.timecode
            objectName: "monitorTimecode"
            offset: root.offset
            maximumFrame: root.maximum
            font.bold: root.activeMonitor
            Component.onCompleted: root.timeField = this
            onOffsetChanged: refresh()
            onBackendChanged: refresh()
            frame: root.frame
            onFrameEdited: n => root.seek(n)
        }
    }
    contentItem: Flickable {
        id: viewport
        clip: true
        contentWidth: Math.max(row.width, clocks.width)
        contentHeight: height
        boundsBehavior: Flickable.StopAtBounds
        flickableDirection: Flickable.HorizontalFlick
        WheelHandler {
            enabled: viewport.contentWidth > viewport.width
            onWheel: event => {
                viewport.contentX = Math.max(0, Math.min(viewport.contentWidth - viewport.width,
                                                        viewport.contentX - (event.angleDelta.x || event.angleDelta.y)))
            }
        }
        Row {
            id: clocks
            x: Math.max(0, Math.round((viewport.width - width) / 2))
            height: root.stacked ? 32 : 0
            spacing: 3
            Loader { active: root.stacked; sourceComponent: timeEditor }
            Loader { anchors.verticalCenter: parent.verticalCenter; active: root.stacked; sourceComponent: durationLabel }
        }
        RowLayout {
            id: row
            y: clocks.height
            spacing: root.compact ? 0 : 2
            height: viewport.height - clocks.height
            width: root.monitor ? implicitWidth : Math.max(implicitWidth, viewport.width)
            x: root.monitor ? Math.max(0, Math.round((viewport.width - width) / 2)) : 0
            Repeater {
                model: root.entries
                delegate: Loader {
                    id: item
                    required property int index
                    required property var modelData
                    readonly property var command: modelData.action
                    readonly property string kind: modelData.task ? "render" : modelData.kind
                    readonly property string caption: command?.iconText || command?.toolTip || command?.text || ""
                    function openMenu() { root.menuRequested(index, mapToItem(root, 0, height)) }
                    visible: (command?.visible ?? true) && (kind !== "meter" || root.showMeter)
                             && (!root.stacked || (kind !== "time" && kind !== "duration" && kind !== "separator"))
                    property string symbol: modelData.symbol || root.backend?.iconName(command) || ""
                    Connections {
                        target: item.command
                        function onChanged() {
                            if (!item.modelData.symbol)
                                item.symbol = root.backend.iconName(item.command)
                        }
                    }
                    enabled: command?.enabled ?? true
                    Layout.fillWidth: kind === "meter" || kind === "spacer"
                    Layout.preferredWidth: kind === "meter" ? 60 : implicitWidth
                    Layout.minimumWidth: Layout.preferredWidth
                    sourceComponent: {
                        switch (kind) {
                        case "custom": return item.modelData.component
                        case "render": return renderButton
                        case "separator": return divider
                        case "spacer": return spacer
                        case "duration": return root.stacked ? null : durationLabel
                        case "time": return root.stacked ? null : timeEditor
                        case "label": return offsetLabel
                        case "meter": return levelsView
                        case "mode": case "clock": case "text": return captionButton
                        default: return iconButton
                        }
                    }
                    Component {
                        id: spacer
                        Item { implicitWidth: 6 }
                    }
                    Component {
                        id: renderButton
                        RenderTaskButton {
                            task: item.modelData.task
                            buttonWidth: root.buttonWidth
                            iconSize: root.compact ? Math.min(16, root.iconSize) : root.iconSize
                        }
                    }
                    Component {
                        id: divider
                        Item {
                            implicitWidth: root.compact ? 4 : 11
                            implicitHeight: 22
                            Rectangle { anchors.centerIn: parent; width: 1; height: 20; color: root.palette.mid }
                        }
                    }
                    Component {
                        id: iconButton
                        Row {
                            SettingsIconButton {
                                id: tool
                                objectName: item.command?.objectName ?? ""
                                implicitWidth: root.buttonWidth
                                implicitHeight: Math.max(30, root.iconSize + 6)
                                symbolSize: item.kind === "split" ? 20 : root.compact ? Math.min(16, root.iconSize) : root.iconSize
                                symbol: item.symbol
                                readonly property bool sequenceEffects: !!root.sequenceTabs && objectName === "master_effects"
                                label: sequenceEffects ? item.caption + "\n" + (root.sequenceTabs.sequences[root.sequenceTabs.selected]?.name || KI18n.i18n("Sequence"))
                                                       : item.caption
                                DropArea {
                                    id: effectDrop
                                    enabled: tool.sequenceEffects
                                    anchors.fill: parent
                                    keys: ["wunjo/effect"]
                                    onDropped: drop => {
                                        if (root.sequenceTabs.dropSequenceEffect(drop.getDataAsString("wunjo/effect"),
                                                                                 drop.getDataAsString("wunjo/effectsource"))) {
                                            drop.acceptProposedAction()
                                            Qt.callLater(item.command.trigger)
                                        }
                                    }
                                }
                                checked: item.command?.checked ?? false
                                background: Rectangle {
                                    radius: 6
                                    visible: tool.checked || tool.hovered || tool.visualFocus || effectDrop.containsDrag
                                    color: tool.checked ? Qt.alpha(tool.palette.link, 0.2) : tool.palette.mid
                                    border.color: tool.visualFocus ? tool.palette.link : "transparent"
                                }
                                onClicked: {
                                    if (item.kind === "menu") item.openMenu()
                                    else Qt.callLater(item.command.trigger)
                                }
                            }
                            SettingsIconButton {
                                visible: item.kind === "split"
                                implicitWidth: 17
                                implicitHeight: 30
                                symbol: "go-down"
                                label: KI18n.i18n("More Options…")
                                onClicked: item.openMenu()
                            }
                        }
                    }
                    Component {
                        id: captionButton
                        SettingsActionButton {
                            flat: item.kind === "clock"
                            implicitHeight: 32
                            implicitWidth: Math.max(36, implicitContentWidth + 24)
                            icon.name: item.kind === "mode" ? item.symbol : ""
                            display: root.width < 790 && item.kind === "mode" ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
                            text: item.command?.iconText || item.command?.text || ""
                            ToolTip.visible: hovered
                            ToolTip.text: text
                            onClicked: item.kind === "text" ? Qt.callLater(item.command.trigger) : item.openMenu()
                        }
                    }
                    Component {
                        id: offsetLabel
                        Label { text: item.command?.text ?? ""; leftPadding: 8; rightPadding: 8 }
                    }
                    Component {
                        id: levelsView
                        MixerMeter {
                            objectName: "monitorLevels"
                            implicitWidth: 60
                            implicitHeight: 30
                            horizontal: true
                            controls: root.meter
                            channels: root.channels
                            levels: root.levels
                        }
                    }
                }
            }
            Item { Layout.fillWidth: true; visible: !root.monitor }
        }
    }
}
