// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Pane {
    id: root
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
    property int resolution: 0
    property var meter
    property var levels: []
    property int channels: 2
    signal seek(int frame)
    signal changeResolution(int index)
    signal menuRequested(int index, point anchor)
    readonly property bool compact: width < (monitor ? 580 : 760)
    readonly property int buttonWidth: compact ? 23 : Math.max(iconSize + 10, 31)
    horizontalPadding: 6
    verticalPadding: 3
    implicitHeight: monitor ? 46 : 38
    background: Item {
        Rectangle {
            anchors.centerIn: parent
            width: root.monitor ? Math.min(parent.width, row.implicitWidth + 18) : parent.width
            height: root.monitor ? parent.height - 6 : parent.height
            radius: root.monitor ? 9 : 0
            color: root.monitor ? root.palette.alternateBase : root.palette.window
            border.color: root.monitor ? Qt.alpha(root.palette.windowText, 0.08) : "transparent"
        }
    }
    contentItem: Flickable {
        id: viewport
        clip: true
        contentWidth: row.width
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
        RowLayout {
            id: row
            spacing: root.compact ? 0 : 2
            height: viewport.height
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
                    property string symbol: modelData.symbol || root.backend.iconName(command)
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
                        case "render": return renderButton
                        case "separator": return divider
                        case "spacer": return spacer
                        case "resolution": return quality
                        case "time": return timeEditor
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
                                symbolSize: root.compact ? Math.min(16, root.iconSize) : root.iconSize
                                symbol: item.symbol
                                label: item.caption
                                checked: item.command?.checked ?? false
                                background: Rectangle {
                                    radius: 6
                                    visible: tool.checked || tool.hovered || tool.visualFocus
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
                        id: quality
                        EditorComboBox {
                            id: resolutionBox
                            FontMetrics { id: metrics; font: resolutionBox.font }
                            implicitWidth: Math.max(root.compact ? 74 : 86, Math.ceil(metrics.advanceWidth("1080p")) + leftPadding + rightPadding)
                            implicitHeight: 32
                            leftPadding: mirrored ? 26 : 8
                            rightPadding: mirrored ? 8 : 26
                            contentItem: Label {
                                text: resolutionBox.displayText
                                font: resolutionBox.font
                                color: resolutionBox.palette.buttonText
                                verticalAlignment: Text.AlignVCenter
                                horizontalAlignment: Text.AlignHCenter
                            }
                            indicator: Kirigami.Icon {
                                x: resolutionBox.mirrored ? 6 : resolutionBox.width - width - 6
                                y: (resolutionBox.height - height) / 2
                                width: 14
                                height: 14
                                source: "go-down"
                                color: resolutionBox.palette.buttonText
                                isMask: true
                            }
                            popup.popupType: Popup.Window
                            model: ["1:1", "1080p", "720p", "540p", "360p", "270p"]
                            currentIndex: root.resolution
                            onActivated: index => root.changeResolution(index)
                            ToolTip.visible: hovered
                            ToolTip.text: KI18n.i18n("Preview resolution - lower resolution means faster preview")
                        }
                    }
                    Component {
                        id: timeEditor
                        ClipTimeField {
                            relativeEditing: true
                            implicitWidth: root.compact ? 120 : 132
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
