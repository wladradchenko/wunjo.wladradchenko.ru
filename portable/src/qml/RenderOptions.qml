// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

Wunjo.SettingsScrollView {
    id: root
    required property var backend
    readonly property var v: backend.values
    readonly property bool narrow: width < 326
    padding: 0
    enabled: !!v.profile

    component Toggle: CheckBox {
        id: toggle
        required property string key
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        implicitHeight: Math.max(25, implicitContentHeight + 4)
        padding: 1
        contentItem: Label {
            text: toggle.text
            leftPadding: toggle.indicator.width + toggle.spacing
            verticalAlignment: Text.AlignVCenter
            wrapMode: Text.Wrap
        }
        checked: !!root.v[key]
        onClicked: root.backend.setValue(key, checked)
    }
    component Choice: EditorComboBox {
        id: choice
        required property string key
        Layout.minimumWidth: 70
        Layout.fillWidth: true
        implicitHeight: Math.max(29, implicitContentHeight + 6)
        contentItem: Label {
            text: choice.displayText
            textFormat: Text.PlainText
            leftPadding: 8
            rightPadding: 8
            verticalAlignment: Text.AlignVCenter
            wrapMode: Text.Wrap
        }
        wheelEnabled: false
        currentIndex: root.v[key]
        onActivated: root.backend.setValue(key, currentIndex)
    }
    component NumberBox: Wunjo.SettingsSpinBox {
        required property string key
        Layout.minimumWidth: 75
        Layout.fillWidth: true
        implicitHeight: 29
        number: root.v[key]
        wheelEnabled: false
        onValueModified: root.backend.setValue(key, value)
    }
    component Group: Frame {
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        padding: 8
        background: Rectangle {
            color: "transparent"
            radius: 4
            border.color: root.palette.mid
        }
    }
    component Scale: Slider {
        required property string key
        Layout.fillWidth: true
        Layout.minimumWidth: 80
        implicitHeight: 25
        from: 0
        stepSize: 1
        value: root.v[key]
        onMoved: root.backend.setValue(key, Math.round(value))
    }

    Group {
        ColumnLayout {
            anchors.fill: parent
            spacing: 4
            Toggle { key: "video"; text: KI18n.i18n("Video"); enabled: root.v.videoAvailable }
            GridLayout {
                enabled: root.v.video
                columns: root.narrow ? 1 : 2
                columnSpacing: 8
                rowSpacing: 5
                Label { text: KI18n.i18n("Interpolation") }
                Choice {
                    key: "interpolation"
                    model: [KI18n.i18n("Nearest (fast)"), KI18n.i18n("Bilinear (good)"), KI18n.i18n("Bicubic (better)"), KI18n.i18n("Lanczos (best)")]
                }
                Label { text: KI18n.i18n("Deinterlacer") }
                Choice {
                    key: "deinterlacer"
                    model: [KI18n.i18n("One Field (fast)"), KI18n.i18n("Linear Blend (fast)"), KI18n.i18n("YADIF - temporal only (good)"),
                            KI18n.i18n("YADIF (better)"), KI18n.i18n("BWDIF (best)")]
                }
                Label { text: KI18n.i18n("Overlay:") }
                Choice {
                    key: "overlay"
                    model: [KI18n.i18n("None"), KI18n.i18n("Timecode"), KI18n.i18n("Timecode Non Drop Frame"), KI18n.i18n("Frame Number")]
                }
                Label { text: KI18n.i18n("Aspect Ratio:") }
                Choice {
                    key: "aspect"
                    model: [KI18n.i18n("Default"), KI18n.i18n("Horizontal (16:9)"), KI18n.i18n("Vertical (9:16)"), KI18n.i18n("Square (1:1)")]
                }
                Toggle {
                    key: "rescale"
                    text: KI18n.i18n("Rescale")
                    enabled: root.v.canRescale
                }
                RowLayout {
                    enabled: root.v.canRescale && root.v.rescale
                    NumberBox { key: "width"; from: 2; to: 10000; stepSize: 2 }
                    Label { text: "×" }
                    NumberBox { key: "height"; from: 2; to: 10000; stepSize: 2 }
                }
                Toggle { key: "fullColor"; Layout.columnSpan: root.narrow ? 1 : 2; text: KI18n.i18n("Render full color range") }
                Toggle { key: "preview"; Layout.columnSpan: root.narrow ? 1 : 2; text: KI18n.i18n("Render at Preview Resolution") }
                Toggle { key: "proxy"; Layout.columnSpan: root.narrow ? 1 : 2; visible: root.v.proxyAvailable; text: KI18n.i18n("Use Proxy Clips") }
            }
        }
    }
    Group {
        ColumnLayout {
            anchors.fill: parent
            spacing: 3
            Toggle { key: "audio"; text: KI18n.i18n("Audio"); enabled: root.v.audioAvailable }
            Toggle { key: "stems"; text: KI18n.i18n("Separate file for each audio track"); enabled: root.v.audio }
        }
    }
    Group {
        ColumnLayout {
            anchors.fill: parent
            enabled: root.v.qualityAllowed
            spacing: 3
            Toggle { key: "customQuality"; text: KI18n.i18n("Custom Quality") }
            RowLayout {
                enabled: root.v.customQuality
                Label { text: KI18n.i18n("Low"); visible: !root.narrow }
                Scale { key: "quality"; to: root.v.qualityMax }
                Label { text: Math.round(root.v.quality * 100 / root.v.qualityMax) + "%"; Layout.preferredWidth: 42 }
                Label { text: KI18n.i18n("High"); visible: !root.narrow }
            }
        }
    }
    Group {
        GridLayout {
            anchors.fill: parent
            columns: 2
            rowSpacing: 4
            Label { Layout.columnSpan: 2; text: KI18n.i18n("Encoder"); font.weight: Font.DemiBold }
            Label { text: KI18n.i18n("Speed:") }
            Scale {
                key: "speed"
                enabled: root.v.speedMax > 0
                to: Math.max(0, root.v.speedMax)
                ToolTip.visible: hovered || pressed
                ToolTip.text: KI18n.i18n("Codec speed parameters:\n%1", root.v.speedTip)
            }
            Label { text: KI18n.i18n("Threads:") }
            NumberBox {
                key: "threads"
                enabled: root.v.threadsAllowed
                from: 0
                to: root.v.maxThreads
                textFromValue: value => value === 0 ? KI18n.i18n("Auto") : value.toString()
            }
        }
    }
    Group {
        ColumnLayout {
            anchors.fill: parent
            spacing: 5
            Toggle { key: "parallel"; text: KI18n.i18n("Parallel Processing"); enabled: root.v.parallelAllowed }
            RowLayout {
                enabled: root.v.parallel
                Label { text: KI18n.i18n("Threads:") }
                NumberBox { key: "processingThreads"; from: 1; to: root.v.maxThreads }
            }
            Wunjo.SettingsNotice {
                visible: root.v.parallel
                text: KI18n.i18n("Parallel processing may cause render artifacts")
                warning: true
                showIcon: false
            }
        }
    }
    ColumnLayout {
        spacing: 3
        Toggle {
            key: "twoPass"
            text: KI18n.i18n("2 pass")
            enabled: root.v.twoPassAllowed && root.v.video
            ToolTip.visible: hovered
            ToolTip.text: KI18n.i18n("Two pass rendering allows a better control over the final rendered file size.\nNot compatible with variable bitrate, and only relevant for some video codecs.")
        }
        RowLayout {
            Toggle { key: "metadata"; text: KI18n.i18n("Export metadata") }
            Label {
                text: KI18n.i18n("Edit metadata")
                font.underline: true
                color: palette.link
                ToolTip.visible: hover.hovered && !!root.v.metadataTip
                ToolTip.text: root.v.metadataTip
                HoverHandler { id: hover; cursorShape: Qt.PointingHandCursor }
                TapHandler { onTapped: root.backend.editMetadata() }
            }
        }
        Toggle {
            key: "subtitles"
            text: KI18n.i18n("Embed subtitles instead of burning them")
            enabled: root.v.canEmbed
            ToolTip.visible: hovered
            ToolTip.text: KI18n.i18n("Only works for the matroska (mkv) format")
        }
        Toggle { key: "openFolder"; text: KI18n.i18n("Open folder after export") }
        Toggle { key: "play"; text: KI18n.i18n("Play after render") }
        Toggle { key: "keepLogs"; text: KI18n.i18n("Keep log files") }
        Toggle { key: "addToBin"; text: KI18n.i18n("Add to Project Bin") }
        Label { text: KI18n.i18n("Parameters"); Layout.topMargin: 6 }
        TextArea {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            readOnly: true
            textFormat: TextEdit.PlainText
            selectByMouse: true
            text: root.v.parameters
            wrapMode: TextEdit.Wrap
        }
    }
}
