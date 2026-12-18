// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

SettingsScrollView {
    id: root

    required property var backend
    readonly property var values: backend.values
    readonly property bool narrow: width < 590
    readonly property int fieldHeight: Math.max(30, Math.ceil(metrics.height) + 8)
    property string searchQuery
    readonly property string query: searchQuery.trim().toLowerCase()
    readonly property var labels: ({
        thumbnails: KI18n.i18n("Thumbnails:"),
        playback: KI18n.i18n("Playback and Seeking:"),
        scrolling: KI18n.i18n("Scrolling:"),
        selection: KI18n.i18n("On Selection:"),
        multiAudio: KI18n.i18n("Multi Stream Audio Clips"),
        developer: KI18n.i18n("Developer:"),
        videothumbnails: KI18n.i18n("Enable for Video"),
        audiothumbnails: KI18n.i18n("Enable for Audio"),
        displayallchannels: KI18n.i18n("Separate audio channels"),
        showmarkers: KI18n.i18n("Display clip markers comments"),
        trackheight: KI18n.i18n("Default track height:"),
        pauseonseek: KI18n.i18n("Pause playback when seeking"),
        jumptostart: KI18n.i18n("Jump to timeline start if playback is started on last frame in timeline"),
        seekonaddeffect: KI18n.i18n("Seek to clip when adding effect"),
        rewindOnStop: KI18n.i18n("Return playhead to start position on stop"),
        raise: KI18n.i18n("Raise Effects/Composition Stack for"),
        raisepropsclips: KI18n.i18n("Clips"),
        raisepropscompositions: KI18n.i18n("Compositions"),
        raisepropsmixes: KI18n.i18n("Mixes"),
        raisepropstracks: KI18n.i18n("Tracks"),
        autoscroll: KI18n.i18n("Autoscroll while playing"),
        centeredplayhead: KI18n.i18n("Fixed centered playhead"),
        scrollvertically: KI18n.i18n("Scroll vertically with scroll wheel, horizontally with Shift + scroll wheel"),
        multistream: KI18n.i18n("On import, enable:"),
        multistream_checktrack: KI18n.i18n("Check if project contains enough tracks"),
        uiDebugMode: KI18n.i18n("Enable debug mode")
    })
    readonly property string searchText: Object.values(labels).join("\n")

    FontMetrics { id: metrics; font: root.font }
    SystemPalette { id: colors }
    background: Rectangle { color: colors.window }

    component SettingLabel: Label {
        id: label
        wrapMode: Text.WordWrap
        background: Rectangle {
            visible: root.query.length > 0 && label.text.toLowerCase().includes(root.query)
            color: colors.highlight
            opacity: 0.28
            radius: 3
        }
    }

    component Caption: SettingLabel {
        Layout.preferredWidth: root.narrow ? -1 : 180
        Layout.alignment: Qt.AlignTop | (root.narrow ? Qt.AlignLeading : Qt.AlignTrailing)
        Layout.topMargin: root.narrow ? 0 : 1
        horizontalAlignment: root.narrow ? Text.AlignLeft : Text.AlignRight
    }

    component Option: CheckBox {
        id: option
        required property string setting
        property bool available: true

        text: root.labels[setting]
        enabled: available && root.backend.editable(setting)
        checked: root.values[setting]
        topPadding: 0
        bottomPadding: 0
        implicitHeight: Math.max(24, implicitContentHeight)
        onToggled: root.backend.setValue(setting, checked)

        contentItem: SettingLabel {
            text: option.text
            font: option.font
            leftPadding: option.mirrored ? 0 : option.indicator.width + option.spacing
            rightPadding: option.mirrored ? option.indicator.width + option.spacing : 0
            verticalAlignment: Text.AlignVCenter
        }
    }

    GridLayout {
        Layout.fillWidth: true
        columns: root.narrow ? 1 : 2
        columnSpacing: 8
        rowSpacing: root.narrow ? 6 : 8

        Caption { text: root.labels.thumbnails }
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 1

            Option { setting: "videothumbnails"; Layout.fillWidth: true }
            Option { setting: "audiothumbnails"; Layout.fillWidth: true }
            Option {
                setting: "displayallchannels"
                Layout.fillWidth: true
                available: root.values.audiothumbnails
            }
        }

        Caption { text: root.labels.playback }
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 1

            Option { setting: "pauseonseek"; Layout.fillWidth: true }
            Option { setting: "jumptostart"; Layout.fillWidth: true }
            Option { setting: "seekonaddeffect"; Layout.fillWidth: true }
            Option { setting: "rewindOnStop"; Layout.fillWidth: true }
        }

        Caption { text: root.labels.selection }
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 1

            SettingLabel { text: root.labels.raise; Layout.fillWidth: true }
            GridLayout {
                columns: root.narrow ? 2 : 4
                columnSpacing: 12
                rowSpacing: 2
                Option { setting: "raisepropsclips" }
                Option { setting: "raisepropscompositions" }
                Option { setting: "raisepropsmixes" }
                Option { setting: "raisepropstracks" }
            }
        }

        Caption { text: root.labels.scrolling }
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 1

            Option { setting: "autoscroll"; Layout.fillWidth: true }
            Option { setting: "centeredplayhead"; Layout.fillWidth: true }
            Option { setting: "scrollvertically"; Layout.fillWidth: true }
        }

        Item { visible: !root.narrow }
        Option { setting: "showmarkers"; Layout.fillWidth: true }

        Caption {
            text: root.labels.trackheight
            Layout.alignment: root.narrow ? Qt.AlignTop | Qt.AlignLeading : Qt.AlignVCenter | Qt.AlignTrailing
            Layout.topMargin: 0
        }
        SettingsSpinBox {
            Layout.preferredWidth: 84
            implicitHeight: root.fieldHeight
            from: 0
            to: 999
            enabled: root.backend.editable("trackheight")
            number: root.values.trackheight
            Accessible.name: root.labels.trackheight
            ToolTip.visible: hovered && enabled
            ToolTip.text: KI18n.i18n("Enter 0 to use the default track height.")
            onNumberEdited: newValue => root.backend.setValue("trackheight", newValue)
        }

        Caption {
            text: root.labels.multiAudio
            Layout.topMargin: root.narrow ? 0 : Math.max(0, (root.fieldHeight - implicitHeight) / 2)
        }
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 1

            RowLayout {
                spacing: 7

                SettingLabel { text: root.labels.multistream }
                EditorComboBox {
                    implicitHeight: root.fieldHeight
                    enabled: root.backend.editable("multistream")
                    model: [KI18n.i18n("All Audio Streams"), KI18n.i18n("First Audio Stream"), KI18n.i18n("First 2 Audio Streams")]
                    implicitContentWidthPolicy: ComboBox.WidestText
                    currentIndex: root.values.multistream
                    wheelEnabled: false
                    Accessible.name: root.labels.multistream
                    onActivated: root.backend.setValue("multistream", currentIndex)
                }
            }
            Option { setting: "multistream_checktrack"; Layout.fillWidth: true }
        }

        Caption { text: root.labels.developer }
        Option { setting: "uiDebugMode"; Layout.fillWidth: true }
    }
}
