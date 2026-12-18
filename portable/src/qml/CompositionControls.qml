// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

ColumnLayout {
    id: controls
    required property var host
    required property bool mix
    property int labelWidth
    property var tracks: []
    property int track: -1
    property int duration: 1
    property int position: 0
    property string alignment
    property bool freeAlignment: false
    spacing: 2

    component Caption: Label {
        Layout.preferredWidth: Math.min(controls.labelWidth, Math.max(0, controls.width - 216))
        elide: Text.ElideRight
        font.pixelSize: 13
        horizontalAlignment: Text.AlignRight
    }

    component AlignButton: Wunjo.EffectToggleButton {
        required property string side
        implicitWidth: 26
        implicitHeight: 27
        symbol: "align-horizontal-" + side
        checked: !controls.freeAlignment && controls.alignment === side
        onClicked: {
            if (checked) {
                controls.freeAlignment = true
            } else {
                controls.freeAlignment = false
                controls.host.command("align", side)
            }
        }
    }

    RowLayout {
        visible: !controls.mix
        Layout.fillWidth: true
        spacing: 6
        Caption {
            text: KI18n.i18n("Composition track:")
            Layout.preferredWidth: Math.max(implicitWidth, Math.min(controls.labelWidth, controls.width - 216))
        }
        Wunjo.EffectChoice {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            Layout.preferredHeight: 27
            Accessible.name: KI18n.i18n("Composition track:")
            model: controls.tracks
            textRole: "name"
            valueRole: "id"
            currentIndex: controls.tracks.findIndex(t => t.id === controls.track)
            onActivated: index => controls.host.command("track", controls.tracks[index].id)
        }
    }
    RowLayout {
        visible: controls.mix
        Layout.fillWidth: true
        spacing: 5
        Caption { text: KI18n.i18n("Duration:") }
        Wunjo.MarkerTimecodeField {
            Layout.preferredWidth: 126
            Layout.minimumWidth: 104
            Layout.preferredHeight: 27
            Accessible.name: KI18n.i18n("Duration:")
            backend: controls.host
            frame: controls.duration
            minimumFrame: 1
            onFrameEdited: value => controls.host.command(controls.freeAlignment ? "freeDuration" : "duration", value)
        }
        Item { Layout.fillWidth: true }
        AlignButton { side: "right"; label: KI18n.i18n("Align right") }
        AlignButton { side: "center"; label: KI18n.i18n("Center") }
        AlignButton { side: "left"; label: KI18n.i18n("Align left") }
    }
    RowLayout {
        visible: controls.mix
        Layout.fillWidth: true
        spacing: 5
        Caption { text: KI18n.i18n("Position:") }
        Wunjo.MarkerTimecodeField {
            Layout.preferredWidth: 126
            Layout.minimumWidth: 104
            Layout.preferredHeight: 27
            Accessible.name: KI18n.i18n("Position:")
            backend: controls.host
            frame: slider.pressed ? Math.round(slider.value) : controls.position
            maximumFrame: controls.duration
            onFrameEdited: value => controls.host.command("position", value)
        }
        Slider {
            id: slider
            Layout.minimumWidth: 48
            Layout.fillWidth: true
            Layout.preferredHeight: 27
            Accessible.name: KI18n.i18n("Position:")
            to: controls.duration
            value: controls.position
            onPressedChanged: if (!pressed && Math.round(value) !== controls.position) controls.host.command("position", Math.round(value))
            Keys.onRightPressed: if (value < to) controls.host.command("position", controls.position + 1)
            Keys.onLeftPressed: if (value > 0) controls.host.command("position", controls.position - 1)
        }
    }
}
