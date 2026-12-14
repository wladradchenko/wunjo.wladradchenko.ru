// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import QtQuick.Dialogs as Dialogs

SettingsScrollView {
    id: root
    required property var backend
    readonly property var clips: [
        ["videoColor", KI18n.i18n("Video clip color:")], ["audioColor", KI18n.i18n("Audio clip color:")],
        ["titleColor", KI18n.i18n("Title clip color:")], ["imageColor", KI18n.i18n("Image clip color:")],
        ["slideshowColor", KI18n.i18n("Slideshow clip color:")]
    ]
    readonly property string searchText: [audio.text, overlay.text, safe.text, backgroundLabel.text, grid.text, categoriesLabel.text,
                                          ...clips.map(row => row[1]), ...backend.markers.categories.map(row => row.name)].join("\n")
    leftPadding: 16

    function choose(setting, color) {
        picker.setting = setting
        picker.selectedColor = color
        picker.open()
    }

    component Swatch: Button {
        id: swatch
        required property string setting
        required property string label
        implicitWidth: 63
        implicitHeight: 30
        enabled: root.backend.editable(setting)
        Accessible.name: label
        ToolTip.visible: hovered
        ToolTip.text: fill.color.toString()
        contentItem: Rectangle {
            id: fill
            radius: 2
            color: {
                const tint = root.backend.values[swatch.setting]
                return tint.a ? tint : root.backend.clipColor(swatch.setting)
            }
        }
        onClicked: root.choose(setting, fill.color)
    }
    component Caption: Label {
        Layout.preferredWidth: root.width < 625 ? 185 : 234
        wrapMode: Text.WordWrap
    }
    GridLayout {
        columns: 2
        columnSpacing: 10
        rowSpacing: 5
        Caption { id: audio; text: KI18n.i18n("Audio thumbnail colors:") }
        RowLayout {
            Swatch { setting: "thumbColor1"; label: audio.text + " 1" }
            Swatch { setting: "thumbColor2"; label: audio.text + " 2" }
        }
        Caption { id: overlay; text: KI18n.i18n("Monitor composition guides:") }
        Swatch { setting: "overlayColor"; label: overlay.text }
        Caption { id: safe; text: KI18n.i18n("Monitor safe zone:") }
        Swatch { setting: "safeColor"; label: safe.text }
        Caption { id: backgroundLabel; text: KI18n.i18n("Monitor background color:") }
        Swatch { setting: "window_background"; label: backgroundLabel.text }
        Caption { id: grid; text: KI18n.i18n("Monitor grid") }
        RowLayout {
            SettingsNumber { backend: root.backend; setting: "monitorGridH"; from: 2; to: 2000; Accessible.name: grid.text + " X" }
            Label { text: "×" }
            SettingsNumber { backend: root.backend; setting: "monitorGridV"; from: 2; to: 2000; Accessible.name: grid.text + " Y" }
        }
    }
    Label { id: categoriesLabel; font.weight: Font.DemiBold; text: KI18n.i18n("Markers Categories") }
    MarkerCategories {
        Layout.fillWidth: true
        Layout.maximumWidth: 640
        backend: root.backend.markers
    }
    GridLayout {
        columns: root.width > 690 ? 2 : 1
        columnSpacing: 24
        rowSpacing: 5
        Repeater {
            model: root.clips
            delegate: RowLayout {
                id: clip
                required property var modelData
                spacing: 10
                Caption { text: clip.modelData[1] }
                Swatch { setting: clip.modelData[0]; label: clip.modelData[1] }
            }
        }
    }
    SettingsActionButton { text: KI18n.i18n("Reset clip colors to default"); onClicked: root.backend.resetClipColors() }

    Dialogs.ColorDialog {
        id: picker
        property string setting
        options: Dialogs.ColorDialog.DontUseNativeDialog
        onAccepted: root.backend.setValue(setting, selectedColor)
    }
}
