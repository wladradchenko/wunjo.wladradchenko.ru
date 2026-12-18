// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

RowLayout {
    id: bar
    required property var host
    property bool horizontalFlip
    property bool verticalFlip
    property bool exporting
    property bool masking
    property int progress: 100
    readonly property bool busy: progress < 100
    spacing: 3
    Label { text: KI18n.i18n("Flip"); leftPadding: 6; visible: bar.width > 294 }
    Wunjo.EffectToggleButton {
        symbol: "object-flip-horizontal"
        label: KI18n.i18n("Horizontal Flip")
        checked: bar.horizontalFlip
        onClicked: bar.host.command("horizontal", !checked)
    }
    Wunjo.EffectToggleButton {
        symbol: "object-flip-vertical"
        label: KI18n.i18n("Vertical Flip")
        checked: bar.verticalFlip
        onClicked: bar.host.command("vertical", !checked)
    }
    Item { Layout.fillWidth: !bar.busy }
    Button {
        visible: !bar.busy
        Layout.preferredHeight: 28
        Layout.maximumWidth: Math.max(72, bar.width - 84)
        text: bar.masking ? KI18n.i18n("Abort Mask Creation") : bar.exporting ? KI18n.i18n("Exporting…") : KI18n.i18n("Remove Background")
        ToolTip.visible: hovered
        ToolTip.text: bar.masking || bar.exporting ? text : KI18n.i18n("Remove background using AI model")
        onClicked: bar.host.command("mask", true)
    }
    ProgressBar {
        visible: bar.busy
        Layout.fillWidth: true
        Layout.minimumWidth: 30
        value: bar.progress
        to: 100
        indeterminate: bar.progress < 0
    }
    Label { visible: bar.busy && bar.progress >= 0; text: bar.progress + "%" }
    Wunjo.SettingsIconButton {
        visible: bar.busy
        symbol: "process-stop"
        label: KI18n.i18n("Abort Mask Creation")
        onClicked: bar.host.command("abort", true)
    }
}
