// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

RowLayout {
    id: root
    required property var backend
    spacing: 4
    SettingsIconButton {
        symbol: "zoom-out"
        label: KI18n.i18n("Zoom Out")
        enabled: root.backend.zoom > 0
        onClicked: root.backend.slotSetIconSize(root.backend.zoom - 1)
    }
    Slider {
        objectName: "binZoom"
        Layout.fillWidth: true
        Layout.minimumWidth: 40
        Accessible.name: KI18n.i18n("Zoom")
        from: 0
        to: 10
        stepSize: 1
        Keys.onShortcutOverride: event => {
            if (event.key === Qt.Key_Left || event.key === Qt.Key_Right)
                event.accepted = true
        }
        snapMode: Slider.SnapAlways
        value: root.backend.zoom
        onMoved: root.backend.slotSetIconSize(Math.round(value))
    }
    SettingsIconButton {
        symbol: "zoom-in"
        label: KI18n.i18n("Zoom In")
        enabled: root.backend.zoom < 10
        onClicked: root.backend.slotSetIconSize(root.backend.zoom + 1)
    }
}
