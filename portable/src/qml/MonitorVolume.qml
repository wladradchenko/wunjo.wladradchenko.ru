// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami
import org.kde.ki18n

RowLayout {
    id: root
    required property int level
    signal edited(int volume)
    spacing: 8
    Kirigami.Icon {
        Layout.leftMargin: 10
        Layout.preferredWidth: 16
        Layout.preferredHeight: 16
        source: root.level === 0 ? "audio-volume-muted" :
                root.level < 66 ? "audio-volume-medium" : "audio-volume-high"
        color: percent.palette.text
        isMask: true
        HoverHandler { id: hover }
        ToolTip.visible: hover.hovered
        ToolTip.text: volume.Accessible.name
    }
    Slider {
        id: volume
        objectName: "monitorVolume"
        Layout.fillWidth: true
        Layout.minimumWidth: 60
        Accessible.name: KI18n.i18n("Audio volume")
        from: 0
        to: 100
        stepSize: 1
        Keys.onShortcutOverride: event => {
            if (event.key === Qt.Key_Left || event.key === Qt.Key_Right)
                event.accepted = true
        }
        value: root.level
        onMoved: {
            root.level = Math.round(value)
            root.edited(root.level)
        }
    }
    Label {
        id: percent
        Layout.preferredWidth: Math.max(44, implicitWidth)
        Layout.rightMargin: 10
        horizontalAlignment: Text.AlignRight
        text: KI18n.i18n("%1%", root.level)
    }
}
