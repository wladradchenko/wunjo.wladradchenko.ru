// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Pane {
    id: root
    required property var record
    required property var configure
    property int screenCount: Application.screens.length
    property int screenIndex: 0
    property bool fullScreen: true
    signal selectScreen(int index)
    onScreenIndexChanged: selectScreen(screenIndex)
    onScreenCountChanged: if (screenIndex >= screenCount) screenIndex = 0
    padding: 10
    background: Rectangle { color: root.palette.window }
    RowLayout {
        id: actions
        width: Math.min(implicitWidth, root.availableWidth)
        spacing: 6
        EditorComboBox {
            id: monitor
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            implicitContentWidthPolicy: ComboBox.WidestText
            Accessible.name: displayText
            visible: root.screenCount > 1
            enabled: root.fullScreen
            model: Array.from({length: root.screenCount}, (_, i) => KI18n.i18n("Monitor %1", i))
            currentIndex: root.screenIndex
            implicitWidth: Math.max(110, implicitContentWidth + leftPadding + rightPadding)
            implicitHeight: 34
            onActivated: index => root.screenIndex = index
        }
        SettingsActionButton {
            objectName: "record"
            text: root.record.text
            readonly property real captionWidth: leftPadding + icon.width + spacing + labelSize.advanceWidth + rightPadding
            readonly property real rowWidth: captionWidth + configureButton.implicitWidth + actions.spacing
                                             + (monitor.visible ? monitor.implicitWidth + actions.spacing : 0)
            display: root.availableWidth < rowWidth
                     ? AbstractButton.IconOnly : AbstractButton.TextBesideIcon
            Accessible.name: text
            ToolTip.visible: hovered && display === AbstractButton.IconOnly
            ToolTip.text: text
            TextMetrics { id: labelSize; text: root.record.text; font: root.font }
            icon.name: root.record.checked ? "media-playback-stop" : "media-record"
            checked: root.record.checked
            enabled: root.record.enabled
            onClicked: Qt.callLater(root.record.trigger)
        }
        SettingsIconButton {
            id: configureButton
            objectName: "configure"
            label: root.configure.text
            symbol: "configure"
            enabled: root.configure.enabled
            onClicked: Qt.callLater(root.configure.trigger)
        }
    }
}
