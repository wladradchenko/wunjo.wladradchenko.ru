// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

SettingsScrollView {
    id: root
    required property var backend
    readonly property var report: backend.report
    readonly property var swatches: ["#619dd1", "#ebaa55", "#56b293", "#aa88cf", "#dc7878"]
    signal confirm(string title, string message, var action)
    property string message
    leftPadding: 16
    topPadding: 16

    function requestRemoval(index) {
        const prompt = backend.confirmation(index)
        if (!prompt) {
            message = KI18n.i18n("No cache files found.")
            backend.refresh()
            return
        }
        confirm(KI18n.i18n("Delete cache data"), prompt, () => message = backend.clear(index))
    }

    RowLayout {
        Layout.fillWidth: true
        Label { font.weight: Font.DemiBold; text: KI18n.i18n("Project total cache data:") }
        Label { Layout.fillWidth: true; text: root.report.size }
        SettingsIconButton { symbol: "view-refresh"; label: KI18n.i18n("Refresh"); onClicked: root.backend.refresh() }
        SettingsIconButton {
            symbol: "edit-delete"
            label: KI18n.i18n("Delete all project cache data")
            enabled: root.report.bytes > 0
            onClicked: root.requestRemoval(5)
        }
    }
    Rectangle {
        id: bar
        Layout.fillWidth: true
        implicitHeight: 14
        color: root.palette.base
        Row {
            Repeater {
                model: root.report.rows
                delegate: Rectangle {
                    required property int index
                    required property var modelData
                    height: bar.height
                    width: root.report.bytes ? bar.width * modelData.bytes / root.report.bytes : 0
                    color: root.swatches[index]
                }
            }
        }
    }
    Repeater {
        model: root.report.rows
        delegate: RowLayout {
            id: row
            required property int index
            required property var modelData
            Layout.fillWidth: true
            spacing: 10
            Rectangle { implicitWidth: 12; implicitHeight: 12; radius: 3; color: root.swatches[row.index] }
            Label { Layout.fillWidth: true; text: row.modelData.name }
            Label { text: row.modelData.size }
            SettingsIconButton {
                opacity: row.index === 4 ? 0 : 1
                enabled: row.index !== 4 && row.modelData.bytes > 0
                symbol: "edit-delete"
                label: KI18n.i18n("Delete") + " " + row.modelData.name
                onClicked: root.requestRemoval(row.index)
            }
        }
    }
    RowLayout {
        Layout.fillWidth: true
        Label {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            text: root.report.path
            color: root.palette.link
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
            font.underline: hover.hovered
            HoverHandler { id: hover; cursorShape: Qt.PointingHandCursor }
            TapHandler { onTapped: root.backend.openFolder() }
        }
        SettingsIconButton { symbol: "folder-open"; label: KI18n.i18n("Open folder"); onClicked: root.backend.openFolder() }
    }
    SettingsNotice { visible: !!text; warning: true; text: root.message }
}
