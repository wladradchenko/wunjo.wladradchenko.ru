/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

EditorComboBox {
    id: field
    textRole: "name"
    valueRole: "id"
    enabled: count > 0
    displayText: ""
    Accessible.description: currentText

    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: field.mirrored ? 28 : 9
        anchors.rightMargin: field.mirrored ? 9 : 28
        spacing: 8
        Rectangle {
            visible: field.currentIndex >= 0 && field.currentValue !== -1
            color: field.currentIndex >= 0 ? field.model[field.currentIndex].color : "transparent"
            Layout.preferredWidth: 10
            Layout.preferredHeight: 10
            radius: 2
        }
        Label {
            Layout.fillWidth: true
            text: field.count > 0 ? field.currentText : KI18n.i18n("Nothing to select")
            textFormat: Text.PlainText
            elide: Text.ElideRight
        }
    }
    delegate: ItemDelegate {
        id: entry
        required property var modelData
        required property int index
        width: field.width
        text: modelData.name
        highlighted: field.highlightedIndex === index
        contentItem: RowLayout {
            spacing: 8
            Rectangle {
                visible: entry.modelData.id !== -1
                color: entry.modelData.color
                Layout.preferredWidth: 10
                Layout.preferredHeight: 10
                radius: 2
            }
            Label {
                Layout.fillWidth: true
                text: entry.text
                textFormat: Text.PlainText
                elide: Text.ElideRight
            }
        }
    }
}
