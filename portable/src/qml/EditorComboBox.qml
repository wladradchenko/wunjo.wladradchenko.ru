// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls

ComboBox {
    id: field

    ToolTip.visible: hovered && !popup.visible && captionMetrics.width > availableWidth - indicator.width - spacing
    ToolTip.delay: 500
    ToolTip.text: displayText
    TextMetrics { id: captionMetrics; font: field.font; text: field.displayText }

    // Basic's default delegate pairs highlightedText with the light background.
    delegate: SettingsListItem {
        id: entry
        required property int index
        width: ListView.view.width
        implicitHeight: Math.max(34, implicitContentHeight + verticalPadding * 2)
        text: field.textAt(index)
        contentItem: Label {
            text: entry.text
            font: entry.font
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
            verticalAlignment: Text.AlignVCenter
            color: entry.highlighted ? field.palette.highlightedText : field.palette.text
        }
        font.weight: field.currentIndex === index ? Font.DemiBold : Font.Normal
        highlighted: field.highlightedIndex === index
        hoverEnabled: field.hoverEnabled
        palette: field.palette
    }
}
