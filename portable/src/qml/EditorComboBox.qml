// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.ComboBox {
    id: field

    // Basic's default delegate pairs highlightedText with the light background.
    delegate: SettingsListItem {
        required property int index
        required property var model
        width: ListView.view.width
        implicitHeight: Math.max(34, implicitContentHeight + verticalPadding * 2)
        text: model[field.textRole]
        font.weight: field.currentIndex === index ? Font.DemiBold : Font.Normal
        highlighted: field.highlightedIndex === index
        hoverEnabled: field.hoverEnabled
        palette: field.palette
    }
}
