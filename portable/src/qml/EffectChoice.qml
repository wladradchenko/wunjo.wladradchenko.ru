// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

EditorComboBox {
    id: choice
    implicitHeight: 27
    Layout.fillWidth: true
    Layout.minimumWidth: 30
    popup: EditorPopup {
        y: choice.height
        width: Math.max(160, choice.width)
        implicitHeight: Math.min(options.contentHeight + verticalPadding * 2, 300)
        padding: 3
        // Keep the mouse grab and the delegates in the same window as the combo.
        // A separate popup window can close on press before a row activates.
        popupType: Popup.Item
        margins: 4
        contentItem: ListView {
            id: options
            clip: true
            model: choice.popup.visible ? choice.delegateModel : null
            currentIndex: choice.highlightedIndex
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar { width: 9 }
        }
    }
    delegate: SettingsListItem {
        required property int index
        width: choice.popup.availableWidth - 10
        height: 30
        text: choice.textAt(index)
        highlighted: choice.highlightedIndex === index
    }
    wheelEnabled: false
}
