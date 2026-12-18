// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls

EditorPopup {
    id: root
    required property var controller
    popupType: Popup.Window
    width: 270
    height: 220
    margins: 6
    padding: 6
    focus: true
    function showAt(position: point) {
        x = position.x
        y = position.y
        open()
    }
    contentItem: StackSlot {
        id: slot
        objectName: "favoriteEffectsSlot"
        controller: root.controller
    }
    onOpened: slot.editor?.forceActiveFocus()
    Connections {
        target: root.controller
        function onActivateAsset() { root.close() }
    }
}
