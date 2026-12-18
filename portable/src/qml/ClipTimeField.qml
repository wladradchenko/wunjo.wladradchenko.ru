// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls

MarkerTimecodeField {
    id: field
    property bool relativeEditing: false
    implicitHeight: 32
    Keys.onShortcutOverride: event => {
        if (relativeEditing && (event.key === Qt.Key_Plus || event.key === Qt.Key_Minus))
            event.accepted = true
    }
    Keys.onPressed: event => {
        if (relativeEditing && !readOnly && (event.key === Qt.Key_Plus || event.key === Qt.Key_Minus)) {
            event.accepted = true
            relative.text = event.key === Qt.Key_Plus ? "+" : "-"
            shift.open()
            relative.forceActiveFocus()
            relative.cursorPosition = 1
        }
    }
    EditorPopup {
        id: shift
        popupType: Popup.Window
        focus: true
        padding: 4
        y: field.height
        onOpened: {
            relative.forceActiveFocus()
            relative.cursorPosition = relative.length
        }
        SettingsField {
            id: relative
            width: field.width - 8
            validator: RegularExpressionValidator { regularExpression: /[+-][0-9]{1,9}/ }
            onAccepted: {
                field.adjust(field.frame + Number(text))
                shift.close()
            }
        }
    }
    leftPadding: 8
    horizontalAlignment: TextInput.AlignLeft
    inputMask: backend?.inputMask ?? ""
    // Project timecode uses a comma for drop-frame rates.
    validator: RegularExpressionValidator {
        regularExpression: field.backend?.frameDisplay ? /[0-9]{1,10}/ : /[0-9]{2}:[0-5][0-9]:[0-5][0-9][:,][0-9]{2,3}/
    }
}
