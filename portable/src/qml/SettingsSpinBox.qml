// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls

SpinBox {
    id: control
    required property int number
    property int decimals: 0
    readonly property int factor: Math.pow(10, decimals)
    function parse(input, locale) { return Math.round(Number.fromLocaleString(locale, input) * factor) }
    textFromValue: (value, locale) => (value / factor).toLocaleString(locale, "f", decimals)
    valueFromText: (text, locale) => parse(text, locale)
    signal numberEdited(int newValue)
    editable: true
    onValueModified: numberEdited(value)
    Binding on value {
        when: !control.activeFocus
        value: control.number
        restoreMode: Binding.RestoreNone
    }

    // The desktop style assigns value on each keystroke, breaking the binding
    // to the draft. Let SpinBox handle editing so Restore Defaults stays live.
    contentItem: TextInput {
        text: control.displayText
        font: control.font
        color: control.palette.text
        selectionColor: control.palette.highlight
        selectedTextColor: control.palette.highlightedText
        verticalAlignment: Text.AlignVCenter
        validator: control.validator
        selectByMouse: true
        inputMethodHints: control.inputMethodHints
        Accessible.name: control.Accessible.name
        Accessible.description: control.Accessible.description
        onTextEdited: if (acceptableInput) control.numberEdited(control.parse(text, control.locale))
    }
}
