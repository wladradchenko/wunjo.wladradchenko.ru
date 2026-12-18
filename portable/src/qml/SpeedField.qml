// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import org.kde.ki18n

// Six decimal places over the remap range overflow a scaled integer SpinBox.
SettingsField {
    id: field
    required property real speed
    readonly property var numberLocale: Qt.locale()
    signal edited(real number)
    inputMethodHints: Qt.ImhFormattedNumbersOnly
    rightPadding: 40
    validator: DoubleValidator {
        notation: DoubleValidator.StandardNotation
        decimals: 6
        locale: field.numberLocale.name
    }

    function refresh() {
        const value = Number(speed.toFixed(6))
        text = value.toLocaleString(numberLocale, "f", (value.toFixed(6).replace(/0+$/, "").split(".")[1] || "").length)
    }

    function commit() {
        if (acceptableInput) {
            const value = Number.fromLocaleString(numberLocale, text)
            if (Number.isFinite(value) && value !== speed)
                edited(value)
        }
        refresh()
    }

    Component.onCompleted: refresh()
    onSpeedChanged: refresh()
    onEditingFinished: commit()
    Keys.onUpPressed: edited(speed + 1)
    Keys.onDownPressed: edited(speed - 1)
    Label {
        anchors.verticalCenter: parent.verticalCenter
        anchors.right: steps.left
        anchors.rightMargin: 4
        text: "%"
    }
    Column {
        id: steps
        anchors.right: parent.right
        anchors.rightMargin: 3
        anchors.verticalCenter: parent.verticalCenter
        Repeater {
            model: ["go-up", "go-down"]
            SettingsIconButton {
                required property int index
                required property string modelData
                width: 20
                height: 14
                symbolSize: 12
                autoRepeat: true
                focusPolicy: Qt.NoFocus
                symbol: modelData
                label: index ? KI18n.i18n("Decrease speed") : KI18n.i18n("Increase speed")
                onClicked: field.edited(field.speed + (index ? -1 : 1))
            }
        }
    }
}
