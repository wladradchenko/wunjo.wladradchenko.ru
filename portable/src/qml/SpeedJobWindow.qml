// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18nc("@title:window", "Clip Speed")
    submitText: KI18n.i18n("Save")
    readonly property real speed: Number.fromLocaleString(Qt.locale(), percent.text)
    canSubmit: percent.acceptableInput && speed !== 0 && path.text.trim().length > 0
    onSubmitted: {
        backend.accept({speed, pitch: pitch.checked, path: path.text.trim()})
        close()
    }
    Label { text: path.label }
    JobPathField {
        id: path
        label: folder ? KI18n.i18n("Destination Folder") : KI18n.i18n("Destination File")
        text: root.initial.path
        backend: root.backend
        folder: root.initial.multiple
        save: !folder
        onEdited: value => text = value
    }
    RowLayout {
        Layout.fillWidth: true
        Label { id: label; text: KI18n.i18n("Percentage") }
        SettingsField {
            id: percent
            objectName: "percent"
            Accessible.name: label.text
            Layout.fillWidth: false
            Layout.preferredWidth: 114
            text: "100"
            validator: DoubleValidator { bottom: -100000; top: 100000; decimals: 2; notation: DoubleValidator.StandardNotation }
            onAccepted: root.submit()
        }
        Label { text: "%" }
        Item { Layout.fillWidth: true }
        SettingsIconButton {
            label: KI18n.i18n("Configure Clip Jobs")
            symbol: "configure"
            onClicked: root.backend.configureRequested()
        }
    }
    CheckBox { id: pitch; text: KI18n.i18n("Pitch compensation"); checked: true }
    onVisibleChanged: if (visible) {
        percent.forceActiveFocus()
        percent.selectAll()
    }
}
