/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Window {
    id: root
    palette: EditorPalette {}

    required property string initialName
    required property int initialAudioTracks
    required property int initialVideoTracks
    readonly property alias sequenceName: nameField.text
    readonly property alias audioTracks: audioField.value
    readonly property alias videoTracks: videoField.value
    readonly property int fieldHeight: Math.max(34, Math.ceil(metrics.height) + 10)
    readonly property int formHeight: form.implicitHeight + 2 * form.anchors.margins
    property bool accepted: false

    title: KI18n.i18nc("@title:window", "Create New Sequence")
    flags: Qt.Dialog | Qt.WindowCloseButtonHint
    width: 330
    height: formHeight
    minimumWidth: 290
    minimumHeight: formHeight
    color: colors.window

    SystemPalette { id: colors }
    FontMetrics { id: metrics; font: nameField.font }

    onVisibleChanged: {
        if (visible) {
            nameField.forceActiveFocus(Qt.PopupFocusReason)
            nameField.selectAll()
        }
    }

    function submit() {
        accepted = true
        close()
    }

    Shortcut {
        sequence: StandardKey.Cancel
        onActivated: root.close()
    }

    component TrackField: NumberInput {
        Layout.fillWidth: true
        implicitHeight: root.fieldHeight
        from: 0
        to: 99
        editable: true
    }

    ColumnLayout {
        id: form
        anchors.fill: parent
        anchors.margins: 14
        spacing: 8

        Label { text: KI18n.i18n("Sequence Name") }
        TextField {
            id: nameField
            Layout.fillWidth: true
            implicitHeight: root.fieldHeight
            text: root.initialName
            leftPadding: 8
            selectByMouse: true
            Accessible.name: KI18n.i18n("Sequence Name")
            onAccepted: root.submit()
        }

        GridLayout {
            Layout.fillWidth: true
            columns: 2
            columnSpacing: 8
            rowSpacing: 5

            Label { text: KI18n.i18n("Video tracks") }
            TrackField {
                id: videoField
                value: root.initialVideoTracks
                Accessible.name: KI18n.i18n("Video tracks")
            }

            Label { text: KI18n.i18n("Audio tracks") }
            TrackField {
                id: audioField
                value: root.initialAudioTracks
                Accessible.name: KI18n.i18n("Audio tracks")
            }
        }

        Item { Layout.fillHeight: true }

        RowLayout {
            Layout.alignment: Qt.AlignRight
            spacing: 6

            Button {
                text: KI18n.i18n("Cancel")
                implicitHeight: root.fieldHeight
                onClicked: root.close()
            }
            Button {
                text: KI18n.i18n("Create")
                highlighted: true
                implicitHeight: root.fieldHeight
                onClicked: root.submit()
            }
        }
    }
}
