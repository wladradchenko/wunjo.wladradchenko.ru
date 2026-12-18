// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ApplicationWindow {
    id: window
    palette: EditorPalette {}
    required property var backend
    readonly property var initial: backend.initial
    default property alias fields: body.data
    property bool canSubmit: true
    property bool singleAction: false
    property string submitText: KI18n.i18n("OK")
    property string cancelText: KI18n.i18n("Cancel")
    property int preferredWidth: 540
    property int extraHeight: 0
    signal submitted()
    modality: Qt.ApplicationModal
    color: palette.window
    minimumWidth: Math.max(410, buttons.implicitWidth + 32)
    width: Math.max(preferredWidth, minimumWidth)
    minimumHeight: Math.min(520, layout.implicitHeight + 32)
    height: Math.min(Screen.desktopAvailableHeight, layout.implicitHeight + 32 + extraHeight)

    function submit() {
        if (canSubmit) {
            submitButton.forceActiveFocus()
            submitted()
        }
    }

    contentData: ColumnLayout {
        id: layout
        anchors.fill: parent
        anchors.margins: 16
        spacing: 16
        focus: true
        Keys.onEscapePressed: window.close()
        Keys.onReturnPressed: if (window.activeFocusItem === cancelButton) window.close(); else window.submit()
        Keys.onEnterPressed: if (window.activeFocusItem === cancelButton) window.close(); else window.submit()
        ColumnLayout {
            id: body
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 8
        }
        RowLayout {
            id: buttons
            Layout.alignment: Qt.AlignRight
            spacing: 6
            SettingsActionButton {
                id: submitButton
                objectName: "submit"
                highlighted: true
                text: window.submitText
                enabled: window.canSubmit
                onClicked: window.submit()
            }
            SettingsActionButton {
                id: cancelButton
                objectName: "cancel"
                text: window.cancelText
                visible: !window.singleAction
                onClicked: window.close()
            }
        }
    }
}
