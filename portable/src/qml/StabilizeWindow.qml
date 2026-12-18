// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Templates as T
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    title: KI18n.i18nc("@title:window", "Stabilize Clip")
    modality: Qt.ApplicationModal
    width: Math.max(500, minimumWidth)
    minimumWidth: Math.max(400, actions.implicitWidth + 32)
    minimumHeight: 306
    height: Math.min(Screen.desktopAvailableHeight, Math.max(minimumHeight, content.implicitHeight + 32))
    color: palette.window

    function confirm() {
        // Commit the field being edited before reading the filter parameters.
        confirmButton.forceActiveFocus()
        backend.command("accept", null)
        close()
    }

    onActiveFocusItemChanged: {
        const item = activeFocusItem
        if (!item || !editorArea?.activeFocus || viewport.contentHeight <= viewport.height)
            return
        const y = item.mapToItem(parameters, 0, 0).y
        const margin = 4
        if (y - margin < viewport.contentY)
            viewport.contentY = Math.max(0, y - margin)
        else if (y + item.height + margin > viewport.contentY + viewport.height)
            viewport.contentY = Math.min(viewport.contentHeight, y + item.height + margin) - viewport.height
    }

    ColumnLayout {
        id: content
        focus: true
        anchors.fill: parent
        anchors.margins: 16
        spacing: 10
        Label { text: KI18n.i18n("Options") }
        FocusScope {
            id: editorArea
            Layout.fillWidth: true
            Layout.fillHeight: true
            implicitHeight: parameters.implicitHeight
            Flickable {
                id: viewport
                objectName: "stabilizeViewport"
                anchors.fill: parent
                anchors.rightMargin: scroll.visible ? scroll.width + 5 : 0
                contentWidth: width
                contentHeight: parameters.implicitHeight
                boundsBehavior: Flickable.StopAtBounds
                flickableDirection: Flickable.VerticalFlick
                clip: true
                Wunjo.StackSlot {
                    id: parameters
                    width: viewport.width
                    controller: root.backend
                }
                ScrollBar.vertical: ScrollBar {
                    id: scroll
                    objectName: "stabilizeScroll"
                    parent: viewport.parent
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    anchors.right: parent.right
                    policy: ScrollBar.AsNeeded
                }
            }
        }

        RowLayout {
            id: actions
            Layout.fillWidth: true
            spacing: 6
            Wunjo.EffectPresetButton {
                objectName: "stabilizePresets"
                backend: root.backend
                saveEffect: false
            }
            Wunjo.SettingsIconButton {
                objectName: "stabilizeConfigure"
                symbol: "configure"
                label: KI18n.i18n("Configure Clip Jobs…")
                onClicked: root.backend.command("configure", null)
            }
            Item { Layout.fillWidth: true }
            Wunjo.SettingsActionButton {
                id: confirmButton
                objectName: "stabilizeConfirm"
                text: KI18n.i18n("OK")
                onClicked: root.confirm()
            }
            Wunjo.SettingsActionButton {
                objectName: "stabilizeAbort"
                text: KI18n.i18n("Abort")
                onClicked: root.close()
            }
        }

        function submitFromKeyboard() {
            const button = root.activeFocusItem as T.AbstractButton
            if (button?.parent === actions)
                button.click()
            else
                root.confirm()
        }
        Keys.onEscapePressed: root.close()
        Keys.onReturnPressed: submitFromKeyboard()
        Keys.onEnterPressed: submitFromKeyboard()
    }
}
