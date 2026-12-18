// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import org.kde.ki18n
import org.kde.kirigami as Kirigami
import online.wunjo.make as Wunjo

Wunjo.SettingsIconButton {
    id: button
    property var host
    required property var backend
    property bool saveEffect: true
    symbol: "adjustlevels"
    label: KI18n.i18n("Presets")
    onClicked: {
        backend.refreshPresets()
        presets.popup(0, height)
    }

    // Use the same leading column for action icons and the current preset.
    component PresetItem: MenuItem {
        id: entry
        horizontalPadding: 10
        verticalPadding: 6
        spacing: 8
        indicator: Item {}
        contentItem: Label {
            id: caption
            text: entry.text
            textFormat: Text.PlainText
            font: entry.font
            leftPadding: icon.width + entry.spacing
            verticalAlignment: Text.AlignVCenter
            horizontalAlignment: Text.AlignLeft
            color: entry.highlighted ? entry.palette.highlightedText : entry.palette.active.text
            opacity: entry.enabled ? 1 : 0.58
            Kirigami.Icon {
                id: icon
                anchors.left: parent.left
                anchors.verticalCenter: parent.verticalCenter
                width: 16
                height: 16
                source: entry.checked ? "dialog-ok" : entry.icon.name
                color: caption.color
                isMask: true
            }
        }
    }

    EditorMenu {
        id: presets
        popupType: Popup.Window
        PresetItem {
            text: KI18n.i18n("Reset Effect")
            icon.name: "view-refresh"
            onTriggered: button.backend.resetValues()
        }
        PresetItem {
            text: KI18n.i18n("Save preset…")
            icon.name: "document-save-as-template"
            onTriggered: Qt.callLater(() => button.backend?.slotSavePreset(""))
        }
        PresetItem {
            text: KI18n.i18n("Update current preset")
            enabled: !!button.backend?.currentPreset
            icon.name: "document-save-as-template"
            onTriggered: button.backend.slotSavePreset(button.backend.currentPreset)
        }
        PresetItem {
            text: KI18n.i18n("Delete preset")
            enabled: !!button.backend?.currentPreset
            icon.name: "edit-delete"
            onTriggered: button.backend.slotDeletePreset(button.backend.currentPreset)
        }
        MenuSeparator { visible: presetsList.count > 0 }
        Instantiator {
            id: presetsList
            model: button.backend?.presets ?? []
            delegate: PresetItem {
                required property string modelData
                text: modelData
                checkable: true
                checked: button.backend?.currentPreset === modelData
                onTriggered: button.backend.slotLoadPreset(modelData)
            }
            onObjectAdded: (index, object) => presets.insertItem(5 + index, object)
            onObjectRemoved: (index, object) => presets.removeItem(object)
        }
        MenuSeparator { visible: button.saveEffect }
        PresetItem {
            visible: button.saveEffect
            text: KI18n.i18n("Save effect")
            icon.name: "document-save"
            onTriggered: Qt.callLater(() => button.backend?.saveEffect())
        }
    }
}
