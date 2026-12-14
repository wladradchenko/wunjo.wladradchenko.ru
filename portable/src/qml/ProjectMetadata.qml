// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

SettingsScrollView {
    id: root
    required property var backend
    property string error
    leftPadding: 16
    ListModel { id: fields }
    Component.onCompleted: {
        for (const field of backend.fields)
            fields.append(field)
    }

    function add() {
        const name = newName.text.trim().replace(/\s+/g, " ")
        if (!name)
            return
        const key = "meta.attr." + name + ".markup"
        for (let i = 0; i < fields.count; ++i) {
            if (fields.get(i).key === key) {
                error = KI18n.i18n("This field already exists.")
                return
            }
        }
        fields.append({key: key, label: name, value: ""})
        newName.clear()
        error = ""
        rows.itemAt(fields.count - 1)?.forceActiveFocus()
    }
    Repeater {
        id: rows
        model: fields
        delegate: RowLayout {
            id: row
            required property int index
            required property string key
            required property string label
            required property string value
            Layout.fillWidth: true
            spacing: 8
            onActiveFocusChanged: if (activeFocus) input.forceActiveFocus()
            Label {
                Layout.preferredWidth: 156
                text: row.label
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
            }
            SettingsField {
                id: input
                text: row.value
                Accessible.name: row.label
                onTextEdited: root.backend.setMetadata(row.key, text)
            }
            SettingsIconButton {
                symbol: "edit-delete"
                label: KI18n.i18n("Delete") + " " + row.label
                onClicked: {
                    root.backend.setMetadata(row.key, "")
                    fields.remove(row.index)
                    root.error = ""
                }
            }
        }
    }
    RowLayout {
        Layout.fillWidth: true
        SettingsField {
            id: newName
            Layout.maximumWidth: 260
            placeholderText: KI18n.i18n("Metadata field name")
            onAccepted: root.add()
            onTextEdited: root.error = ""
        }
        SettingsActionButton {
            text: KI18n.i18n("Add field")
            icon.name: "list-add"
            enabled: newName.text.trim().length > 0
            onClicked: root.add()
        }
    }
    SettingsNotice { text: root.error; warning: true; visible: !!text }
}
