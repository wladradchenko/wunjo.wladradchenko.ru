// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18n("%1 parameters", initial.name)
    preferredWidth: 510
    onSubmitted: {
        const values = {}
        for (let i = 0; i < fields.count; ++i) {
            const row = fields.itemAt(i) as ParameterRow
            values[row.modelData.key] = row.value
        }
        backend.accept(values)
        close()
    }
    Label {
        Layout.fillWidth: true
        visible: text.length > 0
        text: root.initial.details
        textFormat: Text.PlainText
        wrapMode: Text.Wrap
    }
    component ParameterRow: RowLayout {
        id: row
        required property var backend
        required property real labelWidth
        required property var modelData
        readonly property string value: path.visible ? path.text : list.currentText
        property string input: ""
        Layout.fillWidth: true
        spacing: 10
        Label {
            id: caption
            Layout.preferredWidth: row.labelWidth
            text: row.modelData.name
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
        }
        JobPathField {
            id: path
            objectName: row.modelData.key
            backend: row.backend
            label: caption.text
            visible: row.modelData.type === "file"
            text: row.input
            onEdited: value => row.input = value
        }
        EditorComboBox {
            id: list
            objectName: row.modelData.key + "List"
            Layout.fillWidth: true
            Layout.minimumWidth: 90
            Accessible.name: caption.text
            implicitHeight: 32
            visible: !path.visible && row.modelData.type !== "frame"
            model: row.modelData.choices
        }
        Label {
            Layout.fillWidth: true
            visible: row.modelData.type === "frame"
            text: KI18n.i18n("Current clip frame")
        }
    }
    Repeater {
        id: fields
        model: root.initial.fields
        delegate: ParameterRow {
            backend: root.backend
            labelWidth: Math.min(root.width * 0.33, 150)
        }
    }
}
