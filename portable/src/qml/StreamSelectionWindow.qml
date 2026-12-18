// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18n("Multi Stream Clip")
    submitText: KI18n.i18n("Import selected clips")
    property int checkedCount: initial.streams.length
    canSubmit: checkedCount > 0
    onSubmitted: {
        const choices = []
        for (let i = 0; i < rows.count; ++i) {
            const row = rows.itemAt(i) as StreamRow
            if (row && row.selected) choices.push({video: row.modelData.stream, audio: row.audioStream})
        }
        backend.accept({choices})
        close()
    }

    component StreamRow: RowLayout {
        id: row
        required property var modelData
        readonly property alias selected: video.checked
        readonly property int audioStream: audio.visible ? audio.currentIndex : -1
        required property var audioOptions
        signal selectionChanged(bool selected)
        Image {
            source: row.modelData.preview
            Layout.preferredWidth: 100
            Layout.preferredHeight: 60
            fillMode: Image.PreserveAspectFit
        }
        ColumnLayout {
            Layout.fillWidth: true
            CheckBox {
                id: video
                text: row.modelData.name
                checked: true
                onToggled: row.selectionChanged(checked)
            }
            EditorComboBox {
                id: audio
                Layout.fillWidth: true
                enabled: video.checked
                visible: count > 1
                model: row.audioOptions
                currentIndex: Math.min(row.modelData.stream, count - 1)
            }
        }
    }

    Shortcut { sequence: "Ctrl+Return"; onActivated: root.submit() }
    Label {
        text: KI18n.i18n("Additional streams for clip\n %1", root.initial.clip)
        textFormat: Text.PlainText
        Layout.fillWidth: true
        wrapMode: Text.Wrap
    }
    ScrollView {
        id: scroll
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.preferredHeight: Math.min(320, content.implicitHeight)
        clip: true
        contentWidth: availableWidth
        Column {
            id: content
            width: scroll.availableWidth - 16
            spacing: 8
            Repeater {
                id: rows
                model: root.initial.streams
                delegate: StreamRow {
                    width: content.width
                    audioOptions: root.initial.audio
                    onSelectionChanged: selected => root.checkedCount += selected ? 1 : -1
                }
            }
        }
    }
}
