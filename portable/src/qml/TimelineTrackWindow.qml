// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

ClipJobWindow {
    id: root
    readonly property bool deleting: initial.deleting
    readonly property var reference: initial.tracks.find(t => t.id === initial.reference)
    property int kind: reference?.audio ? 1 : 0
    property int count: 1
    readonly property bool audio: kind === 1 || kind === 3
    property var selected: initial.tracks.filter(t => t.id === initial.active)
    readonly property int clips: selected.reduce((sum, t) => sum + t.clips, 0)
    title: deleting ? KI18n.i18n("Delete Track(s)") : KI18n.i18n("Add Track")
    preferredWidth: deleting ? 450 : 540
    canSubmit: !deleting || (selected.length > 0 && selected.length < initial.tracks.length)
    onSubmitted: {
        if (deleting) {
            backend.accept({ids: selected.map(t => t.id).reverse()})
        } else {
            const track = target.model[target.currentIndex]
            backend.accept({count, kind, audio, under: side.currentIndex === 1, name: count === 1 ? nameField.text : "",
                            trackId: track?.id ?? -1, position: track?.position ?? -1})
        }
        close()
    }

    GridLayout {
        visible: !root.deleting
        Layout.fillWidth: true
        columns: 4
        rowSpacing: 8
        columnSpacing: 8
        Label { text: KI18n.i18n("Insert:") }
        SettingsSpinBox {
            objectName: "trackCount"
            Layout.preferredHeight: 32
            from: 1
            to: 99
            number: root.count
            Layout.preferredWidth: 76
            onNumberEdited: n => root.count = n
        }
        EditorComboBox {
            id: side
            model: [KI18n.i18n("Above"), KI18n.i18n("Under")]
            currentIndex: root.reference?.audio ? 1 : 0
            implicitHeight: 32
            Layout.preferredWidth: Math.max(88, implicitContentWidth + 36)
        }
        EditorComboBox {
            id: target
            objectName: "targetTrack"
            model: root.initial.tracks.filter(t => t.audio === root.audio)
            enabled: count > 0
            textRole: "name"
            currentIndex: count ? Math.max(0, model.findIndex(t => t.id === root.initial.reference)) : -1
            implicitHeight: 32
            Layout.fillWidth: true
            Layout.minimumWidth: 74
            contentItem: TextInput {
                readOnly: true
                color: target.palette.buttonText
                clip: true
                leftPadding: 25
                rightPadding: 4
                text: target.displayText
                verticalAlignment: Text.AlignVCenter
            }
            Kirigami.Icon {
                anchors.left: parent.left
                anchors.leftMargin: 8
                anchors.verticalCenter: parent.verticalCenter
                width: 16
                height: 16
                isMask: true
                source: root.audio ? "audio-volume-high" : "wunjo-show-video"
            }
        }
        Flow {
            Layout.columnSpan: 4
            Layout.fillWidth: true
            spacing: 8
            Repeater {
                model: [KI18n.i18n("Video track"), KI18n.i18n("Audio track"), KI18n.i18n("AV track"), KI18n.i18n("Audio record track")]
                RadioButton {
                    required property int index
                    required property string modelData
                    text: modelData
                    checked: root.kind === index
                    onClicked: root.kind = index
                }
            }
        }
        Label { text: KI18n.i18n("Track name:") }
        SettingsField { id: nameField; Layout.columnSpan: 3; enabled: root.count === 1 }
    }
    Label { visible: root.deleting; text: KI18n.i18n("Select tracks to be deleted :") }
    Rectangle {
        Layout.fillWidth: true
        Layout.fillHeight: true
        implicitHeight: Math.min(258, list.contentHeight + 12)
        radius: 4
        color: root.palette.base
        border.color: root.palette.mid
        visible: root.deleting
        ListView {
            id: list
            anchors.fill: parent
            anchors.margins: 6
            clip: true
            model: root.deleting ? root.initial.tracks : []
            ScrollBar.vertical: ScrollBar { id: scroll }
            delegate: CheckBox {
                required property var modelData
                width: list.width - (scroll.visible ? scroll.width + 4 : 0)
                height: 32
                text: modelData.name
                id: trackCheck
                contentItem: RowLayout {
                    spacing: 6
                    Item { Layout.preferredWidth: trackCheck.indicator.width + 3 }
                    Kirigami.Icon {
                        Layout.preferredWidth: 16
                        Layout.preferredHeight: 16
                        source: trackCheck.modelData.audio ? "audio-volume-high" : "wunjo-show-video"
                        isMask: true
                    }
                    Label {
                        Layout.fillWidth: true
                        text: trackCheck.text
                        elide: Text.ElideRight
                    }
                }
                checked: root.selected.some(t => t.id === modelData.id)
                onToggled: {
                    const ids = new Set(root.selected.map(t => t.id))
                    if (checked) ids.add(modelData.id)
                    else ids.delete(modelData.id)
                    root.selected = root.initial.tracks.filter(t => ids.has(t.id))
                }
            }
        }
    }
    SettingsNotice {
        visible: root.deleting && root.clips > 0
        showIcon: false
        warning: true
        text: KI18n.i18np("Warning: %1 clip will be deleted.", "Warning: %1 clips will be deleted.", root.clips)
    }
}
