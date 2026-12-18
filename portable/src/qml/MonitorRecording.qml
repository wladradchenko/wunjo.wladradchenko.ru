// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Pane {
    id: root
    required property var preview
    required property var switchAction
    required property var devices
    required property int audioIndex
    required property int device
    required property int volume
    signal videoEdited(int index)
    signal audioEdited(string name)
    signal volumeEdited(int level)
    signal configure()
    readonly property bool compact: width < 540
    implicitHeight: compact ? 74 : 38
    padding: 3
    background: Rectangle { color: root.palette.window }
    contentItem: Flickable {
        id: viewport
        clip: true
        contentWidth: controls.width
        contentHeight: height
        GridLayout {
            id: controls
            columns: root.compact ? 1 : 2
            columnSpacing: 4
            rowSpacing: 4
            width: Math.max(Layout.minimumWidth, viewport.width)
            height: viewport.height
            RowLayout {
                Layout.fillWidth: true
                spacing: root.compact ? 1 : 4
                SettingsIconButton {
                    symbol: "media-playback-start"
                    label: root.preview.text
                    enabled: root.preview.enabled
                    checked: root.preview.checked
                    onClicked: Qt.callLater(root.preview.trigger)
                }
                CheckBox { text: KI18n.i18n("Video") }
                CheckBox { text: KI18n.i18n("Audio") }
                EditorComboBox {
                    popup.popupType: Popup.Window
                    model: root.devices
                    Layout.fillWidth: true
                    Layout.minimumWidth: 74
                    implicitHeight: 32
                    enabled: count > 0
                    currentIndex: root.audioIndex
                    onActivated: root.audioEdited(currentText)
                }
                SettingsIconButton {
                    symbol: root.volume ? "audio-volume-medium" : "audio-volume-muted"
                    label: KI18n.i18n("Audio Capture Volume")
                    onClicked: volumePopup.open()
                    EditorPopup {
                        id: volumePopup
                        popupType: Popup.Window
                        y: -implicitHeight
                        ScopeSlider {
                            orientation: Qt.Vertical
                            from: 0
                            to: 100
                            stepSize: 1
                            value: root.volume
                            onMoved: {
                                root.volume = value
                                root.volumeEdited(value)
                            }
                        }
                    }
                }
            }
            RowLayout {
                Layout.fillWidth: true
                spacing: root.compact ? 1 : 4
                EditorComboBox {
                    popup.popupType: Popup.Window
                    Layout.fillWidth: root.compact
                    model: [KI18n.i18n("Webcam"), KI18n.i18n("Screen Grab")]
                    currentIndex: root.device
                    implicitHeight: 32
                    onActivated: index => root.videoEdited(index)
                }
                SettingsIconButton { symbol: "configure"; label: KI18n.i18n("Configure Recording"); onClicked: root.configure() }
                SettingsIconButton { symbol: "list-add"; label: root.switchAction.text; onClicked: Qt.callLater(root.switchAction.trigger) }
            }
        }
    }
}
