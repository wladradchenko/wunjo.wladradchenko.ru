// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

import online.wunjo.make as Wunjo

Pane {
    id: root
    // A host can connect its audioSamplesSignal directly to graph.receiveAudio.
    readonly property alias graph: plot
    readonly property bool compact: width < 420
    implicitWidth: 340
    implicitHeight: 260
    padding: 10
    topPadding: 5
    background: Rectangle { color: root.palette.window }

    contentItem: ColumnLayout {
        spacing: 8
        RowLayout {
            spacing: 5
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: implicitWidth
                text: root.compact ? KI18n.i18n("FFT %1", plot.fftSize || "–")
                                   : KI18n.i18n("True FFT size: %1", plot.fftSize || "–")
                elide: Text.ElideRight
                ToolTip.visible: hint.hovered
                ToolTip.text: KI18n.i18n("The maximum window size is limited by the number of samples per frame.")
                HoverHandler { id: hint }
            }
            EditorComboBox {
                objectName: "windowFunction"
                Layout.preferredWidth: root.compact ? 154 : 184
                Layout.minimumWidth: 80
                implicitHeight: 30
                leftPadding: 8
                Accessible.name: KI18n.i18n("Window function")
                model: [KI18n.i18n("Rectangular window"), KI18n.i18n("Triangular window"), KI18n.i18n("Hamming window")]
                currentIndex: plot.windowFunction
                onActivated: plot.windowFunction = currentIndex
                ToolTip.visible: hovered
                ToolTip.delay: 500
                ToolTip.text: KI18n.i18n("A rectangular window gives a narrow peak for steady signals but causes more smearing.")
            }
            EditorComboBox {
                objectName: "windowSize"
                Layout.preferredWidth: root.compact ? 66 : 74
                implicitHeight: 30
                leftPadding: 8
                Accessible.name: KI18n.i18n("FFT window size")
                model: [256, 512, 1024, 2048]
                currentIndex: plot.windowIndex
                onActivated: plot.windowIndex = currentIndex
                ToolTip.visible: hovered
                ToolTip.delay: 500
                ToolTip.text: KI18n.i18n("A bigger window improves the accuracy at the cost of computational power.")
            }
            SettingsIconButton {
                objectName: "scopeSettings"
                symbol: "application-menu"
                label: KI18n.i18n("Settings")
                onClicked: settings.open()
            }
        }

        Wunjo.Spectrogram {
            id: plot
            objectName: "spectrogram"
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.leftMargin: 47
            Layout.rightMargin: 38
            Layout.bottomMargin: 23
            // Space major ticks at least 44 pixels apart, rounded up to whole kHz.
            readonly property int step: Math.max(1, Math.ceil(maximumFrequency / 1000 * 44 / Math.max(1, width))) * 1000
            readonly property bool tracking: trackMouse && mouse.containsMouse && !settings.visible
            readonly property real cursorX: Math.round(Math.max(0, Math.min(width - 1, mouse.mouseX)))
            readonly property real cursorY: Math.round(Math.max(0, Math.min(height - 1, mouse.mouseY)))

            Rectangle {
                id: scale
                width: 8
                anchors.right: parent.left
                anchors.rightMargin: 6
                height: plot.height
                gradient: Gradient {
                    GradientStop { position: 0; color: "#ff0000" }
                    GradientStop { position: 0.2; color: "#ffff00" }
                    GradientStop { position: 0.4; color: "#00ff00" }
                    GradientStop { position: 0.6; color: "#00ffff" }
                    GradientStop { position: 0.8; color: "#0000ff" }
                    GradientStop { position: 1; color: "#000000" }
                }
            }
            AxisLabel {
                anchors.right: scale.left
                anchors.rightMargin: 6
                horizontalAlignment: Text.AlignRight
                text: KI18n.i18n("%1\ndB", plot.maximumDb)
            }
            AxisLabel {
                anchors.right: scale.left
                anchors.rightMargin: 6
                anchors.bottom: scale.bottom
                horizontalAlignment: Text.AlignRight
                text: KI18n.i18n("%1\ndB", plot.minimumDb)
            }
            Repeater {
                model: plot.drawGrid ? Math.ceil(plot.height / 30) : 0
                Rectangle {
                    id: horizontal
                    required property int index
                    width: plot.width
                    height: 1
                    y: plot.height - 1 - index * 30
                    color: "#42ffffff"
                    AxisLabel {
                        x: plot.width + 7
                        y: -height / 2
                        visible: !plot.tracking || Math.abs(horizontal.y - (frameLabel.y + frameLabel.height / 2)) > 22
                        text: horizontal.index * 30
                    }
                }
            }
            Repeater {
                model: plot.drawGrid ? Math.ceil(plot.maximumFrequency / plot.step * 4) : 0
                Rectangle {
                    id: vertical
                    required property int index
                    x: Math.round((plot.width - 1) * index * plot.step / (plot.maximumFrequency * 4))
                    width: 1
                    height: plot.height
                    color: index % 4 === 0 ? "#42ffffff" : "#15ffffff"
                    AxisLabel {
                        visible: vertical.index % 4 === 0 && vertical.x < limit.x - 12
                                 && (!plot.tracking || vertical.x + 12 < frequency.x || vertical.x - 12 > frequency.x + frequency.width)
                        x: -width / 2
                        y: plot.height + 7
                        text: vertical.index * plot.step / 4000
                    }
                }
            }
            AxisLabel {
                id: limit
                visible: plot.drawGrid && (!plot.tracking || frequency.x + frequency.width + 8 < x)
                y: plot.height + 7
                x: plot.width - width + 14
                text: KI18n.i18n("%1 kHz", (plot.maximumFrequency / 1000).toFixed(1))
            }
            AxisLabel {
                id: frequency
                visible: plot.tracking
                y: limit.y
                x: Math.max(-8, Math.min(plot.width - width + 14, plot.cursorX - width / 2))
                text: KI18n.i18n("%1 kHz", (plot.maximumFrequency * plot.cursorX / Math.max(1, plot.width - 1) / 1000).toFixed(2))
            }
            Rectangle {
                visible: plot.tracking
                width: 1
                height: plot.height
                x: plot.cursorX
                color: "#ddffffff"
            }
            Rectangle {
                visible: plot.tracking
                width: plot.width - plot.cursorX
                height: 1
                x: plot.cursorX
                y: plot.cursorY
                color: "#ddffffff"
            }
            AxisLabel {
                id: frameLabel
                visible: plot.tracking
                x: plot.width + 5
                y: Math.max(0, Math.min(plot.height - height, plot.cursorY - height / 2))
                horizontalAlignment: Text.AlignHCenter
                text: KI18n.i18n("Frame\n%1", Math.round(plot.height - 1 - plot.cursorY))
            }

            MouseArea {
                id: mouse
                anchors.fill: parent
                acceptedButtons: Qt.LeftButton | Qt.RightButton
                hoverEnabled: true
                property point origin
                property int axis: 0
                property bool upper
                onPressed: event => {
                    if (event.button === Qt.RightButton) {
                        settings.open()
                        return
                    }
                    axis = 0
                    upper = !!(event.modifiers & Qt.ShiftModifier)
                    origin = Qt.point(event.x, event.y)
                }
                onPositionChanged: event => {
                    if (!(pressedButtons & Qt.LeftButton))
                        return
                    const dx = Math.round(event.x - origin.x)
                    const dy = Math.round(event.y - origin.y)
                    if (!axis && Math.max(Math.abs(dx), Math.abs(dy)) >= 3)
                        axis = Math.abs(dx) > Math.abs(dy) ? 1 : 2
                    if (!axis)
                        return
                    if (axis === 1 && dx)
                        plot.adjustFrequency(-100 * dx)
                    if (axis === 2 && dy)
                        plot.adjustLevel(dy, upper)
                    origin = Qt.point(origin.x + dx, origin.y + dy)
                }
            }
        }
    }

    component AxisLabel: Label {
        font.pixelSize: 11
        color: root.palette.windowText
    }

    EditorMenu {
        id: settings
        objectName: "scopeMenu"
        x: root.availableWidth - width
        y: 35
        width: Math.min(root.availableWidth, 346)
        MenuItem {
            id: reset
            objectName: "resetFrequency"
            contentItem: Label {
                leftPadding: 23
                rightPadding: 6
                text: reset.text
                verticalAlignment: Text.AlignVCenter
                wrapMode: Text.WordWrap
                color: reset.highlighted ? reset.palette.highlightedText : reset.palette.text
            }
            text: KI18n.i18n("Reset maximum frequency to sampling rate")
            onTriggered: plot.resetFrequency()
        }
        MenuSeparator {}
        MenuItem {
            objectName: "trackMouse"
            text: KI18n.i18n("Track mouse")
            checkable: true
            checked: plot.trackMouse
            onTriggered: plot.trackMouse = checked
        }
        MenuItem {
            objectName: "drawGrid"
            text: KI18n.i18n("Draw grid")
            checkable: true
            checked: plot.drawGrid
            onTriggered: plot.drawGrid = checked
        }
        MenuItem {
            objectName: "highlightPeaks"
            text: KI18n.i18n("Highlight peaks")
            checkable: true
            checked: plot.highlightPeaks
            onTriggered: plot.highlightPeaks = checked
        }
    }
}
