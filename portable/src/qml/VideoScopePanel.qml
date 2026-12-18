// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Pane {
    id: root
    required property var graph
    readonly property var values: graph.options
    readonly property bool vector: graph.name === "Vectorscope"
    readonly property bool histogram: graph.name === "Histogram"
    readonly property bool waveform: graph.name === "Waveform"
    readonly property bool parade: graph.name === "RGB Parade"
    readonly property var modes: vector ? [KI18n.i18n("Green 2"), KI18n.i18n("Green"), KI18n.i18n("Black"),
                                           KI18n.i18n("Modified YUV (Chroma)"), "YUV", KI18n.i18n("Original Color")]
                                       : waveform ? [KI18n.i18n("Yellow"), KI18n.i18n("White"), KI18n.i18n("Green")]
                                                  : ["RGB", KI18n.i18n("White")]
    readonly property var scales: [KI18n.i18n("Linear"), KI18n.i18n("Logarithmic")]
    readonly property var luma: ["Rec. 709", "Rec. 601"]
    signal exportRequested()
    signal frameRequested()
    implicitWidth: 340
    implicitHeight: 260
    padding: 8
    topPadding: 3
    background: Rectangle { color: root.palette.window }

    contentItem: ColumnLayout {
        spacing: 3
        RowLayout {
            Layout.fillWidth: true
            spacing: 4
            SettingsIconButton {
                visible: root.vector
                objectName: "resetGain"
                symbol: "edit-reset"
                label: KI18n.i18n("Reset gain")
                onClicked: root.graph.setOption("gain", 1)
            }
            ScopeSlider {
                visible: root.vector
                Layout.fillWidth: true
                Layout.minimumWidth: 40
                Accessible.name: KI18n.i18n("Gain")
                from: 1
                to: 50
                stepSize: 1
                value: Math.round((root.values.gain ?? 1) * 10)
                onMoved: root.graph.setOption("gain", value / 10)
            }
            Label {
                visible: root.vector
                text: Number(root.values.gain ?? 1).toFixed(1) + "x"
            }
            Label {
                visible: !root.vector
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                leftPadding: 2
                opacity: 0.8
                elide: Text.ElideRight
                text: root.parade ? root.modes[root.values.paintmode]
                      : root.luma[Number(!!root.values.rec601)] + "   " +
                        (root.histogram ? root.scales[Number(root.values.logScale)] : root.modes[root.values.paintmode])
            }
            SettingsIconButton {
                objectName: "scopeSettings"
                symbol: "application-menu"
                label: KI18n.i18n("Settings")
                onClicked: settings.open()
            }
        }
        Item {
            id: viewport
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            Component.onCompleted: {
                root.graph.parent = viewport
                root.graph.anchors.fill = viewport
            }
            TapHandler { onTapped: root.frameRequested() }
            TapHandler {
                acceptedButtons: Qt.RightButton
                onTapped: settings.open()
            }
        }
    }

    component Option: CheckBox {
        required property string key
        objectName: key
        Layout.fillWidth: true
        checked: !!root.values[key]
        onToggled: root.graph.setOption(key, checked)
    }
    component Choice: ColumnLayout {
        id: choice
        required property string key
        required property string caption
        required property var items
        Layout.fillWidth: true
        spacing: 3
        Label { text: choice.caption }
        EditorComboBox {
            objectName: choice.key
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            implicitHeight: 32
            Accessible.name: choice.caption
            model: choice.items
            currentIndex: Number(root.values[choice.key] ?? 0)
            onActivated: root.graph.setOption(choice.key, currentIndex)
        }
    }

    EditorPopup {
        id: settings
        objectName: "scopeMenu"
        parent: Overlay.overlay
        x: root.width - width - 5
        y: 4
        width: Math.min(308, root.width - 10)
        height: Math.min(fields.implicitHeight + 24, root.height - 8)
        padding: 10
        focus: true
        contentItem: Item {
            Flickable {
                anchors.fill: parent
                anchors.rightMargin: 12
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                contentWidth: width
                contentHeight: fields.implicitHeight
                ScrollBar.vertical: ScrollBar {
                    parent: settings.contentItem
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    width: 9
                }
                ColumnLayout {
                    id: fields
                    width: parent.width
                    spacing: 6
                    Label { visible: root.histogram; text: KI18n.i18n("Components") }
                    Flow {
                        visible: root.histogram
                        Layout.fillWidth: true
                        spacing: 4
                        Option { key: "yEnabled"; text: KI18n.i18n("Y (Luma)") }
                        Option { key: "sEnabled"; text: KI18n.i18n("Sum") }
                        Option { key: "rEnabled"; text: "R" }
                        Option { key: "gEnabled"; text: "G" }
                        Option { key: "bEnabled"; text: "B" }
                    }
                    Choice { visible: root.histogram; key: "logScale"; caption: KI18n.i18n("Scale"); items: root.scales }
                    Option { visible: root.histogram; key: "unscaled"; text: KI18n.i18n("Unscaled") }
                    Choice { visible: !root.histogram; key: "paintmode"; caption: KI18n.i18n("Paint Mode"); items: root.modes }
                    Choice { visible: root.histogram || root.waveform; key: "rec601"; caption: KI18n.i18n("Luma mode"); items: root.luma }
                    Choice {
                        visible: root.vector
                        key: "backgroundmode"
                        caption: KI18n.i18n("Background")
                        items: [KI18n.i18n("Black"), "YUV", KI18n.i18n("Modified YUV (Chroma)"), "YPbPr"]
                    }
                    Choice { visible: root.vector; key: "colorspace_ypbpr"; caption: KI18n.i18n("Color Space"); items: ["YUV", "YPbPr"] }
                    Option { visible: root.vector; key: "75PBox"; text: KI18n.i18n("75% box") }
                    Option { visible: root.vector || root.parade; key: "axis"; text: KI18n.i18n("Draw axis") }
                    Option { visible: root.vector; key: "iqlines"; text: KI18n.i18n("Draw I/Q lines") }
                    Option { visible: root.parade; key: "gradref"; text: KI18n.i18n("Gradient reference line") }
                    Option { key: "realtime"; text: KI18n.i18n("Realtime (with precision loss)") }
                    SettingsActionButton {
                        visible: root.vector
                        Layout.fillWidth: true
                        text: KI18n.i18n("Export background")
                        onClicked: {
                            settings.close()
                            root.exportRequested()
                        }
                    }
                }
            }
        }
    }
}
