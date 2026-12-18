/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Window {
    id: root
    palette: EditorPalette {}
    required property var backend
    required property string initialPath
    required property bool newTrackByDefault
    readonly property int fieldHeight: 34
    property var preview: ({})
    property bool pending: false
    readonly property string encoding: preview.encoding || "UTF-8"
    readonly property bool ready: !pending && !!preview.text && !preview.error &&
        (!transform.checked || (sourceRate.acceptableInput && targetRate.acceptableInput))

    title: KI18n.i18n("Import Subtitle")
    flags: Qt.Dialog | Qt.WindowCloseButtonHint
    width: 870
    height: 450
    minimumWidth: 655
    minimumHeight: 408
    color: colors.window

    SystemPalette { id: colors }
    Shortcut { sequence: "Escape"; enabled: !browse.visible && !codecs.popup.visible; onActivated: root.close() }
    Component.onCompleted: loadFile()

    function loadFile() {
        pending = false
        preview = backend.inspect(path.text)
        previewScroll.contentY = 0
    }

    function loadEncoding(index) {
        const selected = codecs.model[index].encoding
        preview = backend.inspect(path.text, selected)
        previewScroll.contentY = 0
    }

    function accept() {
        const from = transform.checked ? sourceRate.rate : backend.projectFps
        const to = transform.checked ? targetRate.rate : from
        if (ready && backend.accept(path.text, encoding, newTrack.checked, trackName.text, playhead.checked, from, to))
            close()
        else
            loadFile()
    }

    Timer {
        id: parseTimer
        interval: 180
        onTriggered: root.loadFile()
    }

    component Entry: TextField {
        id: input
        implicitHeight: root.fieldHeight
        leftPadding: 8
        selectByMouse: true
        background: Rectangle {
            radius: 4
            color: colors.alternateBase
            border.color: input.activeFocus ? input.palette.link : colors.mid
        }
    }

    component FrameRate: Entry {
        readonly property real rate: Number.fromLocaleString(Qt.locale(), text)
        Layout.fillWidth: true
        text: Number(root.backend.projectFps).toLocaleString(Qt.locale(), 'f', 3)
        horizontalAlignment: TextInput.AlignRight
        rightPadding: 8
        validator: DoubleValidator {
            bottom: 0.001
            top: 1000
            decimals: 3
            notation: DoubleValidator.StandardNotation
            locale: Qt.locale().name
        }
    }

    Dialogs.FileDialog {
        id: browse
        title: KI18n.i18n("Select subtitle file")
        fileMode: Dialogs.FileDialog.OpenFile
        nameFilters: [KI18n.i18n("Subtitle files (*.srt *.ass *.vtt *.sbv *.SRT *.ASS *.VTT *.SBV)")]
        onAccepted: {
            path.text = root.backend.localPath(selectedFile)
            parseTimer.stop()
            root.loadFile()
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 14

            ColumnLayout {
                Layout.preferredWidth: 350
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 5
                Label { text: KI18n.i18n("Subtitle file") }
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 5
                    Entry {
                        id: path
                        Layout.fillWidth: true
                        text: root.initialPath
                        placeholderText: KI18n.i18n("Path to a subtitle file")
                        Accessible.name: KI18n.i18n("Subtitle file")
                        onTextEdited: {
                            root.pending = true
                            root.preview = ({})
                            parseTimer.restart()
                        }
                        onAccepted: {
                            parseTimer.stop()
                            root.loadFile()
                        }
                    }
                    ToolButton {
                        id: browseButton
                        implicitWidth: root.fieldHeight
                        implicitHeight: root.fieldHeight
                        Accessible.name: KI18n.i18n("Browse for a subtitle file")
                        ToolTip.text: Accessible.name
                        ToolTip.visible: hovered
                        ToolTip.delay: 500
                        contentItem: Item {
                            Kirigami.Icon {
                                anchors.centerIn: parent
                                width: 16
                                height: 16
                                source: "document-open"
                                color: colors.buttonText
                                isMask: true
                            }
                        }
                        onClicked: browse.open()
                    }
                }
                Label { Layout.topMargin: 5; text: KI18n.i18n("Encoding") }
                EditorComboBox {
                    id: codecs
                    Layout.fillWidth: true
                    implicitHeight: root.fieldHeight
                    enabled: !root.pending && !!root.preview.text
                    model: root.backend.encodings
                    textRole: "name"
                    valueRole: "encoding"
                    currentIndex: model.findIndex(item => item.encoding.toLowerCase() === root.encoding.toLowerCase())
                    Accessible.name: KI18n.i18n("Encoding")
                    onActivated: index => root.loadEncoding(index)
                }
                Label {
                    Layout.fillWidth: true
                    visible: text.length > 0
                    text: root.preview.error || root.preview.message || ""
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                    color: root.preview.error ? Kirigami.Theme.negativeTextColor : colors.text
                }

                CheckBox {
                    id: playhead
                    Layout.topMargin: 5
                    text: KI18n.i18n("Import at timeline cursor position")
                }
                CheckBox {
                    id: newTrack
                    text: KI18n.i18n("Create New Subtitle Track")
                    checked: root.newTrackByDefault
                }
                Entry {
                    id: trackName
                    Layout.fillWidth: true
                    enabled: newTrack.checked
                    placeholderText: KI18n.i18n("Subtitle Track Name")
                    Accessible.name: placeholderText
                }
                CheckBox {
                    id: transform
                    Layout.topMargin: 5
                    text: KI18n.i18n("Transform framerate")
                }
                RowLayout {
                    Layout.fillWidth: true
                    enabled: transform.checked
                    Label { text: KI18n.i18n("From") }
                    FrameRate { id: sourceRate; Accessible.name: KI18n.i18n("Original frame rate") }
                    Label { text: KI18n.i18n("To") }
                    FrameRate { id: targetRate; Accessible.name: KI18n.i18n("Target frame rate") }
                }
                Item { Layout.fillHeight: true }
            }

            ColumnLayout {
                Layout.preferredWidth: 440
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 5
                Label { text: KI18n.i18n("Subtitle Preview") }
                Rectangle {
                    id: previewBox
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    color: colors.base
                    border.color: colors.mid
                    radius: 5
                    Flickable {
                        id: previewScroll
                        anchors.fill: parent
                        anchors.margins: 1
                        anchors.rightMargin: previewBar.implicitWidth + 5
                        contentWidth: width
                        contentHeight: Math.max(height, previewArea.contentHeight + previewArea.topPadding + previewArea.bottomPadding)
                        flickableDirection: Flickable.VerticalFlick
                        boundsBehavior: Flickable.StopAtBounds
                        clip: true
                        TextArea {
                            id: previewArea
                            width: previewScroll.width
                            height: previewScroll.contentHeight
                            padding: 9
                            readOnly: true
                            selectByMouse: true
                            wrapMode: TextEdit.Wrap
                            textFormat: TextEdit.PlainText
                            text: root.preview.text || ""
                            placeholderText: root.pending ? KI18n.i18n("Reading subtitle file…") : KI18n.i18n("Choose a subtitle file to preview it")
                            Accessible.name: KI18n.i18n("Subtitle Preview")
                            background: null
                        }
                        ScrollBar.vertical: ScrollBar {
                            id: previewBar
                            parent: previewBox
                            x: previewBox.width - width - 2
                            y: 3
                            height: previewBox.height - 6
                            policy: ScrollBar.AsNeeded
                        }
                    }
                }
            }
        }
        RowLayout {
            Layout.fillWidth: true
            Item { Layout.fillWidth: true }
            Button { text: KI18n.i18n("Cancel"); implicitHeight: root.fieldHeight; onClicked: root.close() }
            Button { text: KI18n.i18n("Import"); implicitHeight: root.fieldHeight; enabled: root.ready; onClicked: root.accept() }
        }
    }
}
