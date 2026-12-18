// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami
import org.kde.purpose as Purpose
import online.wunjo.make as Wunjo

ColumnLayout {
    id: root
    required property var backend
    required property bool stored
    readonly property bool sharing: share.visible
    readonly property var queue: backend.queue
    readonly property var selected: list.currentItem
    readonly property var current: selected?.record
    signal deleteScript(int row, string name)
    spacing: 8

    function selectRow(row) {
        list.forceLayout()
        list.currentIndex = row
        list.positionViewAtIndex(row, ListView.Contain)
    }

    function startCurrent() {
        if (!current)
            return
        if (stored)
            backend.startScript(list.currentIndex, false)
        else if (current.waiting)
            queue.start(list.currentIndex)
    }

    function removeCurrent() {
        if (!current)
            return
        if (stored)
            deleteScript(list.currentIndex, current.name)
        else
            queue.abort(list.currentIndex)
    }

    Rectangle {
        id: area
        Layout.fillWidth: true
        Layout.fillHeight: true
        border.color: root.palette.mid
        color: root.palette.base
        radius: 4
        Label {
            anchors.centerIn: parent
            visible: list.count === 0
            color: root.palette.placeholderText
            text: root.stored ? KI18n.i18n("Use Generate Script to save a render for later.") : KI18n.i18n("The render queue is empty.")
        }
        ListView {
            id: list
            anchors.fill: parent
            anchors.margins: 6
            anchors.rightMargin: bar.visible ? 18 : 6
            spacing: 3
            clip: true
            model: root.stored ? root.backend.scripts : root.queue
            onCurrentIndexChanged: if (!root.stored) root.backend.selectJob(currentIndex)
            Keys.onDeletePressed: if (root.stored) root.removeCurrent()
            ScrollBar.vertical: ScrollBar {
                id: bar
                parent: area
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                width: 12
            }
            delegate: ItemDelegate {
                id: entry
                required property int index
                required property var model
                readonly property var record: root.stored ? model.modelData : model.job
                width: ListView.view.width
                leftInset: 6
                rightInset: 6
                topInset: 0
                bottomInset: 0
                horizontalPadding: 12
                topPadding: 7
                bottomPadding: 7
                implicitHeight: implicitContentHeight + topPadding + bottomPadding
                highlighted: ListView.isCurrentItem
                background: Rectangle {
                    radius: 6
                    color: entry.highlighted ? Qt.alpha(entry.palette.link, 0.16)
                         : entry.hovered ? Qt.alpha(entry.palette.windowText, 0.07) : "transparent"
                    border.color: entry.visualFocus ? entry.palette.link : "transparent"
                }
                onClicked: list.currentIndex = index
                onDoubleClicked: {
                    if (root.stored)
                        root.startCurrent()
                    else if (record.finished)
                        root.queue.open(index, "play")
                }
                ToolTip.text: root.stored ? record.path : record.extra
                ToolTip.visible: hovered && !!ToolTip.text
                ToolTip.delay: 550
                TapHandler {
                    acceptedButtons: Qt.RightButton
                    onTapped: {
                        list.currentIndex = entry.index
                        if (entry.record.finished)
                            context.popup()
                    }
                }
                contentItem: RowLayout {
                    spacing: 10
                    Kirigami.Icon {
                        Layout.preferredWidth: 18
                        Layout.preferredHeight: 18
                        isMask: true
                        source: root.stored ? "document-open" : entry.record.finished ? "task-process-4"
                              : entry.record.failed ? "dialog-error" : entry.record.active ? "media-playback-start" : "media-playback-pause"
                        color: entry.palette.windowText
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 3
                        Label {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 10
                            textFormat: Text.PlainText
                            text: root.stored ? entry.record.name : entry.record.path
                            wrapMode: Text.Wrap
                        }
                        Label {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 10
                            textFormat: Text.PlainText
                            text: root.stored ? entry.record.target : entry.record.detail
                            wrapMode: Text.Wrap
                            opacity: 0.78
                        }
                        ProgressBar {
                            Layout.fillWidth: true
                            visible: !!entry.record.active
                            value: (entry.record.progress || 0) / 100
                        }
                    }
                    Label { visible: !!entry.record.active; text: (entry.record.progress || 0) + "%" }
                    Wunjo.SettingsActionButton {
                        text: KI18n.i18n("Log")
                        visible: !!entry.record.log
                        onClicked: root.queue.open(entry.index, "log")
                    }
                    Wunjo.SettingsActionButton {
                        text: KI18n.i18n("Playlist")
                        visible: !!entry.record.playlist
                        onClicked: root.queue.open(entry.index, "playlist")
                    }
                }
            }
        }
        EditorDialog {
            id: share
            title: KI18n.i18n("Share")
            width: 400
            height: 360
            parent: Overlay.overlay
            anchors.centerIn: parent
            modal: true
            focus: true
            standardButtons: Dialog.Close
            contentItem: Loader {
                active: share.visible
                sourceComponent: Purpose.AlternativesView {
                    pluginType: "Export"
                    inputData: root.queue.shareData(list.currentIndex)
                    onFinished: (output, error, message) => {
                        result.warning = error !== 0
                        result.text = error ? message : output.url || KI18n.i18n("Shared successfully")
                        share.close()
                    }
                }
            }
        }
    }
    EditorMenu {
        id: context
        MenuItem { text: KI18n.i18n("Play"); onTriggered: root.queue.open(list.currentIndex, "play") }
        MenuItem { text: KI18n.i18n("Add to Current Project"); onTriggered: root.queue.open(list.currentIndex, "bin") }
        MenuItem { text: KI18n.i18n("Open Containing Folder"); onTriggered: root.queue.open(list.currentIndex, "folder") }
    }
    RowLayout {
        visible: !root.stored && root.queue.errors.length > 0
        ScrollView {
            Layout.fillWidth: true
            Layout.minimumWidth: 80
            Layout.preferredHeight: 105
            TextArea {
                text: root.queue.errors
                textFormat: Text.PlainText
                readOnly: true
                selectByMouse: true
                wrapMode: TextEdit.Wrap
                rightPadding: 18
            }
        }
        Wunjo.SettingsIconButton {
            symbol: "window-close"
            label: KI18n.i18n("Dismiss")
            onClicked: root.queue.clearErrors()
        }
    }
    Wunjo.SettingsNotice {
        id: result
        visible: text.length > 0
        text: ""
        showIcon: false
        actionText: KI18n.i18n("Dismiss")
        onActionTriggered: text = ""
    }
    CheckBox {
        visible: !root.stored
        text: KI18n.i18n("Shutdown computer after renderings")
        checked: root.backend.values.shutdown
        onClicked: root.backend.setValue("shutdown", checked)
    }
    RowLayout {
        Wunjo.SettingsActionButton {
            enabled: root.stored ? !!root.current : !!root.current?.waiting
            text: root.stored ? KI18n.i18n("Start Script") : KI18n.i18n("Start Job")
            onClicked: root.startCurrent()
        }
        Wunjo.SettingsActionButton {
            enabled: !!root.current && !(root.current.active && root.current.cancelRequested)
            text: root.stored ? KI18n.i18n("Delete Script") : root.current?.active ? KI18n.i18n("Abort Job") : KI18n.i18n("Remove Job")
            onClicked: root.removeCurrent()
        }
        Wunjo.SettingsActionButton {
            enabled: root.queue.canClean
            visible: !root.stored
            text: KI18n.i18n("Clean Up")
            onClicked: root.queue.clean()
        }
        Wunjo.SettingsActionButton {
            visible: !root.stored
            enabled: !!root.current?.finished
            text: KI18n.i18n("Share")
            onClicked: share.open()
        }
        Item { Layout.fillWidth: true }
        Wunjo.SettingsActionButton { text: KI18n.i18n("Close"); onClicked: root.Window.window.close() }
    }
}
