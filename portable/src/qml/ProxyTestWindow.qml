// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Rectangle {
    id: root
    Binding {
        target: root.Window.window
        property: "palette"
        value: EditorPalette {}
        when: !!root.Window.window
    }
    required property var backend
    property string sortKey: "name"
    property bool ascending: true
    property bool showFailures: false
    property var selected: null
    readonly property int numberWidth: Math.min(148, width * 0.27)
    readonly property var rows: {
        const passed = []
        const failed = []
        for (const result of backend.results)
            (result.error ? failed : passed).push(result)

        const key = sortKey
        const order = ascending ? 1 : -1
        const byName = (a, b) => a.name.toLowerCase().localeCompare(b.name.toLowerCase())
        passed.sort((a, b) => order * (key === "name" ? byName(a, b) : a[key] - b[key] || byName(a, b)))
        if (failed.length) {
            passed.push({header: true, name: KI18n.i18n("Failing profiles") + " (" + failed.length + ")"})
            if (showFailures) {
                failed.sort((a, b) => (key === "name" ? order : 1) * byName(a, b))
                return passed.concat(failed)
            }
        }
        return passed
    }

    SystemPalette { id: colors }
    color: colors.window
    focus: true
    Keys.onEscapePressed: root.Window.window.close()

    function activate(result) {
        if (result.header) {
            showFailures = !showFailures
            if (!showFailures && selected?.error)
                selected = null
        } else {
            selected = result
        }
    }

    component Header: AbstractButton {
        id: heading
        required property string field
        implicitHeight: 34
        hoverEnabled: true
        onClicked: {
            root.ascending = root.sortKey !== field || !root.ascending
            root.sortKey = field
        }
        background: Rectangle {
            color: colors.mid
            opacity: heading.hovered || heading.visualFocus ? 0.32 : 0
            radius: 4
        }
        contentItem: RowLayout {
            spacing: 5
            Item { Layout.fillWidth: true; visible: heading.field !== "name" }
            Label { text: heading.text; font.weight: Font.DemiBold }
            Kirigami.Icon {
                Layout.preferredWidth: 14
                Layout.preferredHeight: 14
                opacity: root.sortKey === heading.field ? 1 : 0
                source: root.ascending ? "go-up" : "go-down"
                isMask: true
                color: colors.text
            }
            Item { Layout.fillWidth: true; visible: heading.field === "name" }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 9

        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 84
            color: colors.base
            radius: 4
            RowLayout {
                id: headers
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.leftMargin: 12
                anchors.rightMargin: 15
                spacing: 0
                Header { field: "name"; text: KI18n.i18n("Profile"); Layout.fillWidth: true }
                Header { field: "milliseconds"; text: KI18n.i18n("Render Time"); Layout.preferredWidth: root.numberWidth }
                Header { field: "bytes"; text: KI18n.i18n("File Size"); Layout.preferredWidth: root.numberWidth }
            }
            Rectangle { anchors.top: headers.bottom; width: parent.width; height: 1; color: colors.mid }

            ListView {
                id: list
                anchors.fill: parent
                anchors.margins: 4
                anchors.topMargin: headers.height + 4
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                model: root.rows
                activeFocusOnTab: true
                Accessible.name: KI18n.i18n("Test results")
                ScrollBar.vertical: ScrollBar { width: 10 }
                onHeightChanged: {
                    if (activeFocus && currentIndex >= 0)
                        positionViewAtIndex(currentIndex, ListView.Contain)
                }
                Keys.onReturnPressed: if (currentIndex >= 0) root.activate(root.rows[currentIndex])
                Keys.onSpacePressed: if (currentIndex >= 0) root.activate(root.rows[currentIndex])

                delegate: ItemDelegate {
                    id: entry
                    required property var modelData
                    required property int index
                    readonly property bool header: !!modelData.header
                    readonly property bool failed: !!modelData.error
                    width: list.width - 11
                    height: Math.max(32, implicitContentHeight + 6)
                    padding: 0
                    leftPadding: failed ? 26 : 8
                    rightPadding: 0
                    text: modelData.name
                    highlighted: !header && root.selected?.name === modelData.name
                    focusPolicy: Qt.NoFocus
                    onClicked: {
                        list.forceActiveFocus()
                        list.currentIndex = index
                        root.activate(modelData)
                    }
                    background: Rectangle {
                        radius: 4
                        color: entry.highlighted ? colors.highlight : colors.mid
                        opacity: entry.highlighted ? 0.46 : entry.hovered || (list.activeFocus && entry.ListView.isCurrentItem) ? 0.24 : 0
                    }
                    contentItem: RowLayout {
                        spacing: 0
                        Kirigami.Icon {
                            visible: entry.header || entry.failed
                            Layout.preferredWidth: 16
                            Layout.preferredHeight: 16
                            Layout.rightMargin: 6
                            source: entry.failed ? "window-close" : root.showFailures ? "go-down" : "go-next"
                            isMask: true
                            color: colors.text
                        }
                        Label {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            text: entry.text
                            textFormat: Text.PlainText
                            elide: Text.ElideMiddle
                            font.weight: entry.header ? Font.DemiBold : Font.Normal
                            ToolTip.visible: truncated && entry.hovered
                            ToolTip.text: text
                        }
                        Label {
                            visible: !entry.header && !entry.failed
                            Layout.preferredWidth: root.numberWidth
                            rightPadding: 19
                            horizontalAlignment: Text.AlignRight
                            text: entry.modelData.duration ?? ""
                        }
                        Label {
                            visible: !entry.header && !entry.failed
                            Layout.preferredWidth: root.numberWidth
                            rightPadding: 19
                            horizontalAlignment: Text.AlignRight
                            text: entry.modelData.size ?? ""
                        }
                    }
                }
                Label {
                    anchors.centerIn: parent
                    width: Math.min(420, parent.width - 32)
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.WordWrap
                    visible: list.count === 0
                    opacity: 0.8
                    text: root.backend.running ? KI18n.i18n("Results will appear as each profile finishes.")
                        : KI18n.i18n("Test the proxy profiles on a 60-second video to compare render time and file size.")
                }
            }
        }

        ScrollView {
            visible: !!root.selected
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(root.height * 0.25, Math.max(64, parameters.implicitHeight))
            clip: true
            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
            TextArea {
                id: parameters
                readOnly: true
                selectByMouse: true
                wrapMode: TextEdit.Wrap
                padding: 9
                rightPadding: 20
                textFormat: TextEdit.PlainText
                Accessible.name: KI18n.i18n("Profile parameters")
                text: root.selected ? [root.selected.error, root.selected.params].filter(Boolean).join("\n\n") : ""
                onTextChanged: cursorPosition = 0
            }
        }
        ProgressBar {
            Layout.fillWidth: true
            visible: root.backend.running
            to: Math.max(1, root.backend.total)
            value: root.backend.results.length
        }
        SettingsNotice {
            visible: !!root.backend.message
            showIcon: false
            warning: root.backend.warning
            accent: warning ? Kirigami.Theme.neutralTextColor : "#3daee9"
            text: root.backend.message
        }
        RowLayout {
            Layout.fillWidth: true
            Label {
                Layout.fillWidth: true
                elide: Text.ElideRight
                text: root.backend.total ? KI18n.i18n("%1 of %2 profiles", root.backend.results.length, root.backend.total)
                                         : KI18n.i18n("Proxy video width") + "  " + root.backend.proxyWidth + " px"
            }
            SettingsActionButton {
                text: root.backend.running ? KI18n.i18n("Cancel") : KI18n.i18n("Test Proxy Profiles")
                icon.name: root.backend.running ? "process-stop" : "media-playback-start"
                onClicked: {
                    if (root.backend.running) {
                        root.backend.cancel()
                    } else {
                        root.selected = null
                        root.showFailures = false
                        root.backend.start()
                    }
                }
            }
            SettingsActionButton {
                text: KI18n.i18n("Close")
                icon.name: "window-close"
                onClicked: root.Window.window.close()
            }
        }
    }
}
