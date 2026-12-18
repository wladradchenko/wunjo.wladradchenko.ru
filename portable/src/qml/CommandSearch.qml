// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

ApplicationWindow {
    id: root
    required property var shell
    objectName: "commandSearch"
    title: KI18n.i18n("Find Action…")
    palette: EditorPalette {}
    flags: Qt.Dialog
    modality: Qt.WindowModal
    width: 600
    height: 454
    minimumWidth: 360
    minimumHeight: 226
    color: palette.window

    function open() {
        if (transientParent && !visible) {
            x = transientParent.x + Math.round((transientParent.width - width) / 2)
            y = transientParent.y + Math.round((transientParent.height - height) / 2)
        }
        show()
        requestActivate()
        input.forceActiveFocus()
    }
    onVisibleChanged: if (!visible) input.clear()
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: root.close() }

    function acceptRow(index) {
        const result = list.model[index]
        if (!result?.command?.enabled || !result.command.visible)
            return
        const point = input.mapToGlobal(0, input.height)
        close()
        shell.runCommand(result.command, point)
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 10
        SettingsField {
            id: input
            objectName: "commandQuery"
            placeholderText: KI18n.i18n("Search…")
            implicitHeight: Math.max(40, contentHeight + 14)
            leftPadding: 40
            font.pixelSize: 15
            Kirigami.Icon {
                anchors.left: parent.left
                anchors.leftMargin: 12
                anchors.verticalCenter: parent.verticalCenter
                width: 18
                height: 18
                source: "search"
                isMask: true
                color: root.palette.link
            }
            Accessible.name: placeholderText
            Keys.onShortcutOverride: event => {
                if ([Qt.Key_Up, Qt.Key_Down, Qt.Key_Enter, Qt.Key_Return, Qt.Key_Escape].includes(event.key))
                    event.accepted = true
            }
            Keys.onDownPressed: list.incrementCurrentIndex()
            Keys.onUpPressed: list.decrementCurrentIndex()
            Keys.onEscapePressed: root.close()
            onAccepted: root.acceptRow(list.currentIndex)
        }
        ListView {
            id: list
            objectName: "commandMatches"
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            keyNavigationWraps: true
            model: root.visible ? root.shell.searchCommands(input.text) : []
            onModelChanged: {
                currentIndex = count > 0 ? 0 : -1
                positionViewAtBeginning()
            }
            ScrollBar.vertical: ScrollBar { id: scroll }
            Label {
                anchors.centerIn: parent
                visible: !list.count
                text: KI18n.i18n("No matching actions")
            }
            delegate: SettingsListItem {
                id: entry
                required property var modelData
                required property int index
                width: list.width - (scroll.visible ? scroll.width + 4 : 0)
                height: Math.max(38, implicitContentHeight + 12)
                horizontalPadding: 12
                highlighted: ListView.isCurrentItem
                enabled: !!modelData.command?.enabled && !!modelData.command?.visible
                focusPolicy: Qt.NoFocus
                Accessible.name: modelData.label
                onClicked: root.acceptRow(index)
                background: Rectangle {
                    radius: 6
                    color: entry.highlighted ? Qt.alpha(root.palette.link, 0.16)
                         : entry.hovered ? Qt.alpha(root.palette.windowText, 0.065) : "transparent"
                }
                contentItem: RowLayout {
                    spacing: 10
                    Kirigami.Icon {
                        Layout.preferredWidth: 16
                        Layout.preferredHeight: 16
                        source: entry.modelData.command?.checked ? "dialog-ok" : root.shell.iconName(entry.modelData.command)
                        isMask: true
                        color: caption.color
                    }
                    Label {
                        id: caption
                        Layout.fillWidth: true
                        text: entry.modelData.label
                        textFormat: Text.PlainText
                        Layout.minimumWidth: 0
                        wrapMode: Text.Wrap
                        color: root.palette.windowText
                    }
                    Label {
                        visible: text.length > 0
                        text: entry.modelData.shortcut
                        textFormat: Text.PlainText
                        Layout.maximumWidth: entry.availableWidth * 0.44
                        wrapMode: Text.Wrap
                        font.pixelSize: 12
                        padding: 3
                        leftPadding: 7
                        rightPadding: 7
                        color: root.palette.windowText
                        background: Rectangle {
                            radius: 4
                            color: Qt.alpha(root.palette.windowText, 0.065)
                            border.color: Qt.alpha(root.palette.windowText, 0.09)
                        }
                    }
                }
            }
        }
    }
}
