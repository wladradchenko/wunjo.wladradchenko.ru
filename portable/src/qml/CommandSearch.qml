// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

EditorPopup {
    id: root
    required property var shell
    popupType: Popup.Window
    focus: true
    width: Math.min(540, parent.width - 24)
    height: 358
    padding: 10
    margins: 6
    onOpened: input.forceActiveFocus()
    onClosed: input.clear()

    function acceptRow(index) {
        const result = list.model[index]
        if (!result?.command)
            return
        const point = input.mapToGlobal(0, input.height)
        close()
        shell.runCommand(result.command, point)
    }

    contentItem: ColumnLayout {
        spacing: 8
        SettingsField {
            id: input
            objectName: "commandQuery"
            placeholderText: KI18n.i18n("Find Action…")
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
            onModelChanged: currentIndex = count > 0 ? 0 : -1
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
                height: Math.max(32, implicitContentHeight + 10)
                horizontalPadding: 8
                highlighted: ListView.isCurrentItem
                enabled: !!modelData.command?.enabled && !!modelData.command?.visible
                focusPolicy: Qt.NoFocus
                Accessible.name: modelData.label
                onClicked: root.acceptRow(index)
                contentItem: RowLayout {
                    spacing: 8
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
                        elide: Text.ElideRight
                        color: entry.highlighted ? entry.palette.highlightedText : entry.palette.text
                    }
                    Label {
                        text: entry.modelData.shortcut
                        color: caption.color
                        opacity: 0.8
                    }
                }
            }
        }
    }
}
