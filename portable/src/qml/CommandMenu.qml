// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami

Menu {
    id: root
    objectName: "commandMenu"
    required property var presenter
    required property var source
    property Item accessory
    popupType: Popup.Window
    cascade: true
    padding: 5
    margins: 6
    implicitWidth: Math.max(254, Math.min(470, implicitContentWidth + 2 * padding))
    delegate: Entry {}
    onAboutToHide: presenter?.dismissed(source)

    function showAt(position: point) {
        if (accessory)
            addItem(accessory)
        populate(root)
        popup(position.x, position.y)
    }

    function populate(branch) {
        const rows = presenter.prepare(branch.source)
        for (const row of rows) {
            if (!row.command)
                branch.addItem(divider.createObject(branch.contentItem))
            else if (row.submenu)
                branch.addMenu(nested.createObject(branch, {command: row.command, source: row.submenu}))
            else
                branch.addItem(leaf.createObject(branch.contentItem, {command: row.command, section: row.section, swatch: row.swatch ?? "transparent"}))
        }
    }

    Component { id: divider; MenuSeparator {} }
    Component { id: leaf; Entry {} }
    Component {
        id: nested
        Menu {
            id: branch
            required property var command
            required property var source
            title: command?.text ?? ""
            enabled: !!command?.enabled
            popupType: Popup.Window
            cascade: true
            padding: root.padding
            margins: root.margins
            implicitWidth: Math.max(180, Math.min(470, implicitContentWidth + 2 * padding))
            delegate: Entry {}
            onAboutToShow: root.populate(branch)
            onClosed: {
                // Release stale entries before the next keyboard navigation starts.
                while (count > 0) {
                    const submenu = menuAt(0)
                    if (submenu)
                        removeMenu(submenu)
                    else
                        removeItem(itemAt(0))
                }
            }
            onOpened: {
                // Entries were created after keyboard navigation entered the submenu.
                if (currentIndex < 0 && !parent?.hovered) {
                    for (let i = 0; i < count; ++i) {
                        const candidate = itemAt(i)
                        if (candidate instanceof MenuItem && candidate.enabled) {
                            currentIndex = i
                            candidate.forceActiveFocus(Qt.TabFocusReason)
                            break
                        }
                    }
                }
            }
            onAboutToHide: root.presenter?.dismissed(source)
        }
    }

    component Entry: MenuItem {
        id: entry
        property var command: subMenu?.command ?? null
        property bool section: false
        property color swatch: "transparent"
        Keys.onShortcutOverride: event => {
            if ([Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down, Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space, Qt.Key_Escape].includes(event.key))
                event.accepted = true
        }
        Keys.onPressed: event => {
            if (menu !== root && event.key === (mirrored ? Qt.Key_Right : Qt.Key_Left)) {
                menu.close()
                event.accepted = true
            }
        }
        objectName: command?.objectName ?? ""
        text: command?.text ?? ""
        enabled: !section && !!command?.enabled
        checkable: !!command?.checkable
        checked: !!command?.checked
        onTriggered: if (!subMenu && command) command.trigger()
        horizontalPadding: 8
        verticalPadding: 5
        implicitHeight: Math.max(28, implicitContentHeight + verticalPadding * 2)
        implicitWidth: implicitContentWidth + horizontalPadding * 2
        indicator: Item {}
        arrow: Item {}
        contentItem: RowLayout {
            spacing: 8
            Rectangle {
                visible: entry.swatch.a > 0
                Layout.preferredWidth: 16
                Layout.preferredHeight: 16
                radius: 3
                color: entry.swatch
                border.color: Qt.alpha(caption.color, 0.22)
            }
            Kirigami.Icon {
                visible: entry.swatch.a === 0
                Layout.preferredWidth: 16
                Layout.preferredHeight: 16
                source: entry.checked ? "dialog-ok" : root.presenter?.iconName(entry.command) ?? ""
                isMask: true
                color: caption.color
            }
            Label {
                id: caption
                Layout.fillWidth: true
                text: entry.text.replace(/&&|&/g, match => match === "&&" ? "&" : "")
                elide: Text.ElideRight
                textFormat: Text.PlainText
                font.bold: entry.section
                color: entry.highlighted ? entry.palette.highlightedText : entry.palette.text
            }
            Label {
                text: root.presenter?.shortcut(entry.command) ?? ""
                visible: text.length > 0
                color: caption.color
                opacity: 0.78
            }
            Kirigami.Icon {
                visible: !!entry.subMenu
                Layout.preferredWidth: 14
                Layout.preferredHeight: 14
                source: entry.mirrored ? "go-previous" : "go-next"
                isMask: true
                color: caption.color
            }
        }
    }
}
