// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami

EditorMenu {
    id: root
    objectName: "commandMenu"
    required property var presenter
    required property var source
    required property rect availableArea
    property Item accessory
    contentItem: MenuList { id: rootList; owner: root }
    onOpened: rootList.finishLayout()
    popupType: Popup.Window
    cascade: true
    padding: 5
    margins: 6
    implicitWidth: root.menuWidth(root, 254)
    delegate: Entry {}
    onAboutToHide: presenter?.dismissed(source)

    // Basic.Menu's ListView does not measure the shortcut column.
    function menuWidth(menu: Menu, minimum: real): real {
        let width = minimum
        for (let i = 0; i < menu.count; ++i) {
            const item = menu.itemAt(i)
            if (item)
                width = Math.max(width, item.implicitWidth + menu.leftPadding + menu.rightPadding)
        }
        return Math.min(640, root.availableArea.width - 2 * margins, Math.ceil(width))
    }

    function showAt(position: point) {
        if (accessory)
            addItem(accessory)
        populate(root)
        popup(position.x, position.y)
    }

    component MenuList: ListView {
        required property Menu owner
        model: owner.contentModel
        currentIndex: owner.currentIndex
        clip: true
        interactive: contentHeight > height
        boundsBehavior: Flickable.StopAtBounds
        ScrollBar.vertical: ScrollBar { width: 7 }

        // A reopened submenu may still have the width of its empty list when
        // Qt lays out wrapped captions. Measure again once the rows settle.
        function finishLayout() {
            if (!owner.opened) return
            root.measure(owner)
            root.fitWindow(owner)
        }
        onContentHeightChanged: if (owner?.opened) Qt.callLater(finishLayout)
    }

    // Submenus populate lazily. Size every level before Qt positions its
    // popup window, and account for captions that wrap during layout.
    function measure(branch: Menu) {
        const list = branch.contentItem as ListView
        list.forceLayout()
        let total = branch.topPadding + branch.bottomPadding
        for (let i = 0; i < branch.count; ++i)
            total += branch.itemAt(i).implicitHeight
        branch.height = Math.min(Math.ceil(total), root.availableArea.height - 2 * margins)
    }

    function fitWindow(branch: Menu) {
        const win = branch.contentItem.Window.window
        if (!win || (win.flags & Qt.WindowType_Mask) !== Qt.Popup) return
        const area = root.availableArea
        win.y = Math.max(area.y + margins, Math.min(win.y, area.y + area.height - win.height - margins))
        win.x = Math.max(area.x + margins, Math.min(win.x, area.x + area.width - win.width - margins))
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
        measure(branch)
        branch.contentItem.positionViewAtBeginning()
    }

    component MenuBackground: Rectangle {
        // A separate window keeps menus above the native monitor surfaces.
        // Let the compositor see it only once it has its own rendered frame.
        id: surface
        readonly property var popupWindow: Window.window
        property bool awaitingFrame: false
        onPopupWindowChanged: {
            awaitingFrame = !!popupWindow && (popupWindow.flags & Qt.WindowType_Mask) === Qt.Popup
            if (awaitingFrame)
                popupWindow.opacity = 0
        }
        Connections {
            target: surface.awaitingFrame ? surface.popupWindow : null
            function onFrameSwapped() {
                surface.popupWindow.opacity = 1
                surface.awaitingFrame = false
            }
        }
        color: root.palette.window
        border.color: root.palette.mid
        radius: 8
    }
    background: MenuBackground {}
    Component { id: divider; MenuSeparator {} }
    Component { id: leaf; Entry {} }
    Component { id: nested; Branch {} }
    component Branch: EditorMenu {
        id: branch
        required property var command
        required property var source
        title: command?.text ?? ""
        enabled: !!command?.enabled
        popupType: Popup.Window
        cascade: true
        background: MenuBackground {}
        padding: root.padding
        margins: root.margins
        implicitWidth: root.menuWidth(branch, 180)
        contentItem: MenuList { id: branchList; owner: branch }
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
            branchList.finishLayout()
            // Entries were created after keyboard navigation entered the submenu.
            if (currentIndex < 0 && !(parent as MenuItem)?.hovered) {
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

    component Entry: MenuItem {
        id: entry
        hoverEnabled: true
        property var command: (subMenu as Branch)?.command ?? null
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
        // An action may enter a modal loop or destroy the current project.
        // Queue the bound QAction method so this delegate can finish first.
        onTriggered: if (!subMenu && command) Qt.callLater(command.trigger)
        horizontalPadding: 8
        verticalPadding: 5
        implicitHeight: Math.max(28, implicitContentHeight + verticalPadding * 2)
        implicitWidth: implicitContentWidth + horizontalPadding * 2
        background: Rectangle {
            radius: 5
            color: entry.highlighted && entry.enabled ? root.palette.highlight : "transparent"
        }
        indicator: Item {}
        arrow: Item {}
        contentItem: RowLayout {
            opacity: entry.enabled || entry.section ? 1 : 0.5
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
                objectName: "menuCaption"
                Layout.fillWidth: true
                text: entry.text.replace(/&&|&/g, match => match === "&&" ? "&" : "")
                Layout.minimumWidth: 0
                wrapMode: Text.Wrap
                textFormat: Text.PlainText
                font.bold: entry.section
                color: entry.highlighted && entry.enabled ? root.palette.highlightedText : root.palette.windowText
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
