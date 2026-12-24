// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami
import org.kde.ki18n

ToolButton {
    id: bar
    required property var backend
    objectName: "layoutSwitcher"
    readonly property var symbols: ({
        logging: "video-mlt-playlist", editing: "edit-cut", motion: "motion_path_animations", scene3d: "scene-3d", audio: "view-media-equalizer",
        effects: "show-all-effects", color: "colormanagement"
    })
    readonly property var layouts: backend.shortcuts
    readonly property int currentIndex: layouts.findIndex(layout => layout.id === backend.currentLayout)
    readonly property string displayText: layouts[currentIndex]?.name ?? KI18n.i18n("Layouts")
    readonly property alias popup: menu
    Accessible.name: KI18n.i18n("Load Layout") + " " + displayText
    onClicked: menu.visible ? menu.close() : menu.open()
    Keys.onDownPressed: menu.open()
    implicitHeight: Math.max(32, implicitContentHeight + 10)
    implicitWidth: Math.ceil(caption.implicitWidth) + 24 + leftPadding + rightPadding
    leftPadding: 10
    rightPadding: 30
    verticalPadding: 3
    ToolTip.visible: hovered && (!caption.visible || caption.truncated) && !down
    ToolTip.text: displayText
    contentItem: RowLayout {
        spacing: 8
        Kirigami.Icon {
            Layout.preferredWidth: 16
            Layout.preferredHeight: 16
            source: bar.symbols[bar.backend.currentLayout] ?? "view-grid"
            isMask: true
            color: bar.palette.link
        }
        Label {
            id: caption
            visible: bar.width >= bar.implicitWidth
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            text: bar.displayText
            textFormat: Text.PlainText
            font.weight: Font.Medium
            elide: Text.ElideMiddle
        }
    }
    Kirigami.Icon {
        x: bar.width - width - 9
        y: Math.round((bar.height - height) / 2)
        width: 14
        height: 14
        source: "go-down"
        color: bar.palette.windowText
        isMask: true
        rotation: bar.popup.visible ? 180 : 0
        Behavior on rotation { NumberAnimation { duration: 120; easing.type: Easing.OutCubic } }
    }
    background: Rectangle {
        radius: 6
        color: Qt.alpha(bar.palette.windowText, bar.down ? 0.10 : bar.hovered ? 0.06 : 0)
        border.color: bar.visualFocus ? bar.palette.link : "transparent"
    }
    EditorMenu {
        id: menu
        y: bar.height + 5
        x: bar.width - width
        width: Math.max(232, bar.width)
        height: Math.min(list.contentHeight + 2 * padding, 360)
        popupType: Popup.Window
        padding: 5
        closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutsideParent
        onOpened: currentIndex = bar.currentIndex
        contentItem: ListView {
            id: list
            clip: true
            model: menu.contentModel
            currentIndex: menu.currentIndex
            boundsBehavior: Flickable.StopAtBounds
            highlightMoveDuration: 0
            ScrollBar.vertical: ScrollBar { id: scroll }
        }
        Repeater {
            model: bar.layouts
            delegate: LayoutEntry {}
        }
    }

    component LayoutEntry: MenuItem {
        id: tab
        required property var modelData
        readonly property bool active: bar.backend.currentLayout === modelData.id
        objectName: "layout-" + modelData.id
        text: modelData.name
        onTriggered: Qt.callLater(bar.backend.slotLoadLayoutById, modelData.id)
        indicator: Item {}
        arrow: Item {}
        Accessible.selected: active
        width: bar.popup.availableWidth - (scroll.visible ? scroll.width + 3 : 0)
        implicitHeight: Math.max(36, implicitContentHeight + 12)
        horizontalPadding: 10
        verticalPadding: 6
        background: Rectangle {
            radius: 5
            color: tab.active ? Qt.alpha(menu.palette.link, 0.15)
                 : tab.highlighted || tab.hovered ? Qt.alpha(menu.palette.windowText, 0.08) : "transparent"
        }
        contentItem: RowLayout {
            spacing: 10
            Kirigami.Icon {
                Layout.preferredWidth: 16
                Layout.preferredHeight: 16
                source: bar.symbols[tab.modelData.id] ?? "view-grid"
                isMask: true
                color: tab.active ? menu.palette.link : menu.palette.windowText
            }
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: tab.text
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
                color: tab.active ? menu.palette.link : menu.palette.windowText
            }
            Kirigami.Icon {
                Layout.preferredWidth: 15
                Layout.preferredHeight: 15
                visible: tab.active
                source: "dialog-ok"
                isMask: true
                color: menu.palette.link
            }
        }
    }
}
