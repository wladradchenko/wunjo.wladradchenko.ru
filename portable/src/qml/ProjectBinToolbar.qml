/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

Control {
    id: root
    required property Wunjo.ProjectBinControls controls
    padding: 6

    function focusSearch() {
        search.forceActiveFocus(Qt.ShortcutFocusReason)
    }

    implicitWidth: contentItem.implicitWidth + leftPadding + rightPadding
    implicitHeight: contentItem.implicitHeight + topPadding + bottomPadding

    background: Rectangle {
        color: root.palette.window
    }

    contentItem: ColumnLayout {
        spacing: 4

        Flow {
            id: commands
            Layout.fillWidth: true
            spacing: root.width < 266 ? 0 : 1

            Repeater {
                model: root.controls

                Row {
                    id: control
                    required property int index
                    required property string label
                    required property string iconName
                    required property string hint
                    required property bool available
                    required property bool shown
                    required property bool toggle
                    required property bool on
                    required property int interaction
                    visible: shown
                    enabled: available

                    ToolButton {
                        width: control.iconName.length > 0 ? (root.width < 266 ? 23 : 27) : implicitWidth
                        height: 26
                        padding: 4
                        horizontalPadding: 3
                        icon.name: control.iconName
                        icon.width: 16
                        icon.height: 16
                        text: control.label
                        display: control.iconName.length > 0 ? AbstractButton.IconOnly : AbstractButton.TextOnly
                        checkable: control.toggle
                        checked: control.on
                        ToolTip.visible: hovered && !down
                        ToolTip.delay: 450
                        ToolTip.text: control.hint
                        onClicked: {
                            root.controls.activate(control.index, false, mapToGlobal(0, height))
                            checked = Qt.binding(function() { return control.on })
                        }
                    }

                    ToolButton {
                        visible: control.interaction === Wunjo.ProjectBinControls.SplitMenu
                        width: root.width < 266 ? 20 : 23
                        height: 26
                        padding: 4
                        horizontalPadding: 2
                        icon.name: "go-down"
                        icon.width: 16
                        icon.height: 16
                        display: AbstractButton.IconOnly
                        Accessible.name: KI18n.i18n("Show menu for %1", control.label)
                        ToolTip.visible: hovered && !down
                        ToolTip.delay: 450
                        ToolTip.text: Accessible.name
                        onClicked: root.controls.activate(control.index, true, control.mapToGlobal(0, height))
                    }
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 3

            Repeater {
                model: [
                    {title: KI18n.i18n("All"), type: Wunjo.ProjectBinControls.All},
                    {title: KI18n.i18n("Video"), type: Wunjo.ProjectBinControls.Video},
                    {title: KI18n.i18n("Image"), type: Wunjo.ProjectBinControls.Image},
                    {title: KI18n.i18n("Audio"), type: Wunjo.ProjectBinControls.Audio}
                ]

                ToolButton {
                    required property var modelData
                    text: modelData.title
                    padding: 4
                    Layout.preferredHeight: 28
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    display: root.width < 335 ? AbstractButton.IconOnly : AbstractButton.TextOnly
                    icon.name: ["view-grid", "video", "image-x-generic", "audio-x-generic"][index]
                    required property int index
                    ToolTip.visible: hovered
                    ToolTip.text: text
                    focusPolicy: Qt.ClickFocus
                    checkable: true
                    checked: root.controls.mediaType === modelData.type
                    onClicked: {
                        root.controls.mediaType = modelData.type
                        checked = Qt.binding(function() { return root.controls.mediaType === modelData.type })
                    }
                }
            }

        }
        SettingsField {
            id: search
            Layout.fillWidth: true
            Layout.minimumWidth: 60
            Layout.preferredHeight: 32
            placeholderText: KI18n.i18n("Search…")
            Accessible.name: KI18n.i18n("Bin Search")
            selectByMouse: true
            text: root.controls.searchText
            rightPadding: clearButton.visible ? clearButton.width + 2 : leftPadding
            onTextEdited: root.controls.searchText = text
            Keys.onShortcutOverride: function(event) {
                if (event.key === Qt.Key_Escape && text.length > 0)
                    event.accepted = true
            }
            Keys.onEscapePressed: root.controls.searchText = ""

            ToolButton {
                id: clearButton
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                width: 22
                height: parent.height
                visible: search.text.length > 0 && search.width >= 80
                icon.name: "edit-clear-locationbar-rtl"
                icon.width: 14
                padding: 2
                display: AbstractButton.IconOnly
                Accessible.name: KI18n.i18n("Clear search")
                onClicked: {
                    root.controls.searchText = ""
                    search.forceActiveFocus(Qt.MouseFocusReason)
                }
            }
        }
    }
}
