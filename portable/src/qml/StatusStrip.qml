// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Pane {
    id: strip
    required property var messages
    objectName: "statusStrip"
    horizontalPadding: 4
    verticalPadding: 0
    implicitHeight: 26
    background: Rectangle { color: strip.palette.window }

    component Caption: Label {
        Layout.minimumWidth: 0
        font.pixelSize: 13
        elide: Text.ElideRight
        textFormat: Text.StyledText
        verticalAlignment: Text.AlignVCenter
        ToolTip.visible: truncated && hover.hovered
        ToolTip.delay: 400
        ToolTip.text: text
        HoverHandler { id: hover }
    }

    Connections {
        target: strip.messages
        function onMessageChanged() {
            flash.stop()
            notice.opacity = strip.messages.persistent ? 1 : 0
            if (strip.messages.error || strip.messages.information)
                flash.start()
        }
        function onLogRequested(details: string) {
            logWindow.createObject(strip, { details: details, message: strip.messages.text, visible: true })
        }
    }
    Component {
        id: logWindow
        JobLogWindow {
            onClosing: {
                if (message === strip.messages.text)
                    strip.messages.dismiss()
                destroy()
            }
        }
    }

    contentItem: RowLayout {
        spacing: 8
        Caption {
            text: strip.messages.keys
            Layout.fillWidth: true
            Layout.preferredWidth: 0
        }
        Caption {
            id: selection
            text: strip.messages.selection
            visible: text.length > 0 && strip.availableWidth >= 320
            Layout.maximumWidth: strip.availableWidth * 0.28
        }
        Item {
            id: group
            visible: strip.messages.text.length > 0 || strip.messages.processing
            Layout.fillHeight: true
            Layout.minimumWidth: 0
            Layout.maximumWidth: Math.max(0, strip.availableWidth - (selection.visible ? selection.implicitWidth + 16 : 8))
            implicitWidth: row.implicitWidth + 12
            clip: true

            Rectangle {
                id: notice
                anchors.fill: parent
                radius: 4
                opacity: strip.messages.persistent ? 1 : 0
                color: strip.messages.information ? Qt.alpha(strip.palette.highlight, 0.32) : Qt.rgba(0.92, 0.23, 0.25, 0.23)
                SequentialAnimation on opacity {
                    id: flash
                    running: false
                    NumberAnimation { from: 0; to: 1; duration: 160 }
                    PauseAnimation { duration: strip.messages.error ? 2700 : 480 }
                    NumberAnimation { to: 0; duration: 960 }
                }
            }
            RowLayout {
                id: row
                anchors.fill: parent
                anchors.leftMargin: 4
                anchors.rightMargin: 8
                spacing: 6
                ToolButton {
                    id: indicator
                    objectName: "statusAction"
                    readonly property bool interactive: strip.messages.persistent || strip.messages.canStop
                    visible: interactive || strip.messages.processing || strip.messages.error || strip.messages.completed || strip.messages.information
                    Layout.preferredWidth: 20
                    Layout.preferredHeight: 20
                    padding: 2
                    enabled: interactive
                    Accessible.name: interactive ? (strip.messages.canStop ? KI18n.i18n("Cancel") : KI18n.i18n("Close")) : strip.messages.text
                    ToolTip.visible: hovered && interactive
                    ToolTip.text: Accessible.name
                    background: Rectangle {
                        radius: 3
                        visible: indicator.interactive && (indicator.hovered || indicator.visualFocus)
                        color: Qt.alpha(strip.palette.windowText, 0.15)
                    }
                    contentItem: Kirigami.Icon {
                        isMask: true
                        color: strip.palette.windowText
                        source: indicator.interactive ? "dialog-close" : strip.messages.completed ? "dialog-ok"
                              : strip.messages.error ? "dialog-warning" : strip.messages.processing ? "wunjo-renderqueue" : "dialog-information"
                    }
                    onClicked: {
                        if (strip.messages.persistent) strip.messages.dismiss()
                        else if (strip.messages.canStop) strip.messages.stop()
                    }
                }
                Caption {
                    id: description
                    objectName: "statusText"
                    text: strip.messages.text
                    maximumLineCount: 1
                    elide: text.includes("<a ") ? Text.ElideLeft : Text.ElideRight
                    linkColor: strip.palette.windowText
                    Layout.fillWidth: true
                    onLinkActivated: link => strip.messages.activateLink(link)
                    HoverHandler { cursorShape: description.hoveredLink ? Qt.PointingHandCursor : Qt.ArrowCursor }
                }
                Rectangle {
                    visible: strip.messages.processing && strip.availableWidth >= 320
                    Layout.preferredWidth: 72
                    Layout.minimumWidth: 48
                    implicitHeight: 5
                    radius: 3
                    color: Qt.alpha(strip.palette.windowText, 0.18)
                    Rectangle {
                        height: parent.height
                        width: parent.width * strip.messages.progress / 100
                        radius: parent.radius
                        color: strip.palette.link
                    }
                }
                Caption {
                    visible: strip.messages.processing
                    text: KI18n.i18nc("%1 is the percent value", "%1%", strip.messages.progress)
                    Layout.minimumWidth: implicitWidth
                }
            }
        }
    }
}
