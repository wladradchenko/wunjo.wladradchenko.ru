// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ApplicationWindow {
    id: window
    palette: EditorPalette {}
    required property var backend
    readonly property var app: backend.app
    readonly property bool kde: backend.kde
    objectName: kde ? "aboutKDE" : "aboutWunjo"
    title: kde ? KI18n.i18n("About KDE") : KI18n.i18n("About %1", app.displayName)
    width: kde ? 480 : 560
    height: kde ? 230 : 360
    minimumWidth: 380
    minimumHeight: kde ? 220 : 300
    color: palette.window
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: window.close() }
    component Paragraph: Label {
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        wrapMode: Text.Wrap
        textFormat: Text.PlainText
        lineHeight: 1.25
    }
    component Link: AbstractButton {
        id: link
        required property string url
        visible: !!url
        Layout.maximumWidth: parent.width
        Layout.minimumWidth: 0
        padding: 0
        hoverEnabled: true
        text: url
        Accessible.role: Accessible.Link
        ToolTip.visible: hovered || visualFocus
        ToolTip.text: url
        contentItem: Label {
            text: link.text
            textFormat: Text.PlainText
            color: palette.link
            font.underline: true
            wrapMode: Text.Wrap
            lineHeight: 1.25
        }
        background: Rectangle {
            color: "transparent"
            border.color: link.palette.highlight
            visible: link.visualFocus
        }
        HoverHandler { cursorShape: Qt.PointingHandCursor }
        onClicked: Qt.openUrlExternally(url)
    }
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 10
        RowLayout {
            spacing: 10
            Image {
                visible: !window.kde
                source: window.palette.window.hslLightness < 0.5 ? "qrc:/pics/logo-mark-white.svg" : "qrc:/pics/logo-mark-black.svg"
                sourceSize: Qt.size(32, 32)
            }
            Label { text: window.kde ? "KDE Frameworks" : window.app.displayName; font.bold: true; font.pixelSize: 19 }
            Label { visible: !window.kde; text: window.app.version; opacity: 0.75 }
        }
        TabBar {
            id: tabs
            objectName: "aboutTabs"
            visible: !window.kde
            Layout.fillWidth: true
            background: Item {}
            Repeater {
                model: [KI18n.i18n("About"), KI18n.i18n("Components"), KI18n.i18n("Author"), KI18n.i18n("License")]
                delegate: UnderlineTabButton { required property string modelData; text: modelData }
            }
        }
        ScrollView {
            id: scroll
            Layout.fillWidth: true
            Layout.fillHeight: true
            objectName: "aboutContent"
            contentWidth: availableWidth
            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
            clip: true
            Connections {
                target: tabs
                function onCurrentIndexChanged() { scroll.ScrollBar.vertical.position = 0 }
            }
            ColumnLayout {
                width: Math.max(0, scroll.availableWidth - scroll.effectiveScrollBarWidth - 4)
                spacing: 18
                ColumnLayout {
                    visible: window.kde
                    Layout.fillWidth: true
                    Paragraph { text: KI18n.i18n("KDE is a community of people who create free software, including the libraries used by this application.") }
                    Paragraph { text: KI18n.i18n("Wunjo Make uses KDE Frameworks for file operations, settings, keyboard shortcuts and notifications.") }
                }
                ColumnLayout {
                    visible: !window.kde && tabs.currentIndex === 0
                    Layout.fillWidth: true
                    spacing: 8
                    Paragraph { objectName: "aboutDescription"; text: window.app.shortDescription }
                    Paragraph { text: window.app.copyrightStatement }
                    Link { objectName: "aboutHome"; Layout.topMargin: 6; url: window.app.homepage }
                    Link { objectName: "aboutIssues"; url: window.backend.issueTracker; text: KI18n.i18n("Report a bug on GitHub") }
                }
                Repeater {
                    model: !window.kde && tabs.currentIndex === 1 ? window.app.components : []
                    delegate: ColumnLayout {
                        required property var modelData
                        Layout.fillWidth: true
                        Paragraph { text: parent.modelData.name + " " + parent.modelData.version; font.bold: true }
                        Paragraph { text: parent.modelData.description; visible: !!text }
                        Link { url: parent.modelData.webAddress }
                    }
                }
                Repeater {
                    model: !window.kde && tabs.currentIndex === 2 ? window.app.authors : []
                    delegate: ColumnLayout {
                        required property var modelData
                        Layout.fillWidth: true
                        Paragraph { text: parent.modelData.name; font.bold: true }
                        Paragraph { text: parent.modelData.task }
                        Link { url: "mailto:" + parent.modelData.emailAddress; text: parent.modelData.emailAddress }
                    }
                }
                Repeater {
                    model: !window.kde && tabs.currentIndex === 3 ? window.app.licenses : []
                    delegate: ColumnLayout {
                        required property var modelData
                        Layout.fillWidth: true
                        spacing: 8
                        Paragraph { text: parent.modelData.name; font.bold: true }
                        Paragraph {
                            // Drop fixed-width indentation only for display.
                            text: parent.modelData.text.replace(/^[ \t]+/gm, "")
                        }
                    }
                }
            }
        }
        SettingsActionButton { Layout.alignment: Qt.AlignRight; text: KI18n.i18n("Close"); onClicked: window.close() }
    }
}
