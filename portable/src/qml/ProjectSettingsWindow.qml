// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Rectangle {
    id: root
    Binding {
        target: root.Window.window
        property: "palette"
        value: EditorPalette {}
        when: !!root.Window.window
    }
    required property var controller
    required property var project
    required property var proxy
    required property var encoding
    required property var markers
    required property var files
    required property var cache
    required property int initialTab
    required property string cacheFolder
    property string error
    readonly property var tabs: [KI18n.i18n("Settings"), KI18n.i18n("Proxy"), KI18n.i18n("Markers"), KI18n.i18n("Metadata"),
                                 KI18n.i18n("Project Files"), KI18n.i18n("Cache Data")].slice(0, controller.newProject ? 4 : 6)
    SystemPalette { id: colors }
    color: colors.window
    focus: true
    Keys.onEscapePressed: root.Window.window.close()

    function save() {
        error = controller.validationError()
        if (error.length) {
            bar.currentIndex = 0
            return
        }
        if (proxy.values.enableproxy && proxy.values.externalproxy && !proxy.values.camcorderProfile) {
            bar.currentIndex = 1
            error = KI18n.i18n("Choose a camcorder proxy profile.")
            return
        }
        const warnings = controller.warnings()
        if (warnings.length)
            ask(KI18n.i18n("Confirm profile change"), warnings.join("\n\n"), KI18n.i18n("Continue"), () => controller.accepted(), "dialog-ok")
        else
            controller.accepted()
    }
    function ask(title, message, label, action, icon = "edit-delete") {
        confirmation.symbol = icon
        confirmation.title = title
        confirmation.message = message
        confirmation.action = action
        confirmation.label = label
        confirmation.open()
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0
        TabBar {
            id: bar
            Layout.fillWidth: true
            Layout.margins: 10
            Layout.bottomMargin: 0
            background: Item {}
            implicitHeight: 36
            implicitWidth: 0
            Repeater {
                model: root.tabs
                delegate: UnderlineTabButton {
                    required property string modelData
                    text: modelData
                    leftPadding: 10
                    rightPadding: 10
                }
            }
            Component.onCompleted: currentIndex = root.initialTab
        }
        Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: colors.mid }
        StackLayout {
            currentIndex: bar.currentIndex
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 0
            Layout.minimumWidth: 0
            clip: true
            ProjectDefaultsSettings {
                projectDialog: root.controller
                cacheFolder: root.cacheFolder
                backend: root.project
                encodingProfiles: root.encoding
            }
            ProxySettings { projectDialog: root.controller; backend: root.proxy; encodingProfiles: root.encoding }
            ColumnLayout {
                spacing: 10
                Label { Layout.topMargin: 14; Layout.leftMargin: 16; font.weight: Font.DemiBold; text: KI18n.i18n("Markers Categories") }
                MarkerCategories {
                    backend: root.markers
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumHeight: 0
                    Layout.leftMargin: 16
                    Layout.rightMargin: 16
                    Layout.bottomMargin: 16
                }
            }
            ProjectMetadata { backend: root.controller }
            Loader {
                active: !!root.files && StackLayout.isCurrentItem
                sourceComponent: ProjectFiles {
                    backend: root.files
                    project: root.project
                    onConfirm: (title, message, label, action) => root.ask(title, message, label, action)
                }
            }
            Loader {
                active: !!root.cache && StackLayout.isCurrentItem
                sourceComponent: ProjectCache {
                    backend: root.cache
                    onConfirm: (title, message, action) => root.ask(title, message, KI18n.i18n("Delete"), action)
                }
            }
        }
        SettingsNotice { visible: root.error.length > 0; warning: true; text: root.error; Layout.margins: 10 }
        Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: colors.mid }
        RowLayout {
            Layout.fillWidth: true
            Layout.margins: 10
            Item { Layout.fillWidth: true }
            SettingsActionButton { icon.name: "dialog-cancel"; text: KI18n.i18n("Cancel"); onClicked: root.Window.window.close() }
            SettingsActionButton { icon.name: "dialog-ok"; text: KI18n.i18n("OK"); onClicked: root.save() }
        }
    }
    EditorDialog {
        id: confirmation
        property string message
        property string label
        property string symbol
        property var action
        anchors.centerIn: parent
        width: Math.min(560, root.width - 32)
        modal: true
        focus: true
        objectName: "projectConfirmation"
        padding: 16
        topPadding: 8
        bottomPadding: 8
        header: Label {
            text: confirmation.title
            textFormat: Text.PlainText
            font.weight: Font.DemiBold
            wrapMode: Text.Wrap
            padding: 16
            bottomPadding: 4
        }
        footer: Item {
            implicitHeight: actions.implicitHeight + 24
            RowLayout {
                id: actions
                anchors.right: parent.right
                anchors.rightMargin: 15
                anchors.verticalCenter: parent.verticalCenter
                spacing: 6
                SettingsActionButton {
                    id: cancelAction
                    objectName: "cancelChange"
                    icon.name: "dialog-cancel"
                    text: KI18n.i18n("Cancel")
                    onClicked: confirmation.reject()
                }
                SettingsActionButton {
                    objectName: "confirmChange"
                    icon.name: confirmation.symbol
                    text: confirmation.label
                    highlighted: confirmation.symbol === "dialog-ok"
                    onClicked: confirmation.accept()
                }
            }
        }
        onOpened: {
            cancelAction.forceActiveFocus()
            messageView.ScrollBar.vertical.position = 0
        }
        onAccepted: action.call(undefined)
        contentItem: ScrollView {
            id: messageView
            implicitHeight: Math.min(messageText.implicitHeight, root.height - 180)
            contentWidth: availableWidth
            clip: true
            Label {
                id: messageText
                width: messageView.availableWidth
                rightPadding: 12
                text: confirmation.message
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
            }
        }
    }
}
