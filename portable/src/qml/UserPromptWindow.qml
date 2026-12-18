// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

ApplicationWindow {
    id: window
    palette: EditorPalette {}
    objectName: "userPrompt"
    required property var backend
    readonly property var dataModel: backend.initial
    readonly property bool hasItems: (dataModel.items?.length ?? 0) > 0
    readonly property bool hasDetails: !!dataModel.details
    readonly property bool stacked: primary.implicitWidth + secondary.implicitWidth + cancel.implicitWidth + 16 > width - 32
    readonly property int maxHeight: Math.max(200, Screen.desktopAvailableHeight - 80)
    property bool answered: false
    title: dataModel.title
    modality: Qt.ApplicationModal
    color: palette.window
    minimumWidth: 320
    width: Math.min(500, Screen.desktopAvailableWidth - 32)
    minimumHeight: Math.min(maxHeight, layout.implicitHeight + 32)
    height: minimumHeight

    function answer(index: int) {
        if (answered) return
        answered = true
        backend.answer(index, remember.checked)
        close()
    }
    function submit() {
        if (primary.activeFocus) primary.click()
        else if (secondary.activeFocus) secondary.click()
        else if (cancel.visible) cancel.click()
        else if (secondary.visible) secondary.click()
        else primary.click()
    }
    onVisibleChanged: if (visible) {
        const safeButton = cancel.visible ? cancel : secondary.visible ? secondary : primary
        safeButton.forceActiveFocus(Qt.TabFocusReason)
    }
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: window.close() }

    component DecisionButton: SettingsActionButton {
        id: button
        visible: text.length > 0
        Layout.fillWidth: window.stacked
        implicitWidth: visible ? Math.max(82, Math.ceil(metrics.advanceWidth) + 24) : 0
        implicitHeight: Math.max(34, contentItem.implicitHeight + 14)
        TextMetrics { id: metrics; text: button.text; font: button.font }
        contentItem: Label {
            text: button.text
            textFormat: Text.PlainText
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
            color: button.palette.buttonText
            wrapMode: Text.Wrap
        }
    }

    ColumnLayout {
        id: layout
        anchors.fill: parent
        anchors.margins: 16
        spacing: 12
        Keys.onReturnPressed: window.submit()
        Keys.onEnterPressed: window.submit()
        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            Kirigami.Icon {
                Layout.alignment: Qt.AlignTop
                Layout.preferredWidth: 20
                Layout.preferredHeight: 20
                source: window.dataModel.symbol
                isMask: true
                color: window.palette.windowText
            }
            ScrollView {
                id: messageView
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                Layout.preferredHeight: Math.min(message.implicitHeight, Math.min(window.maxHeight / 3, 248))
                clip: true
                contentWidth: availableWidth
                ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
                TextArea {
                    id: message
                    objectName: "promptText"
                    Accessible.name: window.title
                    text: window.dataModel.text
                    textFormat: TextEdit.AutoText
                    onLinkActivated: link => {
                        if (window.dataModel.permission && /^https?:\/\//i.test(link))
                            Qt.openUrlExternally(link)
                    }
                    readOnly: true
                    selectByMouse: true
                    wrapMode: TextEdit.Wrap
                    padding: 0
                    rightPadding: 14
                    background: null
                }
            }
        }
        SettingsActionButton {
            objectName: "showDetails"
            visible: window.hasDetails
            checkable: true
            text: checked ? KI18n.i18n("Hide Details") : KI18n.i18n("Show Details")
            onToggled: details.expanded = checked
        }
        JobTextArea {
            id: details
            property bool expanded: false
            visible: window.hasItems || expanded
            objectName: "promptDetails"
            label: KI18n.i18n("Details")
            readOnly: true
            text: window.hasItems ? window.dataModel.items.join("\n") : (window.dataModel.details ?? "")
            Layout.fillHeight: true
            Layout.preferredHeight: Math.min(178, window.maxHeight / 4)
        }
        CheckBox {
            id: remember
            objectName: "remember"
            visible: window.dataModel.remember ?? false
            Layout.maximumWidth: layout.width
            text: window.dataModel.cancel || window.dataModel.secondary ? KI18n.i18n("Do not ask again") : KI18n.i18n("Do not show again")
        }
        GridLayout {
            columns: window.stacked ? 1 : 3
            rowSpacing: 6
            columnSpacing: 8
            Layout.fillWidth: window.stacked
            Layout.alignment: Qt.AlignRight
            DecisionButton {
                id: primary
                objectName: "primary"
                text: window.dataModel.primary
                onClicked: window.answer(0)
            }
            DecisionButton {
                id: secondary
                objectName: "secondary"
                text: window.dataModel.secondary ?? ""
                onClicked: window.answer(1)
            }
            DecisionButton {
                id: cancel
                objectName: "cancel"
                text: window.dataModel.cancel ?? ""
                onClicked: window.answer(2)
            }
        }
    }
}
