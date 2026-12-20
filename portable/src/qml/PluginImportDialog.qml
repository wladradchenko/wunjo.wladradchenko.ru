// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n

Item {
    id: root
    required property var backend
    signal imported()
    function open() { archivePicker.open() }
    function inspect(file: url) {
        if (!backend || importDialog.visible) return
        backend.inspectArchive(file)
        if (backend.pendingImport.name)
            importDialog.open()
    }
    Dialogs.FileDialog {
        id: archivePicker
        title: KI18n.i18n("Select a plugin file")
        nameFilters: [KI18n.i18n("Wunjo plugins (*.wmplugin *.zip)")]
        options: Dialogs.FileDialog.DontUseNativeDialog
        onAccepted: root.inspect(selectedFile)
    }
    EditorDialog {
        id: importDialog
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(495, parent.width - 20)
        height: Math.min(parent.height - 20, summaryContent.implicitHeight
                         + implicitHeaderHeight + implicitFooterHeight + topPadding + bottomPadding)
        modal: true
        focus: true
        title: root.backend?.pendingImport?.replace ? KI18n.i18n("Replace plugin") : KI18n.i18n("Add plugin")
        standardButtons: Dialog.Ok | Dialog.Cancel
        onOpened: standardButton(Dialog.Ok).text = root.backend?.pendingImport?.replace ? KI18n.i18n("Replace plugin") : KI18n.i18n("Import")
        onAccepted: {
            root.backend.importPlugin()
            root.imported()
        }
        onClosed: root.backend.discardImport()
        contentItem: ScrollView {
            id: summaryScroll
            clip: true
            contentWidth: availableWidth
            contentHeight: summaryContent.implicitHeight
            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
            Item {
                id: summaryContent
                width: summaryScroll.availableWidth
                implicitHeight: summary.implicitHeight + 24
                ColumnLayout {
                    id: summary
                    x: 18
                    y: 12
                    width: Math.max(0, summaryContent.width - 38)
                    spacing: 8
                    Label {
                        Layout.fillWidth: true
                        text: KI18n.i18n("%1 %2", root.backend?.pendingImport?.name ?? "", root.backend?.pendingImport?.version ?? "")
                        textFormat: Text.PlainText
                        wrapMode: Text.Wrap
                        font.bold: true
                    }
                    Label {
                        Layout.fillWidth: true
                        visible: text.length > 0
                        text: root.backend?.pendingImport?.description ?? ""
                        textFormat: Text.PlainText
                        wrapMode: Text.Wrap
                    }
                    Repeater {
                        model: root.backend?.pendingImport?.fields ?? []
                        delegate: RowLayout {
                            id: field
                            required property var modelData
                            Layout.fillWidth: true
                            spacing: 12
                            Label {
                                Layout.preferredWidth: 102
                                Layout.alignment: Qt.AlignTop
                                text: field.modelData.label
                                textFormat: Text.PlainText
                                wrapMode: Text.Wrap
                            }
                            Label {
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                text: field.modelData.value
                                textFormat: Text.PlainText
                                wrapMode: Text.Wrap
                            }
                        }
                    }
                    SettingsNotice {
                        visible: !!root.backend?.pendingImport?.replace
                        warning: true
                        text: KI18n.i18n("The archive will replace the installed copy of this plugin.")
                    }
                }
            }
        }
    }
}
