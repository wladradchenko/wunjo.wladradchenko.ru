/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs as Dialogs
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Control {
    id: root
    required property var backend
    property string selectedTarget: ""
    readonly property bool choosingGenerator: selectedTarget === "generator"
        && !backend.entries.some(entry => entry.id === backend.currentPage)
    property var menuEntry: null
    SystemPalette { id: colors }
    background: Rectangle { color: colors.window }

    Connections {
        target: root.backend
        function onFilterRequested(target) {
            root.selectedTarget = target
            search.clear()
            root.backend.setFilter("", target)
            pluginList.positionViewAtBeginning()
        }
    }

    function activate(entry) {
        if (entry.url)
            backend.openRecommended(entry.url)
        else
            backend.selectPage(entry.id)
    }

    function showActions(entry) {
        if (entry.removable) {
            menuEntry = entry
            rowMenu.popup()
        }
    }

    contentItem: RowLayout {
        spacing: 0
        ColumnLayout {
            clip: true
            Layout.preferredWidth: Math.min(228, Math.max(146, root.width * 0.31))
            Layout.minimumWidth: Layout.preferredWidth
            Layout.maximumWidth: Layout.preferredWidth
            Layout.fillHeight: true
            Layout.topMargin: 6
            Layout.leftMargin: 6
            Layout.rightMargin: 6
            spacing: 6

            TextField {
                id: search
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                implicitHeight: 34
                placeholderText: KI18n.i18n("Search plugins")
                Accessible.name: placeholderText
                rightPadding: clearSearch.visible ? clearSearch.width + 5 : 6
                selectByMouse: true
                onTextChanged: root.backend.setFilter(text, root.selectedTarget)
                ToolButton {
                    id: clearSearch
                    visible: search.text.length > 0
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    icon.name: "edit-clear"
                    icon.width: 16
                    icon.height: 16
                    icon.color: palette.buttonText
                    Accessible.name: KI18n.i18n("Clear search")
                    onClicked: search.clear()
                }
            }
            Flow {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                spacing: 2
                Repeater {
                    model: [
                        {key: "", text: KI18n.i18n("All")},
                        {key: "video", text: KI18n.i18n("Video")},
                        {key: "audio", text: KI18n.i18n("Audio")},
                        {key: "generator", text: KI18n.i18n("Generators")},
                        {key: "face", text: KI18n.i18n("Face")},
                        {key: "agent", text: KI18n.i18n("Agent")}
                    ]
                    delegate: ToolButton {
                        required property var modelData
                        text: modelData.text
                        implicitHeight: 32
                        font.pixelSize: 12
                        leftPadding: 4
                        rightPadding: 4
                        checkable: true
                        checked: root.selectedTarget === modelData.key
                        onClicked: {
                            root.selectedTarget = modelData.key
                            root.backend.setFilter(search.text, modelData.key)
                        }
                    }
                }
            }
            SettingsActionButton {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                visible: !root.choosingGenerator
                text: KI18n.i18n("Add plugin…")
                icon.name: "list-add"
                onClicked: archivePicker.open()
            }
            Item {
                id: listPanel
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumWidth: 0
                ListView {
                    id: pluginList
                    anchors.fill: parent
                    anchors.rightMargin: pluginScroll.visible ? 12 : 0
                    clip: true
                    boundsBehavior: Flickable.StopAtBounds
                    model: root.backend.entries
                    delegate: Column {
                        id: pluginItem
                        required property int index
                        required property var modelData
                        width: pluginList.width
                        Label {
                            width: parent.width
                            visible: pluginItem.index === 0 || root.backend.entries[pluginItem.index - 1].group !== pluginItem.modelData.group
                            padding: 6
                            wrapMode: Text.Wrap
                            text: pluginItem.modelData.group.toLocaleUpperCase()
                            font.pixelSize: 11
                            color: colors.placeholderText
                        }
                        SettingsListItem {
                            id: pluginRow
                            width: parent.width
                            implicitHeight: Math.max(32, implicitContentHeight + verticalPadding * 2)
                            contentItem: RowLayout {
                                spacing: 6
                                Kirigami.Icon {
                                    visible: pluginRow.icon.name.length > 0
                                    Layout.preferredWidth: 16
                                    Layout.preferredHeight: 16
                                    source: pluginRow.icon.name
                                    isMask: true
                                    color: pluginRow.icon.color
                                }
                                Label {
                                    Layout.fillWidth: true
                                    Layout.minimumWidth: 0
                                    text: pluginRow.text
                                    textFormat: Text.PlainText
                                    color: pluginRow.icon.color
                                    wrapMode: Text.Wrap
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }
                            text: pluginItem.modelData.name
                            highlighted: !pluginItem.modelData.url && root.backend.currentPage === pluginItem.modelData.id
                            icon.name: pluginItem.modelData.update ? "download" : pluginItem.modelData.url ? "internet-services" : ""
                            ToolTip.text: pluginItem.modelData.description || (pluginItem.modelData.update ? KI18n.i18n("Update available") : "")
                            ToolTip.visible: hovered && ToolTip.text.length > 0
                            onClicked: root.activate(pluginItem.modelData)
                            Keys.onPressed: event => {
                                if (event.key === Qt.Key_Menu) {
                                    root.showActions(pluginItem.modelData)
                                    event.accepted = true
                                }
                            }
                            TapHandler {
                                acceptedButtons: Qt.RightButton
                                onTapped: root.showActions(pluginItem.modelData)
                            }
                        }
                    }
                    ScrollBar.vertical: ScrollBar {
                        id: pluginScroll
                        parent: listPanel
                        anchors.top: parent.top
                        anchors.bottom: parent.bottom
                        anchors.right: parent.right
                        width: 10
                        policy: ScrollBar.AsNeeded
                    }
                }
                Label {
                    anchors.centerIn: parent
                    visible: !pluginList.count && (!root.choosingGenerator || search.text.length > 0)
                    text: KI18n.i18n("No plugins found")
                    color: colors.placeholderText
                }
            }
        }
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumWidth: 200
            spacing: 0
            SettingsNotice {
                Layout.margins: 10
                visible: text.length > 0
                warning: true
                text: root.backend.message
            }
            Loader {
                id: pageLoader
                Layout.fillWidth: true
                Layout.fillHeight: true
                sourceComponent: {
                    if (root.choosingGenerator) return generatorsPage
                    switch (root.backend.currentPage) {
                    case "built-in:speech": return speechPage
                    case "built-in:object-detection": return objectDetectionPage
                    case "built-in:mcp": return mcpPage
                    default: return root.backend.currentPlugin ? installedPage : null
                    }
                }
            }
        }
    }

    // With no installed generator, avoid showing the settings of an unrelated
    // speech recognizer or object detector while the catalogue is loading.
    Component {
        id: generatorsPage
        Item {
            ColumnLayout {
                anchors.centerIn: parent
                width: Math.min(400, parent.width - 24)
                spacing: 12
                Kirigami.Icon {
                    Layout.alignment: Qt.AlignHCenter
                    Layout.preferredWidth: 28
                    Layout.preferredHeight: 28
                    source: "plugins"
                    isMask: true
                    color: root.palette.link
                }
                Label {
                    Layout.fillWidth: true
                    text: KI18n.i18n("Generators")
                    horizontalAlignment: Text.AlignHCenter
                    font.weight: Font.DemiBold
                    wrapMode: Text.Wrap
                }
                Label {
                    Layout.fillWidth: true
                    text: pluginList.count ? KI18n.i18n("Choose a plugin from the list or add one from a file.")
                                           : KI18n.i18n("Add a generator plugin from a .wmplugin or .zip file.")
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.Wrap
                }
                SettingsActionButton {
                    Layout.alignment: Qt.AlignHCenter
                    text: KI18n.i18n("Add plugin…")
                    icon.name: "list-add"
                    onClicked: archivePicker.open()
                }
            }
        }
    }
    Component { id: speechPage; SpeechSettings { backend: root.backend.speech } }
    Component { id: objectDetectionPage; ObjectDetectionSettings { backend: root.backend.objectDetection } }
    Component {
        id: mcpPage
        SettingsScrollView {
            Label {
                Layout.fillWidth: true
                text: KI18n.i18n("MCP lets assistants control the editor. Assistants inside Wunjo Make and external tools share this Python environment. Models are managed on their own plugin pages.")
                wrapMode: Text.WordWrap
            }
            PluginEnvironmentPane {
                id: mcpEnvironment
                environment: root.backend.mcp
                title: KI18n.i18n("MCP environment")
                removeTitle: KI18n.i18n("Uninstall MCP environment")
                removePrompt: KI18n.i18n("This deletes the MCP Python environment from %1. Assistants cannot control the editor until you install it again.", mcpEnvironment.state.path)
            }
        }
    }
    Component {
        id: installedPage
        ImportedPluginSettings { backend: root.backend.currentPlugin }
    }

    EditorMenu {
        id: rowMenu
        MenuItem {
            text: KI18n.i18n("Open plugin folder")
            icon.name: "folder-open"
            onTriggered: root.backend.openPluginFolder(root.menuEntry.id)
        }
        MenuItem {
            text: KI18n.i18n("Delete plugin")
            icon.name: "edit-delete"
            onTriggered: {
                const plugin = root.menuEntry
                deletion.ask(KI18n.i18n("Delete plugin"),
                             KI18n.i18n("Delete %1 and all its files, downloaded models and Python environment? This cannot be undone.", plugin.name),
                             KI18n.i18n("Delete plugin"), () => root.backend.deletePlugin(plugin.id), true)
            }
        }
    }
    SettingsConfirmation { id: deletion }

    Dialogs.FileDialog {
        id: archivePicker
        title: KI18n.i18n("Select a plugin file")
        nameFilters: [KI18n.i18n("Wunjo plugins (*.wmplugin *.zip)")]
        options: Dialogs.FileDialog.DontUseNativeDialog
        onAccepted: {
            root.backend.inspectArchive(selectedFile)
            if (root.backend.pendingImport.name)
                importDialog.open()
        }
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
        title: root.backend.pendingImport.replace ? KI18n.i18n("Replace plugin") : KI18n.i18n("Add plugin")
        standardButtons: Dialog.Ok | Dialog.Cancel
        onOpened: standardButton(Dialog.Ok).text = root.backend.pendingImport.replace ? KI18n.i18n("Replace plugin") : KI18n.i18n("Import")
        onAccepted: {
            root.backend.importPlugin()
            root.selectedTarget = ""
            search.clear()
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
                        text: KI18n.i18n("%1 %2", root.backend.pendingImport.name ?? "", root.backend.pendingImport.version ?? "")
                        textFormat: Text.PlainText
                        wrapMode: Text.Wrap
                        font.bold: true
                    }
                    Label {
                        Layout.fillWidth: true
                        visible: text.length > 0
                        text: root.backend.pendingImport.description ?? ""
                        textFormat: Text.PlainText
                        wrapMode: Text.Wrap
                    }
                    Repeater {
                        model: root.backend.pendingImport.fields ?? []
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
                        visible: !!root.backend.pendingImport.replace
                        warning: true
                        text: KI18n.i18n("The archive will replace the installed copy of this plugin.")
                    }
                }
            }
        }
    }
}
