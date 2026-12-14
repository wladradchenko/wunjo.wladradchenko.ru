// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Rectangle {
    id: root
    required property var controller
    required property var models
    property string current: "misc"
    property string error
    property bool closingAfterApply: false
    readonly property bool compact: width < 850
    readonly property string query: search.text.trim().toLowerCase()
    readonly property var pages: [
        {key: "misc", title: KI18n.i18n("Misc"), icon: "configure", item: misc},
        {key: "project", title: KI18n.i18n("Project Defaults"), icon: "project-defaults", item: project},
        {key: "proxy", title: KI18n.i18n("Proxy Clips"), icon: "transform-scale", item: proxy},
        {key: "timeline", title: KI18n.i18n("Timeline"), icon: "video-display", item: timeline},
        {key: "tools", title: KI18n.i18n("Tools"), icon: "tools", item: tools},
        {key: "environment", title: KI18n.i18n("Environment"), icon: "application-x-executable-script", item: environment},
        {key: "colors", title: KI18n.i18n("Colors and Markers"), icon: "color-management", item: colorsPage},
        {key: "appearance", title: KI18n.i18n("Appearance"), icon: "preferences-desktop-color", item: appearance},
        {key: "plugins", title: KI18n.i18n("Plugins"), icon: "plugins", item: plugins},
        {key: "playback", title: KI18n.i18n("Playback"), icon: "media-playback-start", item: playback},
        {key: "capture", title: KI18n.i18n("Capture"), icon: "media-record", item: capture},
        {key: "jog", title: KI18n.i18n("JogShuttle"), icon: "dialog-input-devices", item: jog},
        {key: "transcode", title: KI18n.i18n("Transcode"), icon: "edit-copy", item: transcode}
    ]
    readonly property var matches: query.length === 0 ? pages : pages.filter(page =>
        (page.title + "\n" + (page.item.searchText ?? "")).toLowerCase().includes(query))
    readonly property var active: matches.find(page => page.key === current) ?? matches[0]
    onQueryChanged: {
        const exact = pages.find(page => page.title.toLowerCase() === query)
        if (exact)
            current = exact.key
    }
    color: paletteColors.window
    SystemPalette { id: paletteColors }

    function select(key, option) {
        search.clear()
        current = key
        if (key === "capture" && option >= 0 && option < 3)
            capture.tab = option
        Qt.callLater(() => navigation.positionViewAtIndex(navigation.currentIndex, ListView.Contain))
    }

    function save(close) {
        closingAfterApply = close
        if (models.media.restartRequired)
            restart.open()
        else
            error = controller.apply(close, active?.key ?? current, false)
    }

    Connections {
        target: root.controller
        function onNavigate(page, option) { root.select(page, option) }
    }
    Shortcut {
        sequences: [StandardKey.Find]
        onActivated: {
            search.forceActiveFocus()
            search.selectAll()
        }
    }
    Keys.onEscapePressed: {
        if (search.text.length)
            search.clear()
        else
            controller.cancel()
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0
        ColumnLayout {
            Layout.minimumWidth: root.compact ? 158 : 204
            Layout.maximumWidth: Layout.minimumWidth
            Layout.fillHeight: true
            spacing: 6
            SettingsField {
                id: search
                Layout.margins: 8
                Layout.bottomMargin: 2
                placeholderText: KI18n.i18n("Search…")
                Accessible.name: placeholderText
                rightPadding: 30
                SettingsIconButton {
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    symbol: search.text.length ? "edit-clear" : "edit-find"
                    label: search.text.length ? KI18n.i18n("Clear") : search.placeholderText
                    onClicked: {
                        search.clear()
                        search.forceActiveFocus()
                    }
                }
                Keys.onDownPressed: navigation.forceActiveFocus()
            }
            ListView {
                id: navigation
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.leftMargin: 6
                Layout.rightMargin: 4
                clip: true
                spacing: 2
                model: root.matches
                currentIndex: root.matches.indexOf(root.active)
                keyNavigationEnabled: false
                Keys.onUpPressed: if (currentIndex > 0) root.current = root.matches[currentIndex - 1].key
                Keys.onDownPressed: if (currentIndex + 1 < count) root.current = root.matches[currentIndex + 1].key
                ScrollBar.vertical: ScrollBar { width: 8 }
                delegate: ItemDelegate {
                    id: entry
                    required property var modelData
                    width: navigation.width - 9
                    height: Math.max(37, implicitContentHeight + 12)
                    leftPadding: 9
                    rightPadding: 4
                    text: modelData.title
                    onClicked: root.current = modelData.key
                    background: Rectangle {
                        radius: 5
                        color: entry.ListView.isCurrentItem ? paletteColors.highlight : paletteColors.mid
                        opacity: entry.ListView.isCurrentItem ? 1 : entry.hovered ? 0.35 : 0
                    }
                    contentItem: RowLayout {
                        spacing: 9
                        Kirigami.Icon {
                            Layout.preferredWidth: 18
                            Layout.preferredHeight: 18
                            source: entry.modelData.icon
                            color: caption.color
                            isMask: true
                        }
                        Label {
                            id: caption
                            Layout.fillWidth: true
                            text: entry.text
                            color: entry.ListView.isCurrentItem ? paletteColors.highlightedText : paletteColors.windowText
                            wrapMode: Text.WordWrap
                        }
                    }
                }
            }
        }
        Rectangle { Layout.fillHeight: true; implicitWidth: 1; color: paletteColors.mid }
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0
            Label {
                Layout.leftMargin: 16
                Layout.preferredHeight: 46
                font.pixelSize: 20
                verticalAlignment: Text.AlignVCenter
                text: root.active?.title ?? KI18n.i18n("No results")
            }
            Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: paletteColors.mid }
            StackLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumWidth: 0
                Layout.minimumHeight: 0
                clip: true
                currentIndex: root.pages.indexOf(root.active)
                MiscSettings { id: misc; backend: root.models.misc; searchQuery: root.query }
                ProjectDefaultsSettings { id: project; backend: root.models.project; encodingProfiles: root.models.encoding; searchQuery: root.query }
                ProxySettings { id: proxy; backend: root.models.proxy; encodingProfiles: root.models.encoding; searchQuery: root.query }
                TimelineSettings { id: timeline; backend: root.models.timeline; searchQuery: root.query }
                ToolsSettings { id: tools; backend: root.models.tools; searchQuery: root.query }
                EnvironmentSettings { id: environment; backend: root.models.environment; searchQuery: root.query }
                ColorsSettings { id: colorsPage; backend: root.models.colors }
                AppearanceSettings {
                    id: appearance
                    backend: root.models.appearance
                    readonly property string searchText: KI18n.i18n("Theme") + " " + KI18n.i18n("Primary color")
                }
                PluginsSettings {
                    id: plugins
                    backend: root.models.plugins
                    readonly property string searchText: backend.entries.map(item => item.name).join("\n")
                }
                PlaybackSettings { id: playback; backend: root.models.media }
                CaptureSettings { id: capture; backend: root.models.media; encodingProfiles: root.models.encoding; searchQuery: root.query }
                JogSettings { id: jog; backend: root.models.jog }
                TranscodeSettings { id: transcode; backend: root.models.transcode }
            }
            Label {
                visible: root.error.length > 0
                text: root.error
                Layout.fillWidth: true
                Layout.margins: 8
                wrapMode: Text.WordWrap
            }
            Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: paletteColors.mid }
            RowLayout {
                Layout.fillWidth: true
                Layout.margins: 9
                spacing: 6
                SettingsActionButton {
                    text: KI18n.i18n("Help")
                    icon.name: root.compact ? "" : "help-contents"
                    onClicked: root.controller.showHelp()
                }
                SettingsActionButton {
                    text: KI18n.i18n("Restore Defaults")
                    icon.name: root.compact ? "" : "document-revert"
                    enabled: !root.controller.atDefaults
                    onClicked: root.controller.restoreDefaults()
                }
                Item { Layout.fillWidth: true }
                SettingsActionButton {
                    text: KI18n.i18n("Apply")
                    icon.name: root.compact ? "" : "dialog-ok-apply"
                    enabled: root.controller.modified
                    onClicked: root.save(false)
                }
                SettingsActionButton {
                    text: KI18n.i18n("Cancel")
                    icon.name: root.compact ? "" : "dialog-cancel"
                    onClicked: root.controller.cancel()
                }
                SettingsActionButton {
                    text: KI18n.i18n("OK")
                    icon.name: root.compact ? "" : "dialog-ok"
                    onClicked: root.save(true)
                }
            }
        }
    }

    Dialog {
        id: restart
        anchors.centerIn: parent
        width: Math.min(root.width - 32, 420)
        title: KI18n.i18n("Restart Wunjo")
        modal: true
        focus: true
        standardButtons: Dialog.Ok | Dialog.Cancel
        contentItem: Label {
            wrapMode: Text.WordWrap
            text: KI18n.i18n("Wunjo must be restarted to change this setting")
        }
        onAccepted: root.error = root.controller.apply(root.closingAfterApply, root.active?.key ?? root.current, true)
        onRejected: root.models.media.revertGpu()
    }
}
