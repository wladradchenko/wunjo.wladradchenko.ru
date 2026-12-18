/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-FileCopyrightText: 2025 Jean-Baptiste Mardelle <jb@kdenlive.org>

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Window

import org.kde.ki18n
import org.kde.kirigami as Kirigami
import online.wunjo.make

Window {
    id: splash
    palette: EditorPalette {}
    property string version
    property var urls: []
    property var fileNames: []
    property var fileDates: []
    property var profileIds: []
    property var profileNames: []
    property var horizontalModel: [{value: "3840x2160x709x1x1x16x9", text: KI18n.i18n("4K UHD 3840x2160")}, {value: "4096x2160x709x1x1x256x135", text: KI18n.i18n("4K DCI 4096x2160")}, {value: "2560x1440x709x1x1x16x9", text: KI18n.i18n("2.5K QHD 2560x1440")}, {value: "1920x1080x709x1x1x16x9", text: KI18n.i18n("Full HD 1920x1080")}, {value: "1280x720x709x1x1x16x9", text: KI18n.i18n("HD 1280x720")}, {value: "720x480x601x32x27x16x9", text: KI18n.i18n("SD NTSC Wide 720x480")}, {value: "720x480x601x8x9x4x3", text: KI18n.i18n("SD NTSC 720x480")}, {value: "720x576x601x64x45x16x9", text: KI18n.i18n("SD PAL Wide 720x576")}, {value: "720x576x601x16x15x4x3", text: KI18n.i18n("SD PAL 720x576")}]
    property var verticalModel: [{value: "1080x1920x709x1x1x9x16", text: KI18n.i18n("Full HD 1080x1920")}, {value: "720x1280x709x1x1x9x16", text: KI18n.i18n("HD 720x1280")}]
    property var horizontalFpsModel: [{value: "24000/1001", text: KI18n.i18n("23.98 fps")},
        {value: "24", text: KI18n.i18n("24 fps")}, {value: "25", text: KI18n.i18n("25 fps")}, {value: "30000/1001", text: KI18n.i18n("29.97 fps")}, {value: "30", text: KI18n.i18n("30 fps")}, {value: "50", text: KI18n.i18n("50 fps")}, {value: "60000/1001", text: KI18n.i18n("59.94 fps")}, {value: "60", text: KI18n.i18n("60 fps")}]
    property var verticalFpsModel: [{value: "25", text: KI18n.i18n("25 fps")}, {value: "30", text: KI18n.i18n("30 fps")}, {value: "60", text: KI18n.i18n("60 fps")}]
    property bool firstRun: true
    property bool crashRecovery: false
    property bool actionsEnabled: false
    property bool wasUpgraded: false
    property bool palFps: true

    signal timeout()
    signal openBlank()
    signal openOtherFile()
    signal closeApp()
    signal switchPalette(bool dark)
    signal openFile(string url)
    signal openLink(string url)
    signal firstStart(string resolution, string fps, bool interlaced, int vTracks, int aTracks)
    signal openTemplate(string templateId)
    signal showWelcome(bool show)
    signal resetConfig()
    signal clearHistory()
    signal clearProfiles()
    signal forgetFile(string url)
    signal forgetProfile(string id)

    signal openTool(string target, string plugin, string generator)
    property var tools: []
    property bool starting: false
    property string progress
    property int page: 0
    readonly property bool compact: width < 980
    readonly property string query: search.text.trim().toLowerCase()
    readonly property string projectLabel: KI18n.i18n("Open Recent")
    readonly property string profileLabel: KI18n.i18n("New From Profile")
    readonly property string pluginLabel: KI18n.i18n("Plugins")
    readonly property var categories: [KI18n.i18n("Overview"), KI18n.i18n("Video"), KI18n.i18n("Images"), KI18n.i18n("Audio")]
    readonly property var pages: [categories[0], KI18n.i18n("My Projects"), profileLabel, pluginLabel]
    property int category: 0
    // Generator IDs are defined by the plugin manifests. Unknown generators
    // remain accessible in search and the complete plugin list.
    readonly property var kinds: ({
        "text-to-video": 1, "image-to-video": 1, "frames-to-video": 1, "reference-to-video": 1,
        "text-to-image": 2, "reference-to-image": 2,
        "voiceover": 3, "speech": 3, "music": 3, "sound-effects": 3
    })
    readonly property var generators: {
        const cards = new Map()
        for (const tool of tools) {
            if (tool.generator && !cards.has(tool.generator)) cards.set(tool.generator, tool)
        }
        return cards
    }
    function generator(id, label) {
        return generators.get(id) ?? {
            target: "generator", category: kinds[id],
            name: label, group: KI18n.i18n("Browse plugins"), symbol: "plugins"
        }
    }
    readonly property var videoTask: generator("text-to-video", KI18n.i18n("Text to video"))
    readonly property var imageTask: generator("text-to-image", KI18n.i18n("Image from text"))
    readonly property var voiceTask: generators.get("voiceover") ?? generator("speech", KI18n.i18n("Voiceover"))
    readonly property var musicTask: generator("music", KI18n.i18n("Music"))
    readonly property var transcription: ({
        name: KI18n.i18n("Speech To Text"), group: categories[3], target: "audio", symbol: "waveform"
    })
    readonly property var featured: [
        {task: generator("image-to-video", KI18n.i18n("Video from a frame")), image: "falls"},
        {task: transcription, image: "portrait"},
        {task: generator("reference-to-image", KI18n.i18n("Image from references")), image: "coast"},
        {task: generator("sound-effects", KI18n.i18n("Sound effects")), image: "night"}
    ]
    readonly property var missing: [videoTask, imageTask, voiceTask, musicTask]
        .concat(featured.map(entry => entry.task)).filter(task => task.category)
    readonly property var projects: urls.map((url, i) => ({
        name: fileNames[i], group: fileDates[i], key: url, type: 1, symbol: "video-mlt-playlist"
    }))
    readonly property var profiles: profileIds.map((id, i) => ({
        name: profileNames[i] || id, group: id, key: id, type: 2, symbol: "video-display"
    }))
    readonly property var tasks: [
        transcription,
        {name: KI18n.i18n("Object Detection"), group: KI18n.i18n("Video"), target: "video", symbol: "video"},
        {name: KI18n.i18n("MCP"), group: KI18n.i18n("Agent"), plugin: "built-in:mcp", symbol: "tools-wizard"}
    ].concat(tools, missing)
    readonly property var groups: [
        {title: projectLabel, items: projects, clear: KI18n.i18n("Clear History of Recent Projects")},
        {title: profileLabel, items: profiles, clear: KI18n.i18n("Clear History of Recent Profiles")},
        {title: pluginLabel, items: tasks, clear: ""}
    ]
    readonly property bool overview: !query && page === 0 && category === 0
    readonly property color muted: Qt.tint(palette.window, Qt.alpha(palette.windowText, 0.68))
    title: KI18n.i18n("Wunjo Make")
    visible: true
    modality: Qt.WindowModal
    minimumWidth: Math.min(720, Screen.desktopAvailableWidth)
    minimumHeight: Math.min(500, Screen.desktopAvailableHeight)
    width: Math.min(firstRun ? 990 : 1200, Screen.desktopAvailableWidth - 36)
    height: Math.min(firstRun ? 655 : 852, Screen.desktopAvailableHeight - 60)
    x: Math.max(0, (Screen.width - width) / 2)
    y: Math.max(0, (Screen.height - height) / 2)
    onClosing: event => {
        event.accepted = false
        if (!starting && actionsEnabled) closeApp()
    }

    function fade() { hide() }
    function enableActions() { actionsEnabled = true }
    function displayProgress(message) { progress = message }
    readonly property var visibleGroups: groups.map((group, index) => results(index))
    function results(index) {
        if (page && page !== index + 1) return []
        if (overview && index === 2) return []
        if (category) {
            if (index !== 2) return []
            const target = category === 1 ? "video" : category === 3 ? "audio" : "image"
            return tasks.filter(item => {
                const kind = item.category || kinds[item.generator]
                return kind ? kind === category : item.target === target || item.targets?.includes(target)
            })
        }
        if (!query) return groups[index].items
        return groups[index].items.filter(entry =>
            [entry.name, entry.group, entry.key, entry.targets, groups[index].title].join(" ").toLowerCase().includes(query))
    }
    function navigate(index, filter = 0) {
        category = filter
        page = index
        search.clear()
        scroll.contentY = 0
    }
    function moveResult(step) {
        const buttons = []
        const collect = section => {
            for (let j = 0; j < section.buttons.count; ++j)
                buttons.push(section.buttons.itemAt(j))
        }
        for (let i = 0; i < sections.count; ++i)
            collect(sections.itemAt(i))
        const next = buttons.indexOf(activeFocusItem) + step
        if (next < 0) {
            search.forceActiveFocus()
            scroll.contentY = 0
        } else if (next < buttons.length) {
            const button = buttons[next]
            button.forceActiveFocus(Qt.TabFocusReason)
            const top = button.mapToItem(scroll.contentItem, 0, 0).y
            scroll.contentY = Math.max(0, Math.min(top - 6, Math.max(scroll.contentY, top + button.height + 6 - scroll.height)))
            scroll.returnToBounds()
        }
    }
    function launch(item) {
        if (starting || !actionsEnabled) return
        starting = true
        if (item.type === 1) openFile(item.key)
        else if (item.type === 2) openTemplate(item.key)
        else if (item.type === 3) openOtherFile()
        else if (item.type === 4) openBlank()
        else openTool(item.target || "", item.plugin || "", item.generator || "")
    }
    function forget(item) {
        const remove = (list, i) => list.filter((value, index) => index !== i)
        if (item.type === 1) {
            const i = urls.indexOf(item.key)
            forgetFile(item.key)
            urls = remove(urls, i)
            fileDates = remove(fileDates, i)
            fileNames = remove(fileNames, i)
        } else {
            const i = profileIds.indexOf(item.key)
            forgetProfile(item.key)
            profileIds = remove(profileIds, i)
            profileNames = remove(profileNames, i)
        }
    }
    function beginSetup() {
        if (starting || !actionsEnabled) return
        starting = true
        firstStart(profileCombo.currentValue, fpsCombo.currentValue,
                   !portrait.checked && (profileCombo.sdProfile || interlaced.checked), vTracks.value, aTracks.value)
        hide()
    }
    Shortcut { sequences: [StandardKey.Quit]; enabled: splash.actionsEnabled && !splash.starting; onActivated: splash.closeApp() }
    Shortcut { sequences: [StandardKey.Open]; enabled: !splash.firstRun; onActivated: splash.launch({type: 3}) }
    Shortcut { sequences: [StandardKey.New]; enabled: !splash.firstRun; onActivated: splash.launch({type: 2, key: ""}) }
    Shortcut { sequences: [StandardKey.Find, "Ctrl+K"]; enabled: !splash.firstRun; onActivated: { search.forceActiveFocus(); search.selectAll() } }
    Shortcut {
        sequences: [StandardKey.Cancel]
        onActivated: {
            if (splash.firstRun) splash.beginSetup()
            else if (splash.page || splash.category || search.text.length) splash.navigate(0)
            else splash.launch({type: 4})
        }
    }

    color: palette.window
    component Surface: Rectangle {
        radius: 7
        color: Qt.tint(splash.palette.window, Qt.alpha(splash.palette.windowText, 0.045))
        border.color: Qt.alpha(splash.palette.windowText, 0.09)
    }
    component Glyph: Kirigami.Icon {
        implicitWidth: 18
        implicitHeight: 18
        isMask: true
        color: splash.palette.windowText
    }
    component SectionTitle: Label {
        font.pixelSize: 21
        font.weight: Font.DemiBold
        wrapMode: Text.Wrap
    }
    component Tile: AbstractButton {
        id: tile
        required property string symbol
        required property var task
        required property string description
        ToolTip.visible: hovered && ToolTip.text.length > 0
        ToolTip.text: task.group || ""
        ToolTip.delay: 400
        onClicked: splash.launch(task)
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumWidth: 0
        hoverEnabled: true
        padding: splash.compact ? 12 : 18
        background: Surface {
            border.color: tile.visualFocus || tile.hovered ? splash.palette.link : Qt.alpha(splash.palette.windowText, 0.10)
            color: Qt.tint(splash.palette.window, tile.hovered ? Qt.alpha(splash.palette.link, 0.09) : Qt.alpha(splash.palette.windowText, 0.045))
        }
        contentItem: ColumnLayout {
            spacing: 4
            Rectangle {
                implicitWidth: splash.compact ? 32 : 39
                implicitHeight: implicitWidth
                radius: 6
                color: Qt.alpha(splash.palette.link, tile.hovered ? 0.22 : 0.13)
                Glyph { anchors.centerIn: parent; source: tile.symbol; color: splash.palette.link }
            }
            Item { Layout.fillHeight: true; implicitHeight: 8 }
            Label {
                Layout.fillWidth: true
                text: tile.text
                font.pixelSize: splash.compact ? 15 : 17
                font.weight: Font.DemiBold
                wrapMode: Text.Wrap
            }
            Label {
                Layout.fillWidth: true
                text: tile.description
                font.pixelSize: 13
                color: splash.muted
                wrapMode: Text.Wrap
            }
        }
    }
    component Notice: Frame {
        Layout.fillWidth: true
        visible: splash.crashRecovery || splash.wasUpgraded
        padding: 12
        background: Surface {}
        contentItem: RowLayout {
            Label {
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                text: splash.crashRecovery ? KI18n.i18n("Wunjo crashed on last start. Reset config and restart?")
                    : KI18n.i18n("Wunjo was upgraded. If you like it, consider <a href=\"%1\">getting involved</a> or help <a href=\"%2\">funding</a>.",
                                 "https://github.com/wladradchenko/wunjo.wladradchenko.ru/discussions", "https://www.patreon.com/wladradchenko")
                onLinkActivated: link => splash.openLink(link)
            }
            SettingsActionButton {
                text: splash.crashRecovery ? KI18n.i18n("Reset") : KI18n.i18n("What's New")
                onClicked: splash.crashRecovery ? splash.resetConfig()
                    : splash.openLink("https://wunjo.online/news/releases/" + splash.version + "?mtm_campaign=wunjo_inapp&mtm_kwd=splash_upgraded_notes&mtm_content=" + splash.version)
            }
        }
    }

    RowLayout {
        anchors.fill: parent
        visible: !splash.firstRun
        enabled: splash.actionsEnabled && !splash.starting
        spacing: 0
        Rectangle {
            Layout.preferredWidth: 50
            Layout.fillHeight: true
            color: splash.palette.window
            Rectangle {
                anchors.right: parent.right
                height: parent.height
                width: 1
                color: Qt.alpha(splash.palette.windowText, 0.10)
            }
            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 6
                spacing: 4
                component RailButton: SettingsIconButton {
                    id: railButton
                    implicitWidth: 38
                    implicitHeight: 38
                    symbolSize: 19
                    background: Rectangle {
                        radius: 6
                        color: railButton.checked ? Qt.alpha(splash.palette.link, 0.16)
                             : railButton.hovered ? Qt.alpha(splash.palette.windowText, 0.08) : "transparent"
                        border.color: railButton.visualFocus ? splash.palette.link : "transparent"
                    }
                    contentItem: Glyph {
                        source: railButton.symbol
                        color: railButton.checked ? splash.palette.link : splash.palette.windowText
                    }
                }
                RailButton {
                    label: splash.title
                    symbol: "qrc:/pics/logo-mark-white.svg"
                    onClicked: splash.navigate(0)
                }
                Repeater {
                    model: ["view-grid", "folder", "video-mlt-playlist", "plugins"]
                    delegate: RailButton {
                        required property int index
                        required property string modelData
                        symbol: modelData
                        label: splash.pages[index]
                        checked: splash.page === index
                        onClicked: splash.navigate(index)
                    }
                }
                RailButton {
                    label: KI18n.i18n("Chat")
                    symbol: "tools-wizard"
                    onClicked: splash.launch({target: "chat"})
                }
                Item { Layout.fillHeight: true }
                RailButton {
                    symbol: "document-new"
                    label: KI18n.i18n("New Project…")
                    onClicked: splash.launch({type: 2, key: ""})
                }
                RailButton {
                    symbol: "folder-open"
                    label: KI18n.i18n("Open Project…")
                    onClicked: splash.launch({type: 3})
                }
                RailButton {
                    symbol: "help-contents"
                    label: KI18n.i18n("Check Online Documentation")
                    onClicked: splash.openLink("https://docs.wunjo.online/make/")
                }
            }
        }
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumWidth: 0
            Layout.topMargin: splash.compact ? 12 : 22
            Layout.bottomMargin: 8
            Layout.leftMargin: Math.max(splash.compact ? 14 : 32, (splash.width - 1550) / 2)
            Layout.rightMargin: Layout.leftMargin - 8
            spacing: 12
            RowLayout {
                Layout.rightMargin: 10
                spacing: 14
                SettingsField {
                    id: search
                    objectName: "welcomeSearch"
                    focus: !splash.firstRun
                    Layout.preferredHeight: 42
                    leftPadding: 42
                    rightPadding: 65
                    placeholderText: KI18n.i18n("Search projects, tasks and plugins")
                    Accessible.name: placeholderText
                    background: Rectangle {
                        radius: 6
                        color: Qt.alpha(splash.palette.windowText, 0.055)
                        border.color: search.activeFocus ? splash.palette.link : Qt.alpha(splash.palette.windowText, 0.09)
                    }
                    Glyph { x: 16; anchors.verticalCenter: parent.verticalCenter; source: "search"; color: splash.muted }
                    Label {
                        visible: !search.text.length
                        anchors.right: parent.right
                        anchors.rightMargin: 16
                        anchors.verticalCenter: parent.verticalCenter
                        text: "Ctrl K"
                        font.pixelSize: 12
                        color: splash.muted
                    }
                    SettingsIconButton {
                        visible: search.text.length > 0
                        anchors.right: parent.right
                        anchors.rightMargin: 6
                        anchors.verticalCenter: parent.verticalCenter
                        label: KI18n.i18n("Clear search")
                        symbol: "edit-clear"
                        onClicked: search.clear()
                    }
                    onTextChanged: {
                        if (text.length) {
                            splash.page = 0
                            splash.category = 0
                        }
                        scroll.contentY = 0
                    }
                    Keys.onDownPressed: splash.moveResult(1)
                    onAccepted: {
                        if (!splash.query) return
                        for (let i = 0; i < splash.groups.length; ++i) {
                            const rows = splash.visibleGroups[i]
                            if (rows.length) {
                                splash.launch(rows[0])
                                return
                            }
                        }
                    }
                }
                SettingsActionButton {
                    highlighted: true
                    text: KI18n.i18n("Open editor")
                    icon.name: "go-next"
                    onClicked: splash.launch({type: 4})
                }
            }
            Notice {}
            Flickable {
                id: scroll
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumHeight: 0
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                contentHeight: pages.implicitHeight + 12
                ScrollBar.vertical: ScrollBar { width: 7 }
                ColumnLayout {
                    id: pages
                    x: 3
                    width: Math.max(0, scroll.width - 14)
                    spacing: splash.compact ? 14 : 20
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Flow {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            spacing: 5
                            Repeater {
                                model: splash.categories
                                delegate: SettingsActionButton {
                                    required property int index
                                    required property string modelData
                                    text: modelData
                                    implicitWidth: implicitContentWidth + 26
                                    checked: !splash.page && splash.category === index
                                    flat: !checked
                                    onClicked: splash.navigate(0, index)
                                }
                            }
                        }
                        SettingsActionButton {
                            text: splash.pages[1]
                            icon.name: "folder"
                            flat: !checked
                            checked: splash.page === 1
                            onClicked: splash.navigate(1)
                        }
                    }
                    Flow {
                        visible: splash.page === 1
                        Layout.fillWidth: true
                        spacing: 8
                        SettingsActionButton {
                            text: KI18n.i18n("New Project…")
                            icon.name: "document-new"
                            onClicked: splash.launch({type: 2, key: ""})
                        }
                        SettingsActionButton {
                            text: KI18n.i18n("Open Project…")
                            icon.name: "folder-open"
                            onClicked: splash.launch({type: 3})
                        }
                    }
                    GridLayout {
                        Layout.fillWidth: true
                        visible: splash.overview
                        columns: width < 780 ? 1 : 2
                        rowSpacing: 12
                        columnSpacing: 14
                        WelcomeCover {
                            id: hero
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredWidth: 520
                            Layout.minimumWidth: 0
                            Layout.preferredHeight: pages.width < 780 ? 215 : Math.min(430, pages.width * 0.28)
                            Layout.minimumHeight: headline.implicitHeight + 88
                            Label {
                                x: 20
                                y: 20
                                text: splash.projects.length ? splash.pages[1] : splash.profileLabel
                                font.weight: Font.DemiBold
                                font.pixelSize: 12
                                color: "white"
                                padding: 5
                                leftPadding: 12
                                rightPadding: 12
                                background: Rectangle { radius: 6; color: "#990d1015" }
                            }
                            ColumnLayout {
                                id: headline
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.bottom: parent.bottom
                                anchors.margins: 22
                                spacing: 8
                                Label {
                                    Layout.fillWidth: true
                                    font.pixelSize: splash.compact ? 26 : 35
                                    font.weight: Font.Bold
                                    textFormat: Text.PlainText
                                    color: "white"
                                    text: splash.projects.length ? String(splash.projects[0].name).replace(/\.wmproj$/i, "") : splash.title
                                    elide: Text.ElideMiddle
                                    ToolTip.text: splash.projects[0]?.key ?? ""
                                    ToolTip.visible: coverHover.hovered && splash.projects.length > 0
                                    HoverHandler { id: coverHover }
                                }
                                Label {
                                    Layout.fillWidth: true
                                    wrapMode: Text.Wrap
                                    textFormat: Text.PlainText
                                    color: "#edffffff"
                                    font.pixelSize: 13
                                    text: splash.projects[0]?.group || splash.profiles[0]?.name || splash.version
                                }
                                SettingsActionButton {
                                    Layout.topMargin: 6
                                    id: openCover
                                    text: splash.projects.length ? KI18n.i18n("Open") : KI18n.i18n("New Project…")
                                    icon.name: splash.projects.length ? "media-playback-start" : "list-add"
                                    palette.buttonText: "white"
                                    background: Rectangle { radius: 6; color: openCover.hovered || openCover.visualFocus ? "#dc14161b" : "#9914161b"; border.color: "#66ffffff" }
                                    onClicked: splash.launch(splash.projects[0] || splash.profiles[0] || {type: 2, key: ""})
                                }
                            }
                        }
                        GridLayout {
                            Layout.preferredWidth: 500
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.minimumWidth: 0
                            columns: 2
                            rowSpacing: 12
                            columnSpacing: 12
                            Tile {
                                objectName: "welcomeVideo"
                                symbol: "video"
                                text: splash.categories[1]
                                task: splash.videoTask
                                description: KI18n.i18n("Create a video from a description")
                            }
                            Tile {
                                symbol: "image-x-generic"
                                text: splash.categories[2]
                                task: splash.imageTask
                                description: KI18n.i18n("Describe the scene you want to create")
                            }
                            Tile {
                                symbol: "waveform"
                                text: KI18n.i18n("Voiceover")
                                task: splash.voiceTask
                                description: KI18n.i18n("Turn text into speech")
                            }
                            Tile {
                                symbol: "audio-x-generic"
                                text: KI18n.i18n("Music")
                                task: splash.musicTask
                                description: KI18n.i18n("Create music for your video")
                            }
                        }
                    }
                    Frame {
                        Layout.fillWidth: true
                        visible: splash.overview
                        padding: 12
                        horizontalPadding: 18
                        background: Surface {}
                        contentItem: RowLayout {
                            spacing: 14
                            Glyph { source: "qrc:/pics/logo-mark-white.svg"; Layout.preferredWidth: 26; Layout.preferredHeight: 26 }
                            Label { text: splash.title; font.weight: Font.DemiBold }
                            Label { Layout.fillWidth: true; text: KI18n.i18n("Describe your edit in your own words"); color: splash.muted; wrapMode: Text.Wrap }
                            SettingsActionButton {
                                text: KI18n.i18n("Open chat")
                                icon.name: "go-next"
                                highlighted: true
                                onClicked: splash.launch({target: "chat"})
                            }
                        }
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        visible: splash.overview
                        SectionTitle { Layout.fillWidth: true; text: KI18n.i18n("Popular tasks") }
                        SettingsActionButton {
                            flat: true
                            text: splash.pluginLabel
                            icon.name: "plugins"
                            onClicked: splash.navigate(3)
                        }
                    }
                    GridLayout {
                        Layout.fillWidth: true
                        visible: splash.overview
                        columns: width >= 840 ? 4 : 2
                        columnSpacing: 12
                        rowSpacing: 12
                        uniformCellWidths: true
                        Repeater {
                            model: splash.featured
                            delegate: AbstractButton {
                                id: feature
                                required property var modelData
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                Layout.minimumWidth: 0
                                text: modelData.task.name
                                hoverEnabled: true
                                onClicked: splash.launch(modelData.task)
                                contentItem: ColumnLayout {
                                    spacing: 6
                                    WelcomeCover {
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: width * 0.54
                                        focusY: 0.5
                                        source: "qrc:/pics/welcome-" + feature.modelData.image + ".webp"
                                        shaded: false
                                        Rectangle {
                                            anchors.fill: parent
                                            color: "transparent"
                                            visible: feature.hovered || feature.visualFocus
                                            radius: parent.radius
                                            border.color: splash.palette.link
                                            border.width: 2
                                        }
                                    }
                                    Label {
                                        Layout.fillWidth: true
                                        text: feature.text
                                        textFormat: Text.PlainText
                                        wrapMode: Text.Wrap
                                        font.weight: Font.DemiBold
                                    }
                                    Label {
                                        Layout.fillWidth: true
                                        text: feature.modelData.task.group
                                        color: splash.muted
                                        textFormat: Text.PlainText
                                        font.pixelSize: 12
                                        wrapMode: Text.Wrap
                                    }
                                }
                            }
                        }
                    }
                    Label {
                        Layout.fillWidth: true
                        visible: !splash.overview && !splash.visibleGroups.some(rows => rows.length)
                        text: KI18n.i18n("No results")
                        horizontalAlignment: Text.AlignHCenter
                        padding: 28
                    }
                    Repeater {
                        id: sections
                        model: splash.groups
                        delegate: ColumnLayout {
                            id: section
                            readonly property alias buttons: entries
                            required property var modelData
                            required property int index
                            readonly property var rows: splash.visibleGroups[index] ?? []
                            Layout.fillWidth: true
                            visible: rows.length > 0
                            spacing: 10
                            RowLayout {
                                Layout.fillWidth: true
                                SectionTitle { Layout.fillWidth: true; text: section.modelData.title }
                                SettingsIconButton {
                                    visible: section.index !== 2
                                    symbol: "edit-delete"
                                    label: section.modelData.clear
                                    onClicked: {
                                        if (section.index === 0) {
                                            splash.clearHistory()
                                            splash.urls = []
                                            splash.fileDates = []
                                            splash.fileNames = []
                                        } else {
                                            splash.clearProfiles()
                                            splash.profileIds = []
                                            splash.profileNames = []
                                        }
                                    }
                                }
                                SettingsActionButton {
                                    visible: section.index === 2
                                    text: splash.pluginLabel
                                    icon.name: "plugins"
                                    flat: true
                                    onClicked: splash.launch({})
                                }
                            }
                            Flow {
                                id: cards
                                Layout.fillWidth: true
                                spacing: 10
                                readonly property int columns: Math.max(1, Math.min(4, Math.floor(width / 245)))
                                Repeater {
                                    id: entries
                                    model: section.rows
                                    delegate: AbstractButton {
                                        id: row
                                        Keys.onDownPressed: splash.moveResult(1)
                                        Keys.onUpPressed: splash.moveResult(-1)
                                        Keys.onReturnPressed: click()
                                        Keys.onEnterPressed: click()
                                        required property var modelData
                                        text: modelData.name || ""
                                        Accessible.name: text
                                        width: Math.floor((cards.width - (cards.columns - 1) * cards.spacing) / cards.columns)
                                        height: Math.max(76, implicitContentHeight + 22)
                                        padding: 12
                                        hoverEnabled: true
                                        ToolTip.visible: hovered && !remove.hovered
                                        ToolTip.text: modelData.key || text
                                        ToolTip.delay: 500
                                        background: Surface {
                                            radius: 7
                                            border.color: row.hovered || row.visualFocus ? splash.palette.link : Qt.alpha(splash.palette.windowText, 0.07)
                                        }
                                        contentItem: RowLayout {
                                            spacing: 10
                                            Rectangle {
                                                implicitWidth: 37
                                                implicitHeight: 37
                                                radius: 6
                                                color: Qt.alpha(splash.palette.link, 0.11)
                                                Glyph {
                                                    anchors.centerIn: parent
                                                    color: splash.palette.link
                                                    source: row.modelData.symbol || (row.modelData.generator ? "tools-wizard" : "plugins")
                                                }
                                            }
                                            ColumnLayout {
                                                spacing: 3
                                                Layout.fillWidth: true
                                                Layout.minimumWidth: 0
                                                Label {
                                                    Layout.fillWidth: true
                                                    Layout.minimumWidth: 0
                                                    text: row.text
                                                    textFormat: Text.PlainText
                                                    font.weight: Font.DemiBold
                                                    wrapMode: Text.Wrap
                                                    maximumLineCount: 2
                                                    elide: Text.ElideRight
                                                }
                                                Label {
                                                    Layout.fillWidth: true
                                                    Layout.minimumWidth: 0
                                                    text: row.modelData.group || splash.pluginLabel
                                                    textFormat: Text.PlainText
                                                    font.pixelSize: 12
                                                    color: splash.muted
                                                    elide: Text.ElideMiddle
                                                }
                                            }
                                            SettingsIconButton {
                                                id: remove
                                                visible: section.index !== 2
                                                implicitWidth: 24
                                                symbol: "window-close"
                                                symbolSize: 14
                                                label: section.index === 0 ? KI18n.i18n("Remove file from list") : KI18n.i18n("Remove profile from list")
                                                opacity: hovered || visualFocus ? 1 : 0.54
                                                onClicked: splash.forget(row.modelData)
                                            }
                                        }
                                        onClicked: splash.launch(modelData)
                                    }
                                }
                            }
                        }
                    }
                    Flow {
                        Layout.fillWidth: true
                        spacing: 12
                        Label {
                            text: KI18n.i18n("Help us make Wunjo even better")
                            color: splash.muted
                            topPadding: 7
                        }
                        SettingsActionButton {
                            text: KI18n.i18n("Contribute…")
                            icon.name: "user-group-new"
                            flat: true
                            onClicked: splash.openLink("https://github.com/wladradchenko/wunjo.wladradchenko.ru/discussions")
                        }
                        SettingsActionButton {
                            text: KI18n.i18n("Community")
                            icon.name: "donate"
                            flat: true
                            onClicked: splash.openLink("https://www.patreon.com/wladradchenko")
                        }
                    }
                }
            }
            RowLayout {
                Layout.fillWidth: true
                CheckBox {
                    text: KI18n.i18n("Show on Startup")
                    checked: true
                    onToggled: splash.showWelcome(checked)
                }
                Item { Layout.fillWidth: true }
                Label { text: splash.title + " " + splash.version; color: splash.muted; font.pixelSize: 12 }
            }
        }
    }

    RowLayout {
        anchors.fill: parent
        anchors.margins: splash.compact ? 14 : 28
        spacing: 20
        visible: splash.firstRun
        enabled: splash.actionsEnabled && !splash.starting
        WelcomeCover {
            visible: splash.width > 830
            Layout.fillWidth: true
            Layout.fillHeight: true
            Label {
                anchors.left: parent.left
                anchors.bottom: parent.bottom
                anchors.margins: 24
                color: "white"
                text: splash.title
                font.pixelSize: 32
                font.weight: Font.Bold
            }
        }
        Frame {
            Layout.preferredWidth: 530
            Layout.fillWidth: splash.width <= 830
            Layout.fillHeight: true
            padding: 22
            background: Surface {}
            contentItem: Flickable {
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                contentHeight: setup.implicitHeight
                ScrollBar.vertical: ScrollBar { width: 7 }
                ColumnLayout {
                    id: setup
                    width: parent.width - 10
                    spacing: 13
                    SectionTitle {
                        Layout.fillWidth: true
                        text: KI18n.i18n("<h3>Welcome to Wunjo Quick Setup</h3>").replace(/<\/?h3>/g, "")
                        font.pixelSize: 22
                    }
                    Notice {}
                    CheckBox {
                        enabled: !splash.crashRecovery
                        text: KI18n.i18n("Always Use Dark Color Theme")
                        checked: splash.palette.window.hslLightness < 0.5
                        onToggled: splash.switchPalette(checked)
                    }
                    Label { Layout.fillWidth: true; text: KI18n.i18n("<b>Default Project Profile</b>"); wrapMode: Text.Wrap }
                    RowLayout {
                        id: orientations
                        Layout.fillWidth: true
                        property var resolutions: [3, 0]
                        property var rates: [splash.palFps ? 2 : 0, splash.palFps ? 0 : 1]
                        function choose(vertical) {
                            const i = vertical ? 1 : 0
                            portrait.checked = vertical
                            landscape.checked = !vertical
                            profileCombo.currentIndex = resolutions[i]
                            fpsCombo.currentIndex = rates[i]
                        }
                        SettingsActionButton {
                            id: landscape
                            Layout.fillWidth: true
                            text: KI18n.i18n("Horizontal")
                            checked: true
                            onClicked: orientations.choose(false)
                        }
                        SettingsActionButton {
                            id: portrait
                            objectName: "portraitProfile"
                            Layout.fillWidth: true
                            text: KI18n.i18n("Vertical")
                            onClicked: orientations.choose(true)
                        }
                    }
                    GridLayout {
                        columns: 2
                        Layout.fillWidth: true
                        columnSpacing: 16
                        rowSpacing: 10
                        Label { text: KI18n.i18n("Resolution") }
                        EditorComboBox {
                            id: profileCombo
                            Layout.fillWidth: true
                            model: portrait.checked ? splash.verticalModel : splash.horizontalModel
                            textRole: "text"
                            valueRole: "value"
                            readonly property bool sdProfile: !portrait.checked && /^720x(480|576)x/.test(String(currentValue))
                            Component.onCompleted: currentIndex = orientations.resolutions[0]
                            onActivated: index => orientations.resolutions[portrait.checked ? 1 : 0] = index
                        }
                        Label { text: KI18n.i18n("Frame Rate") }
                        EditorComboBox {
                            id: fpsCombo
                            Layout.fillWidth: true
                            model: portrait.checked ? splash.verticalFpsModel : splash.horizontalFpsModel
                            textRole: "text"
                            valueRole: "value"
                            Component.onCompleted: currentIndex = orientations.rates[0]
                            onActivated: index => orientations.rates[portrait.checked ? 1 : 0] = index
                        }
                        Label { text: KI18n.i18n("Video Tracks") }
                        NumberInput { id: vTracks; Layout.fillWidth: true; value: 2 }
                        Label { text: KI18n.i18n("Audio Tracks") }
                        NumberInput { id: aTracks; Layout.fillWidth: true; value: 2 }
                    }
                    Switch {
                        id: interlaced
                        text: KI18n.i18n("Interlaced")
                        enabled: !profileCombo.sdProfile && !portrait.checked
                    }
                    Label {
                        Layout.fillWidth: true
                        wrapMode: Text.Wrap
                        color: splash.muted
                        text: KI18n.i18n("This can always be changed later in the Settings.")
                    }
                    Flow {
                        Layout.fillWidth: true
                        spacing: 10
                        SettingsActionButton {
                            text: KI18n.i18n("Start Editing")
                            icon.name: "go-next"
                            highlighted: true
                            focus: splash.firstRun
                            Keys.onReturnPressed: click()
                            onClicked: splash.beginSetup()
                        }
                        SettingsActionButton {
                            text: KI18n.i18n("Check Online Documentation")
                            icon.name: "help-contents"
                            flat: true
                            onClicked: splash.openLink("https://docs.wunjo.online/make/")
                        }
                    }
                }
            }
        }
    }
    Rectangle {
        visible: splash.starting
        anchors.fill: parent
        color: Qt.alpha(splash.palette.window, 0.93)
        ColumnLayout {
            anchors.centerIn: parent
            width: parent.width * 0.7
            spacing: 18
            SectionTitle { Layout.alignment: Qt.AlignHCenter; text: splash.title }
            ProgressBar { Layout.alignment: Qt.AlignHCenter; indeterminate: splash.starting }
            Label {
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignHCenter
                text: splash.progress || KI18n.i18n("Starting…")
                wrapMode: Text.Wrap
            }
        }
    }
}
