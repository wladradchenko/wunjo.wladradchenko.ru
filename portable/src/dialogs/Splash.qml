/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-FileCopyrightText: 2025 Jean-Baptiste Mardelle <jb@kdenlive.org>

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Shapes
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
    property var projectCovers: ({})
    property var profileIds: []
    property var profileNames: []
    property var profileDetails: ({})
    property var backend: null
    property var theme: null
    property var hardware: ({options: [], decoder: "", codec: ""})
    property var savedProfile: ({})
    property int videoTracks: 2
    property int audioTracks: 2
    property var installed: []
    property var available: []
    property string importNotice
    property bool importWarning: false
    PluginImportDialog {
        id: pluginImport
        backend: splash.backend
        onImported: search.clear()
    }
    Connections {
        target: splash.backend
        ignoreUnknownSignals: true
        function onImportMessage(message, warning) {
            splash.importNotice = message
            splash.importWarning = warning
            if (message && splash.overview) Qt.callLater(function() {
                scroll.contentY = Math.max(0, notice.y + notice.height + 8 - scroll.height)
                scroll.returnToBounds()
            })
        }
    }
    DropArea {
        id: pluginDrop
        anchors.fill: parent
        z: 100
        enabled: (splash.overview || splash.page === 3) && splash.actionsEnabled && !splash.starting && !quick.testing
        onEntered: drag => {
            drag.accepted = drag.hasUrls && drag.urls.length === 1 && /\.(wmplugin|zip)$/i.test(drag.urls[0].toString())
        }
        onDropped: drop => {
            if (drop.urls.length === 1) {
                pluginImport.inspect(drop.urls[0])
                drop.accept(Qt.CopyAction)
            }
        }
        onContainsDragChanged: if (containsDrag && splash.page === 3) scroll.contentY = 0
        Rectangle {
            visible: pluginDrop.containsDrag && splash.overview
            anchors.fill: parent
            anchors.margins: 10
            color: Qt.alpha(splash.palette.window, 0.94)
            radius: 10
            border.color: splash.palette.link
            border.width: 2
            ColumnLayout {
                anchors.centerIn: parent
                width: parent.width - 48
                spacing: 14
                Glyph {
                    Layout.alignment: Qt.AlignHCenter
                    implicitWidth: 42
                    implicitHeight: 42
                    source: "plugins"
                    color: splash.palette.link
                }
                SectionTitle {
                    Layout.fillWidth: true
                    horizontalAlignment: Text.AlignHCenter
                    text: KI18n.i18n("Drop the file to add the plugin")
                }
            }
        }
    }
    property bool catalogLoading: false
    property bool catalogFailed: false
    property bool catalogRequested: false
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
    readonly property bool shortOverview: overview && height < 800
    readonly property string query: search.text.trim().toLowerCase()
    readonly property string projectLabel: KI18n.i18n("Open Recent")
    readonly property string profileLabel: KI18n.i18n("Recent project profiles")
    readonly property string pluginLabel: KI18n.i18n("Plugins")
    readonly property var pages: [KI18n.i18n("Overview"), KI18n.i18n("My Projects"), profileLabel, pluginLabel]
    readonly property var tasks: [
        {name: KI18n.i18n("Add Clip or Folder…"), target: "add_clip", symbol: "wunjo-add-clip",
         image: "falls", group: KI18n.i18n("Video, images and audio")},
        {name: KI18n.i18n("Add Title Clip…"), target: "add_text_clip", symbol: "wunjo-add-text-clip",
         image: "portrait", group: KI18n.i18n("Create a title or place text over video")},
        {name: KI18n.i18n("Motion Graphics…"), target: "motion_graphics", symbol: "motion_path_animations",
         image: "motion", group: KI18n.i18n("Animate titles, charts and shapes")},
        {name: KI18n.i18n("Add Image Sequence…"), target: "add_slide_clip", symbol: "wunjo-add-slide-clip",
         image: "coast", group: KI18n.i18n("Turn a sequence of frames into a video")},
        {name: KI18n.i18n("Add Color Clip…"), target: "add_color_clip", symbol: "wunjo-add-color-clip",
         image: "night", group: KI18n.i18n("A solid background for your video")}
    ]
    readonly property var projects: urls.map((url, i) => ({
        name: fileNames[i], group: fileDates[i], key: url, type: 1, symbol: "video-mlt-playlist"
    }))
    function recentProfile(id: string, title: string): var {
        const info = profileDetails[id]
        const name = title || id.split(/[\\/]/).pop()
        const rate = name.match(/\s+(\d+(?:[.,]\d+)?)\s*fps$/i)
        const base = rate ? name.slice(0, rate.index) : name
        const size = base.match(/^(\d+)\s*[x×]\s*(\d+)$/i)
        const fields = (info?.resolution || "").split("x").map(Number)
        const w = fields[5] || fields[0] || Number(size?.[1])
        const h = fields[6] || fields[1] || Number(size?.[2])
        let ratio = ""
        if (w > 0 && h > 0) {
            let a = w, b = h
            while (b) [a, b] = [b, a % b]
            ratio = (w / a) + ":" + (h / a)
        }
        const parts = (info?.fps || "").split("/").map(Number)
        const fps = parts[0] / (parts[1] || 1) || Number(rate?.[1].replace(",", "."))
        const detail = [ratio, fps ? KI18n.i18n("%1 fps", Number(fps.toFixed(3)).toString()) : ""].filter(Boolean).join("    ")
        return {name: size ? size[1] + " × " + size[2] : base, group: detail, aspect: w / h,
                key: id, type: 2, targets: name}
    }
    readonly property var profiles: profileIds.map((id, i) => recentProfile(id, profileNames[i] || ""))
    readonly property var groups: [
        {title: projectLabel, items: projects, page: 1, clear: KI18n.i18n("Clear History of Recent Projects")},
        {title: profileLabel, items: profiles, page: 2, clear: KI18n.i18n("Clear History of Recent Profiles")},
        {title: KI18n.i18n("Quick actions"), items: tasks.concat(tools), page: 0},
        {title: KI18n.i18nc("plugins the user added", "Installed"), items: installed, page: 3},
        {title: KI18n.i18n("Library"), items: available, page: 3}
    ]
    readonly property string discussionsUrl: "https://github.com/wladradchenko/wunjo.wladradchenko.ru/discussions"
    readonly property string communityUrl: "https://www.patreon.com/wladradchenko"
    readonly property bool overview: !query && page === 0
    readonly property color muted: Qt.tint(palette.window, Qt.alpha(palette.windowText, 0.68))
    title: KI18n.i18n("Wunjo Make")
    visible: true
    modality: Qt.WindowModal
    minimumWidth: Math.min(720, Screen.desktopAvailableWidth)
    minimumHeight: Math.min(500, Screen.desktopAvailableHeight)
    width: Math.min(1200, Screen.desktopAvailableWidth - 36)
    height: Math.min(852, Screen.desktopAvailableHeight - 60)
    x: Math.max(0, (Screen.width - width) / 2)
    y: Math.max(0, (Screen.height - height) / 2)
    onClosing: event => {
        event.accepted = false
        if (!starting && actionsEnabled && !quick.testing) closeApp()
    }

    function fade() { hide() }
    function enableActions() { actionsEnabled = true }
    function displayProgress(message) { progress = message }
    readonly property var visibleGroups: groups.map((group, index) => results(index))
    function results(index) {
        if (page && page !== groups[index].page) return []
        if (overview && index > 1) return []
        if (!query) return groups[index].items
        return groups[index].items.filter(entry =>
            [entry.name, entry.group, entry.key, entry.targets, groups[index].title].join(" ").toLowerCase().includes(query))
    }
    function navigate(index) {
        if (!index && quick.step) quick.back()
        page = index
        search.clear()
        scroll.contentY = 0
        if (index === 3 && !catalogRequested) refresh()
    }
    function refresh() {
        catalogRequested = true
        backend?.refreshCatalog()
    }
    function newProject() {
        navigate(0)
        quick.editProfile(true)
        Qt.callLater(function() {
            if (mainBlock.columns === 1) scroll.contentY = quick.y
            scroll.returnToBounds()
        })
    }
    function moveResult(step) {
        const buttons = []
        const collect = section => {
            if (!splash.query && section.importCard.visible && section.importCard.enabled)
                buttons.push(section.importCard)
            for (let j = 0; j < section.buttons.count; ++j)
                if (section.buttons.itemAt(j)?.enabled) buttons.push(section.buttons.itemAt(j))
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
        if (starting || !actionsEnabled || quick.testing || item.installed) return
        if (item.url) {
            openLink(item.url)
            return
        }
        starting = true
        const profile = quick.applied
        if (profile) firstStart(profile.resolution, profile.fps, profile.interlaced, profile.video, profile.audio)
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
    Shortcut { sequences: [StandardKey.Quit]; enabled: splash.actionsEnabled && !splash.starting && !quick.testing; onActivated: splash.closeApp() }
    Shortcut { sequences: [StandardKey.Open]; onActivated: splash.launch({type: 3}) }
    Shortcut { sequences: [StandardKey.New]; enabled: !quick.testing; onActivated: splash.newProject() }
    Shortcut { sequences: [StandardKey.Find, "Ctrl+K"]; enabled: !quick.testing; onActivated: { search.forceActiveFocus(); search.selectAll() } }
    Shortcut {
        sequences: [StandardKey.Cancel]
        enabled: !quick.testing
        onActivated: {
            if (splash.page || search.text.length) splash.navigate(0)
            else if (quick.step) quick.back()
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
    component PluginDropCard: AbstractButton {
        id: zone
        property bool inlineMode: false
        objectName: inlineMode ? "homeAddPlugin" : "welcomeAddPlugin"
        enabled: pluginDrop.enabled
        hoverEnabled: true
        readonly property bool active: pluginDrop.containsDrag || hovered || visualFocus || down
        text: KI18n.i18n("Add plugin")
        Accessible.description: hint.text
        padding: inlineMode ? 8 : 12
        horizontalPadding: inlineMode ? 14 : 12
        implicitWidth: contentItem.implicitWidth + leftPadding + rightPadding
        implicitHeight: Math.max(inlineMode ? 38 : 76, contentItem.implicitHeight + topPadding + bottomPadding)
        Keys.onDownPressed: splash.moveResult(1)
        Keys.onUpPressed: splash.moveResult(-1)
        Keys.onReturnPressed: click()
        Keys.onEnterPressed: click()
        onClicked: pluginImport.open()
        background: Shape {
            layer.enabled: zone.inlineMode && splash.compact
            ShapePath {
                strokeStyle: ShapePath.DashLine
                dashPattern: [5, 4]
                strokeWidth: pluginDrop.containsDrag || zone.visualFocus ? 2 : 1
                strokeColor: Qt.alpha(splash.palette.link, zone.active ? 1 : 0.65)
                fillColor: Qt.alpha(splash.palette.link, pluginDrop.containsDrag || zone.down ? 0.16 : zone.active ? 0.09 : 0.035)
                PathRectangle {
                    x: pluginDrop.containsDrag || zone.visualFocus ? 1 : 0.5
                    y: x
                    width: Math.max(0, zone.width - 2 * x)
                    height: Math.max(0, zone.height - 2 * y)
                    radius: 7
                }
            }
        }
        contentItem: RowLayout {
            spacing: zone.inlineMode ? 7 : 10
            Rectangle {
                implicitWidth: zone.inlineMode ? 16 : 37
                implicitHeight: implicitWidth
                radius: 6
                color: zone.inlineMode ? "transparent" : Qt.alpha(splash.palette.link, zone.active ? 0.2 : 0.12)
                Glyph {
                    anchors.centerIn: parent
                    source: "list-add"
                    color: splash.palette.link
                }
            }
            ColumnLayout {
                spacing: 3
                Layout.fillWidth: true
                Label {
                    Layout.fillWidth: true
                    text: zone.text
                    color: zone.inlineMode ? splash.palette.link : splash.palette.windowText
                    font.weight: zone.inlineMode ? Font.Medium : Font.DemiBold
                    wrapMode: Text.Wrap
                }
                Label {
                    id: hint
                    visible: !zone.inlineMode
                    Layout.fillWidth: true
                    color: splash.muted
                    font.pixelSize: 12
                    text: KI18n.i18n("Click or drop a .wmplugin or .zip file here")
                    wrapMode: Text.Wrap
                }
            }
        }
    }
    component SectionTitle: Label {
        font.pixelSize: 21
        font.weight: Font.DemiBold
        wrapMode: Text.Wrap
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
                                 splash.discussionsUrl, splash.communityUrl)
                onLinkActivated: link => splash.openLink(link)
            }
            SettingsActionButton {
                text: splash.crashRecovery ? KI18n.i18n("Reset") : KI18n.i18n("What's New")
                onClicked: splash.crashRecovery ? splash.resetConfig()
                    : splash.openLink("https://wunjo.online/news/releases/" + splash.version + "?mtm_campaign=wunjo_inapp&mtm_kwd=splash_upgraded_notes&mtm_content=" + splash.version)
            }
        }
    }

    Item {
        anchors.fill: parent
        enabled: splash.actionsEnabled && !splash.starting && !quick.testing
        Rectangle {
            id: rail
            width: 54
            height: parent.height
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
                    Layout.alignment: Qt.AlignHCenter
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
                    symbol: splash.palette.window.hslLightness < 0.5 ? "qrc:/pics/logo-mark-white.svg" : "qrc:/pics/logo-mark-black.svg"
                    onClicked: splash.navigate(0)
                }
                Repeater {
                    model: ["view-grid", "folder", "video-mlt-playlist", "plugins"]
                    delegate: RailButton {
                        required property int index
                        required property string modelData
                        symbol: modelData
                        objectName: "welcomePage" + index
                        label: splash.pages[index]
                        checked: splash.page === index
                        onClicked: splash.navigate(index)
                    }
                }
                Item { Layout.fillHeight: true }
                RailButton {
                    symbol: "document-new"
                    label: KI18n.i18n("New Project…")
                    onClicked: splash.newProject()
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
            id: home
            anchors.fill: parent
            anchors.leftMargin: rail.width
            anchors.topMargin: splash.compact || splash.shortOverview ? 12 : 22
            anchors.bottomMargin: 6
            readonly property int inset: Math.max(splash.compact ? 16 : Math.round(width * 0.045), Math.floor((width - 1500) / 2))
            spacing: 12
            RowLayout {
                Layout.leftMargin: home.inset
                Layout.rightMargin: home.inset
                Layout.fillHeight: false
                spacing: 14
                SettingsField {
                    id: search
                    objectName: "welcomeSearch"
                    focus: false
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
                        if (text.length && splash.page !== 3) splash.page = 0
                        scroll.contentY = 0
                    }
                    Keys.onDownPressed: splash.moveResult(1)
                    onAccepted: {
                        if (!splash.query) return
                        for (let i = 0; i < splash.groups.length; ++i) {
                            const rows = splash.visibleGroups[i]
                            const first = rows.find(row => !row.installed)
                            if (first) {
                                splash.launch(first)
                                return
                            }
                        }
                    }
                }
                SettingsActionButton {
                    objectName: "welcomeOpenEditor"
                    // The button surface has a one-pixel inset on each side.
                    Layout.preferredHeight: search.Layout.preferredHeight + 2
                    highlighted: true
                    text: KI18n.i18n("Open editor")
                    horizontalPadding: 20
                    onClicked: splash.launch({type: 4})
                }
            }
            Notice {
                Layout.leftMargin: home.inset
                Layout.rightMargin: home.inset
            }
            Flickable {
                id: scroll
                objectName: "welcomeScroll"
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumHeight: 0
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                contentHeight: pages.implicitHeight + 12
                ScrollBar.vertical: ScrollBar { objectName: "welcomeScrollBar" }
                ColumnLayout {
                    id: pages
                    x: home.inset
                    width: Math.max(0, scroll.width - 2 * home.inset)
                    spacing: splash.shortOverview ? 12 : splash.compact ? 14 : 18
                    Flow {
                        visible: splash.page === 1
                        Layout.fillWidth: true
                        spacing: 8
                        SettingsActionButton {
                            text: KI18n.i18n("New Project…")
                            icon.name: "document-new"
                            onClicked: splash.newProject()
                        }
                        SettingsActionButton {
                            text: KI18n.i18n("Open Project…")
                            icon.name: "folder-open"
                            onClicked: splash.launch({type: 3})
                        }
                    }
                    GridLayout {
                        id: mainBlock
                        Layout.fillWidth: true
                        visible: splash.overview
                        columns: width < 820 ? 1 : 2
                        rowSpacing: 14
                        columnSpacing: 16
                        WelcomeCover {
                            id: hero
                            projectSource: splash.urls.length ? splash.projectCovers[splash.urls[0]] || "" : ""
                            intro: splash.urls.length === 0 ? welcomeIntro : null
                            Component {
                                id: welcomeIntro
                                WelcomeIntro {
                                    inView: splash.visible && splash.visibility !== Window.Minimized && hero.visible && hero.enabled
                                            && scroll.contentY < mainBlock.y + hero.height * 0.8
                                }
                            }
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.preferredWidth: 585
                            Layout.minimumWidth: 0
                            Layout.preferredHeight: mainBlock.columns === 1 ? 235 : Math.min(465, splash.height * 0.40, pages.width * 0.36)
                            Layout.minimumHeight: headline.implicitHeight + 60
                            zoom: 1.37
                            focusX: 0
                            focusY: Math.min(1, 0.64 + 0.38 * height / Math.max(1, width * 2.055 - height))
                            ColumnLayout {
                                id: headline
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.bottom: parent.bottom
                                anchors.margins: Math.max(18, hero.width * 0.05)
                                spacing: 14
                                Label {
                                    id: coverTitle
                                    objectName: "welcomeTitle"
                                    Layout.fillWidth: true
                                    Layout.minimumWidth: 0
                                    readonly property real titleSize: splash.projects.length ? Math.min(48, hero.width * 0.083)
                                        : Math.max(24, Math.min(78, Math.round(64 * (actions.implicitWidth - 3) / Math.max(1, titleMetrics.advanceWidth))))
                                    font.family: titleMetrics.font.family
                                    font.weight: titleMetrics.font.weight
                                    font.variableAxes: titleMetrics.font.variableAxes
                                    font.pixelSize: titleSize
                                    font.letterSpacing: -titleSize * titleMetrics.tracking
                                    textFormat: Text.PlainText
                                    color: "white"
                                    text: splash.projects.length ? String(splash.projects[0].name).replace(/\.wmproj$/i, "") : splash.title
                                    wrapMode: Text.Wrap
                                    maximumLineCount: 2
                                    elide: Text.ElideMiddle
                                    ToolTip.text: splash.projects[0]?.key ?? ""
                                    ToolTip.visible: coverHover.hovered && splash.projects.length > 0
                                    HoverHandler { id: coverHover }
                                    TextMetrics {
                                        id: titleMetrics
                                        readonly property real tracking: 0.035
                                        font.family: "Inter"
                                        font.pixelSize: 64
                                        // Let Inter's weight axis supply the bold face without synthetic emboldening.
                                        font.weight: Font.Normal
                                        font.variableAxes: ({ "wght": 700 })
                                        font.letterSpacing: -64 * tracking
                                        text: splash.title
                                    }
                                }
                                Label {
                                    visible: splash.projects.length > 0
                                    color: "white"
                                    text: splash.projects[0]?.group || ""
                                    font.pixelSize: 13
                                }
                                GridLayout {
                                    id: actions
                                    objectName: "welcomeCoverActions"
                                    Layout.fillWidth: true
                                    columns: headline.width < newButton.implicitWidth + openButton.implicitWidth + 10 ? 1 : 2
                                    columnSpacing: 10
                                    rowSpacing: 6
                                    component CoverButton: Button {
                                        id: coverButton
                                        required property bool primary
                                        Layout.minimumHeight: 40
                                        horizontalPadding: 16
                                        icon.width: 16
                                        icon.height: 16
                                        icon.color: coverButton.primary ? "#18191e" : "white"
                                        font.weight: Font.DemiBold
                                        palette.buttonText: primary ? "#18191e" : "white"
                                        background: Rectangle {
                                            radius: 7
                                            color: coverButton.primary ? (coverButton.hovered ? "#e4e7ee" : "#fafafa")
                                                                  : (coverButton.hovered ? "#db202127" : "#9a15161b")
                                            border.color: coverButton.visualFocus ? splash.palette.link : "#74ffffff"
                                        }
                                    }
                                    CoverButton {
                                        id: newButton
                                        primary: true
                                        text: splash.projects.length ? KI18n.i18n("Continue") : KI18n.i18n("New Project")
                                        icon.name: splash.projects.length ? "media-playback-start" : "list-add"
                                        objectName: "welcomePrimary"
                                        onClicked: splash.projects.length ? splash.launch(splash.projects[0]) : splash.newProject()
                                    }
                                    CoverButton {
                                        id: openButton
                                        objectName: "welcomeOpenFile"
                                        primary: false
                                        text: KI18n.i18nc("@title:window", "Open Project")
                                        icon.name: "folder-open"
                                        onClicked: splash.launch({type: 3})
                                    }
                                }
                            }
                        }
                        WelcomeSetup {
                            id: quick
                            objectName: "welcomeSetup"
                            Layout.preferredWidth: 500
                            Layout.minimumWidth: 0
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            backend: splash.backend
                            theme: splash.theme
                            hardware: splash.hardware
                            savedProfile: splash.savedProfile
                            videoTracks: splash.videoTracks
                            audioTracks: splash.audioTracks
                            crashRecovery: splash.crashRecovery
                            palFps: splash.palFps
                            onChooseTheme: dark => splash.switchPalette(dark)
                            onCreate: advanced => splash.launch(advanced ? {type: 2, key: ""} : {type: 4})
                        }
                    }
                    Rectangle {
                        id: pluginBar
                        objectName: "homePluginBar"
                        Layout.fillWidth: true
                        visible: splash.overview
                        implicitHeight: pluginLayout.implicitHeight + 2 * pluginLayout.anchors.topMargin
                        radius: 8
                        border.color: Qt.alpha(splash.palette.link, 0.24)
                        gradient: Gradient {
                            orientation: Gradient.Horizontal
                            GradientStop { position: 0; color: Qt.alpha(splash.palette.link, 0.10) }
                            GradientStop { position: 1; color: Qt.alpha(splash.palette.link, 0.035) }
                        }
                        GridLayout {
                            id: pluginLayout
                            anchors.fill: parent
                            anchors.margins: splash.shortOverview ? 8 : 12
                            anchors.leftMargin: 18
                            anchors.rightMargin: 18
                            columns: width < pluginActions.implicitWidth + 440 ? 1 : 2
                            columnSpacing: 16
                            rowSpacing: 10
                            AbstractButton {
                                id: pluginIntro
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                implicitHeight: contentItem.implicitHeight
                                text: KI18n.i18n("Extend the editor")
                                Accessible.description: pluginHint.text
                                hoverEnabled: true
                                onClicked: splash.navigate(3)
                                contentItem: RowLayout {
                                    spacing: 16
                                    Item {
                                        Layout.preferredWidth: 86
                                        Layout.preferredHeight: 40
                                        Repeater {
                                            model: ["video", "plugins", "waveform"]
                                            delegate: Rectangle {
                                                required property int index
                                                required property string modelData
                                                width: 36
                                                height: 36
                                                y: 2
                                                x: index * 25
                                                z: index === 1 ? 1 : 0
                                                rotation: (index - 1) * 12
                                                radius: 7
                                                color: index === 1 ? splash.palette.highlight : splash.palette.window
                                                border.color: Qt.alpha(splash.palette.windowText, 0.10)
                                                Glyph {
                                                    anchors.centerIn: parent
                                                    source: modelData
                                                    color: index === 1 ? splash.palette.highlightedText : splash.palette.link
                                                }
                                            }
                                        }
                                    }
                                    ColumnLayout {
                                        spacing: 3
                                        Layout.fillWidth: true
                                        Layout.minimumWidth: 0
                                        Label {
                                            Layout.fillWidth: true
                                            text: pluginIntro.text
                                            color: pluginIntro.hovered || pluginIntro.visualFocus ? splash.palette.link : splash.palette.windowText
                                            font.pixelSize: 16
                                            font.weight: Font.DemiBold
                                            wrapMode: Text.Wrap
                                        }
                                        Label {
                                            id: pluginHint
                                            Layout.fillWidth: true
                                            text: KI18n.i18n("Choose a plugin from the library or drop a file here")
                                            color: splash.muted
                                            font.pixelSize: 12
                                            wrapMode: Text.Wrap
                                        }
                                    }
                                }
                            }
                            RowLayout {
                                id: pluginActions
                                Layout.alignment: Qt.AlignRight
                                Layout.fillWidth: false
                                Layout.maximumWidth: Math.min(implicitWidth, pluginLayout.width)
                                spacing: 14
                                PluginDropCard {
                                    inlineMode: true
                                    Layout.minimumWidth: 0
                                }
                                Button {
                                    id: pluginsButton
                                    objectName: "homePlugins"
                                    text: splash.pluginLabel
                                    horizontalPadding: 28
                                    implicitHeight: Math.max(38, implicitContentHeight + 16)
                                    font.weight: Font.Medium
                                    palette.buttonText: splash.palette.window
                                    background: Rectangle {
                                        radius: 6
                                        color: splash.palette.windowText
                                        opacity: pluginsButton.down ? 0.72 : pluginsButton.hovered ? 0.87 : 1
                                        border.width: pluginsButton.visualFocus ? 2 : 0
                                        border.color: splash.palette.link
                                    }
                                    onClicked: splash.navigate(3)
                                }
                            }
                        }
                    }
                    SettingsNotice {
                        id: notice
                        objectName: "homePluginNotice"
                        visible: (splash.overview || splash.page === 3) && !!text
                        text: splash.importNotice
                        warning: splash.importWarning
                        positive: !warning
                        actionText: KI18n.i18n("Close")
                        onActionTriggered: splash.importNotice = ""
                    }
                    SectionTitle {
                        Layout.fillWidth: true
                        visible: splash.overview
                        text: KI18n.i18n("Quick actions")
                    }
                    GridLayout {
                        Layout.fillWidth: true
                        visible: splash.overview
                        columns: width >= 840 ? 5 : 3
                        columnSpacing: 12
                        rowSpacing: 12
                        uniformCellWidths: true
                        Repeater {
                            model: splash.tasks
                            delegate: AbstractButton {
                                id: feature
                                objectName: modelData.target
                                required property var modelData
                                Layout.fillWidth: true
                                Layout.alignment: Qt.AlignTop
                                Layout.minimumWidth: 0
                                text: modelData.name.replace(/…$/, "")
                                hoverEnabled: true
                                onClicked: splash.launch(modelData)
                                contentItem: ColumnLayout {
                                    spacing: 6
                                    WelcomeCover {
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: Math.min(width * 0.54, Math.max(82, splash.height - 636))
                                        focusY: feature.modelData.image === "portrait" ? 0.16 : 0.5
                                        source: "qrc:/pics/welcome-" + feature.modelData.image + ".webp"
                                        shaded: false
                                        Rectangle {
                                            anchors.left: parent.left
                                            anchors.bottom: parent.bottom
                                            anchors.margins: 10
                                            width: 32
                                            height: 32
                                            radius: 7
                                            color: "#b5111419"
                                            ToolButton {
                                                anchors.centerIn: parent
                                                enabled: false
                                                Accessible.ignored: true
                                                background: null
                                                padding: 0
                                                icon.name: feature.modelData.symbol
                                                icon.color: "white"
                                                icon.width: 18
                                                icon.height: 18
                                            }
                                        }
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
                                        text: feature.modelData.group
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
                        visible: !splash.overview && splash.page !== 3 && !splash.visibleGroups.some(rows => rows.length)
                        text: splash.page === 1 ? KI18n.i18n("No recent projects.") : splash.page === 2 ? KI18n.i18n("No recent project profiles.")
                              : KI18n.i18n("No results")
                        horizontalAlignment: Text.AlignHCenter
                        padding: 28
                    }
                    SettingsActionButton {
                        visible: !!splash.query && !splash.page
                        Layout.alignment: Qt.AlignRight
                        flat: true
                        icon.name: "search"
                        text: KI18n.i18n("Search plugin catalog")
                        onClicked: {
                            splash.page = 3
                            if (!splash.catalogRequested) splash.refresh()
                        }
                    }
                    Repeater {
                        id: sections
                        model: splash.groups
                        delegate: ColumnLayout {
                            id: section
                            readonly property alias buttons: entries
                            readonly property alias importCard: addPlugin
                            required property var modelData
                            required property int index
                            readonly property var rows: splash.visibleGroups[index] ?? []
                            Layout.fillWidth: true
                            visible: rows.length > 0 || (splash.page === 3 && index >= 3)
                            spacing: 10
                            RowLayout {
                                Layout.fillWidth: true
                                SectionTitle { Layout.fillWidth: true; text: section.modelData.title }
                                SettingsIconButton {
                                    visible: section.index < 2
                                    symbol: "edit-delete"
                                    label: section.modelData.clear || ""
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
                                    visible: section.index === 4
                                    enabled: !splash.catalogLoading
                                    text: KI18n.i18n("Refresh")
                                    icon.name: "view-refresh"
                                    flat: true
                                    onClicked: splash.refresh()
                                }
                            }
                            Label {
                                Layout.fillWidth: true
                                visible: splash.page === 3 && ((section.rows.length === 0 && (section.index !== 3 || !!splash.query))
                                          || (section.index === 4 && splash.catalogFailed))
                                color: splash.muted
                                wrapMode: Text.Wrap
                                text: section.index === 4 && splash.catalogLoading ? KI18n.i18n("Loading…")
                                    : section.index === 4 && splash.catalogFailed ? (splash.available.length ? KI18n.i18n("Showing the last available catalog.") : KI18n.i18n("Catalog unavailable."))
                                    : KI18n.i18n("No results")
                            }
                            Flow {
                                id: cards
                                Layout.fillWidth: true
                                spacing: 10
                                readonly property int columns: Math.max(1, Math.min(4, Math.floor(width / (section.index >= 3 ? 340 : 260))))
                                readonly property real cardWidth: Math.floor((width - (columns - 1) * spacing) / columns)
                                // Keep the eight recent profiles aligned even when a translated name wraps.
                                readonly property real profileHeight: {
                                    let tallest = 44
                                    if (section.index === 1) {
                                        for (let i = 0; i < entries.count; ++i)
                                            tallest = Math.max(tallest, entries.itemAt(i)?.contentItem.implicitHeight ?? 0)
                                    }
                                    return Math.ceil(tallest) + 22
                                }
                                PluginDropCard {
                                    id: addPlugin
                                    visible: section.index === 3 && splash.page === 3
                                    width: cards.cardWidth
                                }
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
                                        enabled: !modelData.installed
                                        objectName: modelData.installed ? "installedPlugin" : modelData.url ? "storePlugin" : "welcomeResult"
                                        Accessible.name: text
                                        width: cards.cardWidth
                                        height: section.index === 1 ? cards.profileHeight : Math.max(76, contentItem.implicitHeight + 24)
                                        padding: 12
                                        hoverEnabled: true
                                        ToolTip.visible: hovered && !remove.hovered
                                        ToolTip.text: modelData.key || modelData.group || text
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
                                                Rectangle {
                                                    visible: section.index === 1
                                                    anchors.centerIn: parent
                                                    readonly property real aspect: row.modelData.aspect || 16 / 9
                                                    width: Math.round(20 * Math.min(1, aspect))
                                                    height: Math.round(20 * Math.min(1, 1 / aspect))
                                                    color: "transparent"
                                                    radius: 2
                                                    border.color: splash.palette.link
                                                    border.width: 2
                                                }
                                                Glyph {
                                                    visible: section.index !== 1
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
                                                    color: splash.palette.windowText
                                                }
                                                Label {
                                                    Layout.fillWidth: true
                                                    Layout.minimumWidth: 0
                                                    visible: !row.modelData.url && !!row.modelData.group
                                                    text: row.modelData.group || ""
                                                    textFormat: Text.PlainText
                                                    font.pixelSize: 12
                                                    color: splash.muted
                                                    wrapMode: Text.Wrap
                                                }
                                            }
                                            Label {
                                                visible: !!row.modelData.url
                                                text: KI18n.i18n("Details")
                                                color: splash.palette.link
                                                wrapMode: Text.Wrap
                                                Layout.maximumWidth: row.width * 0.3
                                            }
                                            Glyph {
                                                visible: section.index >= 3
                                                source: row.modelData.installed ? (row.modelData.missing ? "download" : "dialog-ok") : "arrow-right"
                                                opacity: 1
                                                rotation: row.modelData.installed ? 0 : -45
                                                color: splash.palette.link
                                            }
                                            SettingsIconButton {
                                                id: remove
                                                visible: section.index < 2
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
                }
            }
            Rectangle {
                Layout.fillWidth: true
                implicitHeight: 1
                color: Qt.alpha(splash.palette.windowText, 0.10)
            }
            GridLayout {
                Layout.fillWidth: true
                Layout.leftMargin: home.inset
                Layout.rightMargin: home.inset
                Layout.topMargin: -6
                Layout.minimumWidth: 0
                columns: home.width - 2 * home.inset >= support.implicitWidth + options.implicitWidth + columnSpacing ? 2 : 1
                columnSpacing: 20
                rowSpacing: 2
                RowLayout {
                    id: support
                    Layout.fillWidth: true
                    spacing: 8
                    Label {
                        Layout.minimumWidth: 0
                        text: KI18n.i18n("Help us make Wunjo even better")
                        color: splash.muted
                        wrapMode: Text.Wrap
                    }
                    SettingsActionButton {
                        objectName: "welcomeContribute"
                        text: KI18n.i18n("Contribute")
                        icon.name: "user-group-new"
                        flat: true
                        ToolTip.visible: hovered && !down
                        ToolTip.delay: 400
                        ToolTip.text: "GitHub Discussions"
                        onClicked: splash.openLink(splash.discussionsUrl)
                    }
                    SettingsActionButton {
                        text: KI18n.i18n("Community")
                        icon.name: "donate"
                        flat: true
                        ToolTip.visible: hovered && !down
                        ToolTip.delay: 400
                        ToolTip.text: "Patreon"
                        onClicked: splash.openLink(splash.communityUrl)
                    }
                    Item { Layout.fillWidth: true }
                }
                RowLayout {
                    id: options
                    Layout.alignment: Qt.AlignRight | Qt.AlignVCenter
                    spacing: 20
                    CheckBox {
                        objectName: "welcomeOnStartup"
                        text: KI18n.i18n("Show on Startup")
                        checked: true
                        onToggled: splash.showWelcome(checked)
                    }
                    Label { text: splash.title + " " + splash.version; color: splash.muted; font.pixelSize: 12 }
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
