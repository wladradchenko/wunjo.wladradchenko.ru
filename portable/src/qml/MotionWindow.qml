// SPDX-License-Identifier: GPL-3.0-only
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import org.kde.ki18n
import online.wunjo.make as Wunjo

ApplicationWindow {
    id: root
    required property var backend
    palette: EditorPalette {}
    color: palette.window
    width: Math.max(minimumWidth, Math.min(1380, Screen.desktopAvailableWidth - 40))
    height: Math.max(minimumHeight, Math.min(840, Screen.desktopAvailableHeight - 60))
    minimumWidth: 740
    minimumHeight: 480
    title: (dirty ? "* " : "") + (sceneLabel ? sceneLabel + " — " : "") + KI18n.i18n("Motion Graphics")

    property string sceneId: ""
    readonly property int sceneIndex: scenes.findIndex(item => item.scene_id === sceneId)
    readonly property string sceneLabel: sceneIndex < 0 ? "" : scenes[sceneIndex].label
    property string file: ""
    property var modified: []
    property var positions: ({})
    property string message: ""
    property string job: ""
    property string operation: ""
    property var queue: []
    property var thumbs: ({})
    property var tabs: []
    property bool sideBySide: false
    property bool showCode: true
    property bool showScenes: true
    property int projectWidth: 1920
    property int projectHeight: 1080
    property real seconds: 4
    readonly property int maxSeconds: 3600
    readonly property int frameCount: Math.max(1, Math.floor(seconds * fps + .5))
    readonly property bool compact: width < 990
    readonly property color line: Qt.alpha(palette.windowText, .13)
    readonly property color muted: Qt.alpha(palette.windowText, .68)
    readonly property color accent: palette.link
    readonly property alias codeDocument: editor.textDocument
    property bool playing: false
    property bool showingPlayback: false
    property bool buffering: false
    property bool localChange: false
    property bool refreshPending: false

    property var assets: []
    readonly property var selectedAsset: assets.find(item => item.alias === selectedId)
    function refreshAssets() {
        assets = sceneId ? (backend.request({action: "assets", scene_id: sceneId}).assets ?? []) : []
    }
    function assetTag(item) {
        const time = item.kind === "video" ? " data-time={frame / fps}" : ""
        return '<image data-media="' + item.src + '"' + time + ' width="100%" height="100%" preserveAspectRatio="xMidYMid slice" />'
    }
    function changeAsset(action, item, binId, key) {
        const result = call({action, scene_id: sceneId, bin_id: binId, alias: key, expected_uuid: item?.uuid ?? ""})
        if (!result) return false
        refreshAssets()
        stopPlayback()
        if (action === "attach_asset") {
            // Only populate the untouched starter. Custom JSX belongs to its author.
            const marker = "{/* Add SVG elements here. */}"
            if (result.blank && file === "Scene.jsx" && !dirty && editor.text.includes(marker) && assets.length === 1) {
                const pos = editor.text.indexOf(marker)
                editor.insert(pos, assetTag(result) + "\n      ")
            } else {
                message = KI18n.i18n("Linked %1. Use the insert button in Media to add it to JSX.", result.src)
                return true
            }
        }
        previewId = ""
        elements = []
        if (action === "detach_asset") {
            selectedId = ""
            preview.source = ""
            message = KI18n.i18n("Media unlinked. Update any remaining references in the code.")
            return true
        } else if (action === "replace_asset" && dirty) {
            preview.source = ""
            showingPlayback = false
            message = KI18n.i18n("Media replaced. Preview when your edits are ready.")
            return true
        }
        render(true)
        return true
    }
    onActiveChanged: if (active && sceneId) refreshAssets()

    function clock(n) {
        const t = Math.floor(n / fps)
        return [Math.floor(t/60), t%60, Math.max(0,n-Math.round(t*fps))].map(x=>String(x).padStart(2,"0")).join(":")
    }
    function updateDuration() {
        if (!files.includes("motion.json")) { seconds = 4; return }
        const result = call({action:"read",scene_id:sceneId,file:"motion.json"})
        try {
            const length = JSON.parse(result.source).seconds
            seconds = Number.isFinite(length) && length > 0 && length <= maxSeconds ? length : 4
        } catch (_) {}
    }
    function seek(n) {
        if (busy || !sceneId) return
        frame.value = Math.min(frameCount-1,Math.max(0,Math.round(n)))
        render(true)
    }
    function stopPlayback() {
        if (!playing) return
        playing = false
        buffering = false
        stall.stop()
        backend.stopPlayback()
        message = ""
    }
    function togglePlay() {
        if (busy || !sceneId) return
        if (playing) {
            stopPlayback()
            seek(frame.value)
            return
        }
        if (!save()) return
        if (frame.value === frameCount - 1) frame.value = 0
        const error = backend.startPlayback(sceneId, frame.value)
        if (error) { message = error; return }
        playing = true
        buffering = true
        message = KI18n.i18n("Preparing preview…")
    }
    function changeDuration() {
        const value = Number(durationField.text.replace(",","."))
        if (dirty || busy) return
        if (!(value > 0 && value <= maxSeconds)) {
            durationField.text = Qt.binding(() => String(root.seconds))
            message = KI18n.i18n("Duration must be greater than 0 and at most %1 seconds.", maxSeconds)
            return
        }
        const config = files.includes("motion.json") ? call({action:"read", scene_id:sceneId, file:"motion.json"}) : {source:"{}",revision:""}
        if (!config) return
        let settings
        try { settings = JSON.parse(config.source) } catch (_) { message = KI18n.i18n("Check motion.json."); return }
        if (!settings || Array.isArray(settings) || typeof settings !== "object") { message = KI18n.i18n("Check motion.json."); return }
        settings.seconds = value
        if (settings.preview >= value) settings.preview = Math.max(0,value - 1/fps)
        if (!call({action:"write",scene_id:sceneId,file:"motion.json",source:JSON.stringify(settings,null,2),revision:config.revision})) return
        refresh()
        if (file === "motion.json") load(file)
        render(true)
    }
    property var files: []
    property var collapsed: []
    readonly property var tree: {
        const rows = []
        const folders = new Set()
        for (const path of files) {
            const parts = path.split("/")
            let folder = ""
            for (let i = 0; i < parts.length; ++i) {
                folder += (i ? "/" : "") + parts[i]
                const directory = i < parts.length - 1
                if (!directory || !folders.has(folder))
                    rows.push({path: folder, label: parts[i], depth: i, directory: directory})
                if (directory) folders.add(folder)
                if (collapsed.includes(folder)) break
            }
        }
        return rows
    }
    property var scenes: []
    readonly property bool dirty: modified.length > 0
    onDirtyChanged: if (dirty && playing) stopPlayback()
    readonly property bool busy: job.length > 0

    property string previewId: ""
    property var elements: []
    property string selectedId: ""
    property var controls: ({})
    property var values: ({})
    property string valuesRevision: ""
    property real fps: 25
    readonly property var selectedBox: elements.find(e => e.id === selectedId)
    readonly property var fields: (controls[selectedId]?.fields || []).filter(
        key => ["string", "number"].includes(typeof values[key]))
    readonly property var choices: Array.from(new Set(Object.keys(controls).concat(elements.map(e => e.id))))
    function createScene() {
        const created = call({action: "create", name: nameField.text.trim() || KI18n.i18n("New scene")})
        if (!created) return
        newScene.close()
        nameField.clear()
        selectScene(created.scene_id)
        render(true)
    }
    function readParameters() {
        controls = {}
        values = {}
        valuesRevision = ""
        if (!files.includes("controls.json") || !files.includes("data.json")) return
        const config = call({action:"read", scene_id:sceneId, file:"controls.json"})
        const data = call({action:"read", scene_id:sceneId, file:"data.json"})
        if (!config || !data) return
        try {
            const params = JSON.parse(config.source)
            const fields = JSON.parse(data.source)
            if (!params || !fields || !Object.values(params).every(c => Array.isArray(c?.fields))) return
            values = fields
            valuesRevision = data.revision
            controls = params
        } catch (_) {
            message = KI18n.i18n("Check controls.json and data.json.")
        }
    }
    function choose(id) {
        selectedId = id
        const time = controls[id]?.time
        if (!selectedBox && Number.isFinite(time) && time >= 0) {
            frame.value = Math.round(time * fps)
            render(true)
        }
    }
    function applyField(key, text) {
        if (dirty || busy || !key || !valuesRevision) return
        const next = Object.assign({}, values)
        const numeric = typeof next[key] === "number"
        if (numeric && (!text.trim() || !Number.isFinite(Number(text)))) {
            message = KI18n.i18n("Enter a number.")
            return
        }
        next[key] = numeric ? Number(text) : text
        const result = call({action:"write", scene_id:sceneId, file:"data.json",
                             source:JSON.stringify(next, null, 2), revision:valuesRevision})
        if (!result) return
        values = next
        valuesRevision = result.revision
        if (file === "data.json") load(file)
        render(true)
    }

    function call(args) {
        localChange = ["create","duplicate","remove","write","attach_asset","replace_asset","detach_asset"].includes(args.action)
        const result = backend.request(args)
        localChange = false
        message = result.error || ""
        return result.error ? null : result
    }
    function refresh() {
        const result = call({action: "list"})
        if (!result) return
        fps = result.fps || 25
        projectWidth = result.width || 1920
        projectHeight = result.height || 1080
        scenes = result.scenes.map(item => ({
            scene_id: item.scene_id,
            name: item.name,
            label: item.name + " [" + item.scene_id.slice(0, 8) + "]"
        })).sort((a, b) => a.label.localeCompare(b.label))
        if (sceneId && sceneIndex < 0) {
            selectScene(scenes[0]?.scene_id ?? "")
            return
        }
        if (sceneId) {
            const info = call({action: "files", scene_id: sceneId})
            if (!info) return
            files = info.files
            refreshAssets()
            readParameters()
            updateDuration()
        }
    }
    function selectScene(id) {
        if (dirty || busy) {
            message = KI18n.i18n("Save your changes and wait for any active render before switching scenes.")
            return
        }
        stopPlayback()
        showingPlayback = false
        if (id && id === sceneId) { refresh(); return }
        tabs = []
        modified = []
        positions = {}
        backend.editSource(id, "")
        sceneId = id
        selectedId = ""
        elements = []
        previewId = ""
        seconds = 4
        frame.value = 0
        files = []
        assets = []
        collapsed = ["media"]
        file = ""
        preview.source = ""
        refresh()
        if (!id) { controls = {}; values = {}; return }
        if (files.includes("motion.json")) {
            const config = call({action:"read", scene_id:sceneId, file:"motion.json"})
            try {
                const seconds = JSON.parse(config.source).preview
                if (Number.isFinite(seconds)) frame.value = Math.round(seconds * fps)
            } catch (_) {
                // A draft may contain incomplete JSON. The renderer reports the error.
            }
        }
        if (files.includes("Scene.jsx")) load("Scene.jsx")
    }
    function load(path, discard = false) {
        const view = scroll.contentItem as Flickable
        if (file) positions[file] = {cursor: editor.cursorPosition, x: view.contentX, y: view.contentY}
        if (!backend.editSource(sceneId, path, discard)) return false
        if (path && !tabs.includes(path)) tabs = tabs.concat([path])
        file = path
        if (path) showCode = true
        const state = positions[path]
        editor.cursorPosition = Math.min(editor.length, state?.cursor ?? 0)
        Qt.callLater(() => {
            if (file !== path) return
            view.contentX = state?.x ?? view.originX
            view.contentY = state?.y ?? view.originY
            view.returnToBounds()
            tabBar.reveal()
        })
        return true
    }
    function tabLabel(path) {
        const name = path.split("/").pop()
        const duplicate = tabs.some(other => other !== path && (other === name || other.endsWith("/" + name)))
        return (modified.includes(path) ? "* " : "") + (duplicate ? path : name)
    }
    function closeTab(path, discard = false) {
        const index = tabs.indexOf(path)
        if (index < 0 || busy) return
        if (!discard && modified.includes(path)) {
            saveDialog.ask(path)
            return
        }
        const remaining = tabs.filter(item => item !== path)
        if (path === file && !load(remaining[Math.min(index, remaining.length-1)] ?? "")) return
        tabs = remaining
        modified = modified.filter(item => item !== path)
        delete positions[path]
        backend.closeSource(path)
        Qt.callLater(tabBar.reveal)
    }
    function save(paths = modified) {
        if (!paths.length) return true
        localChange = true
        const error = backend.saveSources(sceneId, paths)
        localChange = false
        if (error) { message = error; return false }
        previewId = ""
        elements = []
        refresh()
        message = KI18n.i18n("Source saved. Render to update the clip.")
        return true
    }
    function render(still) {
        queue = []
        startJob(still ? "preview" : "render",sceneId)
    }
    function startJob(kind,id) {
        if (busy || !id || !save()) return
        stopPlayback()
        const result = call({action:kind,scene_id:id,frame:frame.value})
        if (!result) { queue = []; return }
        operation = kind
        job = result.id
        message = KI18n.i18n("Preparing the renderer…")
    }
    function showScene(id) {
        if (dirty || busy) {
            message = KI18n.i18n("Save your changes and wait for any active render before switching scenes.")
            return
        }
        selectScene(id)
        if (sceneId && file) render(true)
    }
    function reload(discard = false) {
        stopPlayback()
        showingPlayback = false
        refresh()
        if (file) load(file, discard)
        previewId = ""
        elements = []
    }
    Timer {
        id: stall
        interval: Math.max(350, Math.ceil(2000/root.fps))
        onTriggered: if (root.playing) root.buffering = true
    }
    Connections {
        target: root.backend
        function onPlaybackFrame(index, url) {
            if (!root.playing) return
            if (root.buffering) root.message = ""
            root.buffering = false
            movie.source = url
            root.showingPlayback = true
            frame.value = index
            stall.restart()
        }
        function onPlaybackEnded(error) {
            if (!root.playing) return
            root.stopPlayback()
            if (error) root.message = error
            else root.seek(frame.value)
        }
        function onSourceHistoryChanged(canUndo, canRedo) {
            undoEdit.available = canUndo
            redoEdit.available = canRedo
        }
        function onSourceModified(path, changed) {
            if (changed && !root.modified.includes(path)) root.modified = root.modified.concat([path])
            else if (!changed) root.modified = root.modified.filter(item => item !== path)
        }
        function onFilesChanged(id) {
            if (id === root.sceneId) root.stopPlayback()
            if (root.localChange) return
            if (root.busy) { root.refreshPending = true; return }
            if (id !== root.sceneId) { root.refresh(); return }
            if (root.dirty) {
                root.refreshAssets()
                root.message = KI18n.i18n("Another editor updated the scene. Your draft is still open.")
                return
            }
            root.reload()
            preview.source = ""
            root.message = KI18n.i18n("Source saved. Render to update the clip.")
        }
        function onOpenScene(id) {
            if (!id) root.refresh()
            if (id) root.showScene(id)
            else if (!root.sceneId && root.scenes.length) root.showScene(root.scenes[0].scene_id)
        }
    }
    Dialogs.FolderDialog {
        id: exportDialog
        title: KI18n.i18n("Choose a parent folder for the exported scene")
        onAccepted: root.message = root.backend.exportScene(root.sceneId, selectedFolder)
            ? KI18n.i18n("Exported %1.", root.sceneId)
            : KI18n.i18n("Cannot export. Choose a writable folder without a subfolder of this name.")
    }
    onClosing: close => {
        if (dirty) {
            close.accepted = false
            saveDialog.ask("")
        }
    }
    Dialog {
        id: saveDialog
        objectName: "motionSaveChanges"
        property string path: ""
        function ask(file) {
            path = file
            open()
        }
        function finish() {
            close()
            if (path) root.closeTab(path, true)
            else {
                root.modified = []
                root.close()
            }
        }
        anchors.centerIn: parent
        width: Math.min(440, root.width - 40)
        modal: true
        title: KI18n.i18n("Save source changes?")
        standardButtons: Dialog.Save | Dialog.Discard | Dialog.Cancel
        Label {
            width: parent.width
            text: saveDialog.path || root.modified.join(", ")
            textFormat: Text.PlainText
            wrapMode: Text.Wrap
            maximumLineCount: 6
            elide: Text.ElideRight
        }
        onAccepted: {
            if (root.save(path ? [path] : root.modified)) finish()
        }
        onDiscarded: finish()
    }
    Dialog {
        id: reloadDialog
        anchors.centerIn: parent
        modal: true
        title: KI18n.i18n("Discard changes and reload the file?")
        standardButtons: Dialog.Discard | Dialog.Cancel
        onDiscarded: { close(); root.reload(true) }
    }
    Shortcut { sequences: [StandardKey.Close]; enabled: !!root.file && !root.busy && !saveDialog.visible; onActivated: root.closeTab(root.file) }
    Shortcut { sequence: "Space"; enabled: !!root.sceneId && !root.busy && !root.typing; onActivated: root.togglePlay() }
    Shortcut { sequence: "Left"; enabled: !!root.sceneId && !root.busy && !root.typing; onActivated: root.seek(frame.value-1) }
    Shortcut { sequence: "Right"; enabled: !!root.sceneId && !root.busy && !root.typing; onActivated: root.seek(frame.value+1) }
    readonly property bool typing: activeFocusItem instanceof TextInput || activeFocusItem instanceof TextEdit
    Shortcut { sequences: [StandardKey.Save]; enabled: root.dirty; onActivated: root.save() }
    Timer {
        interval: 200
        repeat: true
        running: root.busy
        onTriggered: {
            const status = root.backend.request({action: "status"})
            if (status.id !== root.job) {
                root.job = ""
                root.queue = []
                root.message = KI18n.i18n("Another render has started.")
            } else if (status.state === "running") {
                if (status.progress) root.message = KI18n.i18n("Rendering %1%", status.progress)
            } else {
                root.job = ""
                if (root.refreshPending) {
                    root.refreshPending = false
                    if (!root.dirty) root.reload()
                }
                if (status.error) {
                    root.queue = []
                    root.message = status.error
                } else if (root.operation === "preview") {
                    preview.source = ""
                    preview.source = status.url
                    root.showingPlayback = false
                    root.thumbs = Object.assign({},root.thumbs,{[root.sceneId]:String(status.url)+"?v="+status.id})
                    root.previewId = status.id
                    root.elements = status.elements || []
                    root.message = ""
                } else if (root.queue.length) {
                    const next = root.queue[0]
                    root.queue = root.queue.slice(1)
                    root.startJob("render",next)
                } else root.message = KI18n.i18n("Clip updated in the project bin.")
            }
        }
    }
    DropArea {
        z: 5
        anchors.fill: parent
        keys: ["text/producerslist"]
        enabled: !!root.sceneId && !root.busy && !mediaDialog.visible && !saveDialog.visible
        onDropped: drop => {
            const id = drop.getDataAsString("text/producerslist").replace(/^V/, "")
            if (/^\d+$/.test(id)) {
                mediaDialog.show(null, id)
                drop.accept(Qt.CopyAction)
            } else root.message = KI18n.i18n("Drag one full image or video clip from the Project Bin.")
        }
        Rectangle {
            anchors.fill: parent
            visible: parent.containsDrag
            color: Qt.alpha(root.palette.window, .87)
            border.width: 2
            border.color: root.accent
            Label { anchors.centerIn: parent; text: KI18n.i18n("Link media from the Project Bin") }
        }
    }
    Dialog {
        id: mediaDialog
        objectName: "motionMediaDialog"
        property var item: null
        property var candidates: []
        property string error: ""
        readonly property var filtered: candidates.filter(c => c.name.toLowerCase().includes(search.text.toLowerCase()))
        readonly property var selected: filtered[binChoices.currentIndex]
        function show(link, dropId = "") {
            item = link
            search.clear()
            aliasField.clear()
            const result = root.call({action: "assets", scene_id: root.sceneId, include_bin: true})
            if (!result) return
            candidates = result.candidates.filter(c => !link || c.kind === link.kind)
            binChoices.currentIndex = candidates.findIndex(c => c.bin_id === dropId)
            error = dropId && binChoices.currentIndex < 0 ? KI18n.i18n("This clip is unavailable or unsupported.") : ""
            open()
            if (binChoices.currentIndex >= 0) binChoices.positionViewAtIndex(binChoices.currentIndex, ListView.Contain)
        }
        function commit() {
            if (!selected) return
            if (root.changeAsset(item ? "replace_asset" : "attach_asset", item, selected.bin_id, item?.alias ?? aliasField.text.trim())) close()
            else error = root.message
        }
        anchors.centerIn: parent
        modal: true
        width: Math.min(520, root.width - 40)
        height: Math.min(480, root.height - 36, 226 + Math.min(8, Math.max(3, candidates.length)) * 32 + (error ? 48 : 0))
        title: item ? KI18n.i18n("Replace %1", item.src) : KI18n.i18n("Link media from the Project Bin")
        contentItem: ColumnLayout {
            spacing: 6
            SettingsField {
                id: search
                placeholderText: KI18n.i18n("Search Project Bin")
                onTextChanged: binChoices.currentIndex = -1
            }
            ListView {
                id: binChoices
                objectName: "motionMediaChoices"
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumHeight: 48
                clip: true
                currentIndex: -1
                model: mediaDialog.filtered
                ScrollBar.vertical: ScrollBar {}
                delegate: SceneItem {
                    required property var modelData
                    required property int index
                    icon.name: modelData.kind === "video" ? "camera-video" : "image-x-generic"
                    text: "[" + modelData.bin_id + "] " + modelData.name
                    highlighted: ListView.isCurrentItem
                    onClicked: binChoices.currentIndex = index
                    ToolTip.visible: hovered
                    ToolTip.text: modelData.name + " (" + modelData.width + " × " + modelData.height + ")"
                }
                Label {
                    anchors.centerIn: parent
                    width: parent.width - 16
                    visible: !binChoices.count
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.Wrap
                    text: KI18n.i18n("No matching media. Import PNG, JPEG, MP4, MOV or M4V into the Project Bin.")
                }
            }
            SettingsField {
                id: aliasField
                visible: !mediaDialog.item
                maximumLength: 64
                placeholderText: KI18n.i18n("Optional alias, e.g. dancer")
                onAccepted: mediaDialog.commit()
            }
            Label {
                Layout.fillWidth: true
                visible: !!mediaDialog.error
                text: mediaDialog.error
                wrapMode: Text.Wrap
            }
            RowLayout {
                Layout.fillWidth: true
                Tool {
                    visible: !!mediaDialog.item
                    symbol: "list-remove"
                    label: KI18n.i18n("Unlink media")
                    onClicked: unlinkDialog.open()
                }
                Item { Layout.fillWidth: true }
                SettingsActionButton { text: KI18n.i18n("Cancel"); onClicked: mediaDialog.close() }
                SettingsActionButton {
                    objectName: "motionMediaCommit"
                    text: mediaDialog.item ? KI18n.i18n("Replace") : KI18n.i18n("Link")
                    enabled: !!mediaDialog.selected && !root.busy
                    highlighted: true
                    onClicked: mediaDialog.commit()
                }
            }
        }
    }
    Dialog {
        id: unlinkDialog
        anchors.centerIn: parent
        modal: true
        width: Math.min(420, root.width - 40)
        title: KI18n.i18n("Unlink media")
        standardButtons: Dialog.Yes | Dialog.Cancel
        Label {
            width: parent.width
            wrapMode: Text.Wrap
            text: KI18n.i18n("Unlink %1? Code using this reference will need updating. The original stays in the Project Bin.", mediaDialog.item?.src ?? "")
        }
        onAccepted: if (root.changeAsset("detach_asset", mediaDialog.item, "", mediaDialog.item.alias)) mediaDialog.close()
    }
    Dialog {
        id: newScene
        anchors.centerIn: parent
        width: 330
        modal: true
        title: KI18n.i18n("New scene")
        standardButtons: Dialog.Ok | Dialog.Cancel
        onOpened: nameField.forceActiveFocus()
        onAccepted: root.createScene()
        SettingsField {
            id: nameField
            width: parent.width
            objectName: "motionName"
            placeholderText: KI18n.i18n("New scene name")
            maximumLength: 64
            onAccepted: newScene.accept()
        }
    }
    Dialog {
        id: addFile
        anchors.centerIn: parent
        width: 330
        modal: true
        title: KI18n.i18n("Add file")
        standardButtons: Dialog.Ok | Dialog.Cancel
        onOpened: fileField.forceActiveFocus()
        onAccepted: {
            const path = fileField.text.trim()
            if (root.call({action:"write", scene_id:root.sceneId, file:path, source:path.endsWith(".json") ? "{}" : ""})) {
                root.refresh()
                root.load(path)
                fileField.clear()
            }
        }
        SettingsField {
            id: fileField
            width: parent.width
            placeholderText: "components/Title.jsx"
            onAccepted: addFile.accept()
        }
    }
    Dialog {
        id: removeScene
        width: 360
        anchors.centerIn: parent
        modal: true
        title: KI18n.i18n("Delete composition?")
        standardButtons: Dialog.Yes | Dialog.Cancel
        Label { text: root.sceneLabel; textFormat: Text.PlainText }
        onAccepted: {
            if (!root.call({action:"remove",scene_id:root.sceneId})) return
            root.selectScene("")
            if (root.scenes.length) root.showScene(root.scenes[0].scene_id)
        }
    }
    component Heading: Label {
        font.weight: Font.DemiBold
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        elide: Text.ElideRight
    }
    component Rule: Rectangle {
        Layout.fillWidth: true
        Layout.preferredHeight: 1
        color: root.line
    }
    component Rail: Rectangle {
        Layout.fillHeight: true
        Layout.preferredWidth: 1
        color: root.line
    }
    component Tool: SettingsIconButton {
        implicitWidth: 29
        implicitHeight: 30
    }
    component SceneItem: SettingsListItem {
        id: entry
        width: ListView.view.width
        leftPadding: 9
        icon.width: 15
        icon.height: 15
        implicitHeight: 32
        background: Rectangle {
            radius: 5
            color: entry.highlighted ? Qt.alpha(root.accent,.17) : entry.hovered ? root.line : "transparent"
        }
        palette.highlightedText: root.palette.text
    }
    ColumnLayout {
        anchors.fill: parent
        spacing: 0
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 0
            spacing: 0
            ColumnLayout {
                Layout.preferredWidth: root.compact ? 156 : Math.min(238,root.width*.18)
                Layout.fillHeight: true
                Layout.maximumWidth: Layout.preferredWidth
                Layout.minimumWidth: Layout.preferredWidth
                Layout.margins: 7
                spacing: 3
                RowLayout {
                    spacing: 0
                    Heading { leftPadding: 4; font.pixelSize: root.compact ? 12 : 14; text: KI18n.i18n("Compositions") + (root.compact ? "" : " (" + root.scenes.length + ")") }
                    Tool {
                        symbol: root.showScenes ? "go-up" : "go-down"
                        label: KI18n.i18n("Compositions")
                        onClicked: root.showScenes = !root.showScenes
                    }
                    Tool {
                        objectName: "motionAddScene"
                        symbol: "list-add"
                        label: KI18n.i18n("New scene")
                        enabled: !root.busy && !root.dirty
                        onClicked: newScene.open()
                    }
                }
                ListView {
                    id: compositions
                    visible: root.showScenes
                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.min(root.height*.35,Math.max(46,contentHeight))
                    clip: true
                    model: root.scenes
                    currentIndex: root.sceneIndex
                    spacing: 3
                    ScrollBar.vertical: ScrollBar {}
                    delegate: SceneItem {
                        id: row
                        required property var modelData
                        highlighted: modelData.scene_id === root.sceneId
                        implicitHeight: 55
                        enabled: !root.busy && !root.dirty
                        onClicked: root.showScene(modelData.scene_id)
                        ToolTip.text: modelData.label
                        ToolTip.visible: hovered
                        contentItem: RowLayout {
                            Rectangle {
                                Layout.preferredWidth: root.compact ? 43 : 65
                                Layout.preferredHeight: root.compact ? 30 : 38
                                radius: 4
                                color: root.palette.alternateBase
                                Image {
                                    id: thumb
                                    anchors.fill: parent
                                    source: root.thumbs[row.modelData.scene_id] || ""
                                    sourceSize.width: 128
                                    fillMode: Image.PreserveAspectFit
                                }
                                Label { anchors.centerIn: parent; visible: thumb.status !== Image.Ready; text: row.modelData.name.slice(0,1) }
                            }
                            ColumnLayout {
                                spacing: 2
                                Heading { text: row.modelData.name; font.pixelSize: 13; textFormat: Text.PlainText }
                                Label { text: row.modelData.scene_id.slice(0,8); font.pixelSize: 11; color: root.muted }
                            }
                        }
                    }
                }
                Rule {}
                RowLayout {
                    Heading { leftPadding: 4; text: KI18n.i18n("Scene files") }
                    Tool {
                        symbol: "document-new"
                        label: KI18n.i18n("Add file")
                        enabled: !!root.sceneId && !root.busy
                        onClicked: addFile.open()
                    }
                }
                ListView {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumHeight: 0
                    clip: true
                    model: root.tree
                    ScrollBar.vertical: ScrollBar {}
                    delegate: SceneItem {
                        required property var modelData
                        leftPadding: 8 + modelData.depth * 14
                        highlighted: root.file === modelData.path
                        icon.name: !modelData.directory ? "file" : root.collapsed.includes(modelData.path) ? "folder" : "folder-open"
                        text: (root.modified.includes(modelData.path) ? "* " : "") + modelData.label
                        enabled: modelData.directory || !root.busy
                        onClicked: {
                            const path = modelData.path
                            if (!modelData.directory) root.load(path)
                            else if (root.collapsed.includes(path)) root.collapsed = root.collapsed.filter(item => item !== path)
                            else root.collapsed = root.collapsed.concat([path])
                        }
                        ToolTip.text: modelData.path
                        ToolTip.visible: hovered
                    }
                }
                Rule { visible: !!root.sceneId }
                RowLayout {
                    visible: !!root.sceneId
                    Heading { leftPadding: 4; text: KI18n.i18n("Media") }
                    Tool {
                        objectName: "motionAddMedia"
                        symbol: "list-add"
                        label: KI18n.i18n("Link media from the Project Bin")
                        enabled: !root.busy
                        onClicked: mediaDialog.show(null)
                    }
                }
                ListView {
                    objectName: "motionAssets"
                    visible: root.assets.length > 0
                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.min(contentHeight, root.height * .23)
                    clip: true
                    model: root.assets
                    ScrollBar.vertical: ScrollBar {}
                    delegate: RowLayout {
                        id: linkRow
                        required property var modelData
                        width: ListView.view.width
                        spacing: 0
                        SettingsListItem {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            enabled: !root.busy
                            icon.name: linkRow.modelData.missing ? "image-missing" : linkRow.modelData.kind === "video" ? "camera-video" : "image-x-generic"
                            icon.width: 15
                            icon.height: 15
                            implicitHeight: 44
                            font.pixelSize: 12
                            text: linkRow.modelData.alias + "\n" + (linkRow.modelData.missing ? KI18n.i18n("Media offline") : linkRow.modelData.name)
                            highlighted: root.selectedId === linkRow.modelData.alias
                            onClicked: mediaDialog.show(linkRow.modelData)
                            ToolTip.visible: hovered
                            ToolTip.text: linkRow.modelData.src + "\n" + (linkRow.modelData.missing ? KI18n.i18n("Media offline") : linkRow.modelData.name)
                        }
                        Tool {
                            symbol: "insert-text"
                            label: KI18n.i18n("Insert at cursor")
                            enabled: !root.busy && !linkRow.modelData.missing && root.file.endsWith(".jsx")
                            onClicked: {
                                root.showCode = true
                                editor.insert(editor.cursorPosition, root.assetTag(linkRow.modelData))
                                editor.forceActiveFocus()
                            }
                        }
                    }
                }
            }
            Rail {}
            ColumnLayout {
                visible: !root.sceneId
                Layout.fillWidth: true
                Layout.fillHeight: true
                Label {
                    Layout.fillWidth: true
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.Wrap
                    text: KI18n.i18n("Create a new scene or open an existing one.")
                }
                SettingsActionButton {
                    Layout.alignment: Qt.AlignHCenter
                    icon.name: "list-add"
                    highlighted: true
                    text: KI18n.i18n("New scene")
                    onClicked: newScene.open()
                }
            }
            SplitView {
                id: split
                visible: !!root.sceneId
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.minimumWidth: 0
                Layout.minimumHeight: 0
                orientation: root.sideBySide && root.width >= 1130 ? Qt.Horizontal : Qt.Vertical
                handle: Rectangle {
                    implicitWidth: 4
                    implicitHeight: 4
                    color: SplitHandle.hovered || SplitHandle.pressed ? root.accent : root.line
                }
                ColumnLayout {
                    SplitView.minimumHeight: 196
                    SplitView.minimumWidth: 280
                    SplitView.fillHeight: true
                    SplitView.fillWidth: true
                    spacing: 4
                    RowLayout {
                        Layout.leftMargin: 12
                        Layout.rightMargin: 8
                        Heading { text: root.scenes[root.sceneIndex]?.name ?? ""; textFormat: Text.PlainText }
                        Label { text: root.projectWidth + " × " + root.projectHeight; font.pixelSize: 11; color: root.muted }
                        Tool {
                            id: grid
                            objectName: "motionTransparency"
                            symbol: "view-grid"
                            checkable: true
                            checked: true
                            label: checked ? KI18n.i18n("Hide transparency grid") : KI18n.i18n("Show transparency grid")
                            onClicked: root.message = checked
                                ? KI18n.i18n("The checkerboard shows transparent areas in the preview only.")
                                : KI18n.i18n("The dark preview background stays transparent in the rendered clip.")
                        }
                        Tool {
                            symbol: "view-refresh"
                            label: KI18n.i18n("Preview")
                            enabled: !root.busy
                            onClicked: root.render(true)
                        }
                    }
                    Item {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.minimumHeight: 0
                        Layout.leftMargin: 12
                        Layout.rightMargin: 12
                        Rectangle {
                            id: screen
                            anchors.centerIn: parent
                            width: Math.min(parent.width,parent.height * root.projectWidth/root.projectHeight)
                            height: width * root.projectHeight/root.projectWidth
                            color: grid.checked ? "#63666c" : "#151619"
                            clip: true
                            Image {
                                visible: grid.checked
                                anchors.fill: parent
                                fillMode: Image.Tile
                                source: "data:image/svg+xml," + encodeURIComponent(
                                    '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"><path fill="#424449" d="M0 0h12v12H0zM12 12h12v12H12z"/></svg>')
                            }
                            Image {
                                id: preview
                                objectName: "motionPreview"
                                anchors.fill: parent
                                visible: !root.showingPlayback
                                fillMode: Image.PreserveAspectFit
                                cache: false
                                Rectangle {
                                    readonly property var box: root.selectedBox
                                    visible: !!box && !!root.previewId
                                    x: (box?.x || 0) * parent.width
                                    y: (box?.y || 0) * parent.height
                                    width: (box?.width || 0) * parent.width
                                    height: (box?.height || 0) * parent.height
                                    color: "transparent"
                                    border.color: root.accent
                                    border.width: 2
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    enabled: !root.busy && !root.playing && !root.dirty && !!root.previewId
                                    onClicked: event => root.selectedId = root.backend.pickElement(
                                        root.previewId, event.x / width, event.y / height)
                                }
                            }
                            Image {
                                id: movie
                                anchors.fill: parent
                                visible: root.showingPlayback
                                cache: false
                                asynchronous: false
                                fillMode: Image.PreserveAspectFit
                            }
                            SettingsActionButton {
                                visible: !root.busy && !root.playing && !root.showingPlayback && preview.status !== Image.Ready
                                anchors.centerIn: parent
                                text: KI18n.i18n("Preview a frame")
                                onClicked: root.render(true)
                            }
                            BusyIndicator {
                                anchors.centerIn: parent
                                running: root.busy || root.buffering
                                visible: running
                            }
                        }
                    }
                    Slider {
                        id: ruler
                        objectName: "motionRuler"
                        Layout.fillWidth: true
                        Layout.preferredHeight: 24
                        padding: 0
                        from: 0
                        to: frame.to
                        stepSize: 1
                        value: frame.value
                        enabled: !root.busy && to > 0
                        Accessible.name: KI18n.i18n("Frame")
                        ToolTip.visible: pressed
                        ToolTip.text: root.clock(Math.round(value))
                        onMoved: if (!pressed) scrub.restart()
                        Timer { id: scrub; interval: 160; onTriggered: if (!ruler.pressed) root.seek(ruler.value) }
                        onPressedChanged: {
                            if (pressed) {
                                scrub.stop()
                                root.stopPlayback()
                            } else if (value !== frame.value || root.showingPlayback) root.seek(value)
                        }
                        // Use the monitor's full clip zone and playhead without binding to the project transport.
                        handle: null
                        background: Rectangle {
                            id: track
                            color: root.palette.base
                            clip: true
                            readonly property real interval: root.seconds < 3 ? 1/root.fps
                                : root.seconds < 30 ? 1 : root.seconds < 150 ? 5
                                : root.seconds < 300 ? 10 : root.seconds < 900 ? 30
                                : root.seconds < 1800 ? 60 : 300
                            readonly property real tick: width * interval / root.seconds
                            Rectangle {
                                anchors.bottom: parent.bottom
                                width: parent.width
                                height: parent.height / 2
                                color: root.palette.highlight
                                opacity: .8
                            }
                            Repeater {
                                model: Math.ceil(root.seconds / track.interval)
                                Rectangle {
                                    required property int index
                                    x: Math.round(index * track.tick)
                                    anchors.bottom: parent.bottom
                                    width: 1
                                    height: parent.height / (index % 5 ? 4 : 2)
                                    color: root.palette.windowText
                                    opacity: .5
                                }
                            }
                            Wunjo.TimelinePlayhead {
                                width: track.height
                                height: track.height / 2
                                x: ruler.position * track.width - width / 2
                                color: root.palette.windowText
                            }
                        }
                    }
                    RowLayout {
                        Layout.alignment: Qt.AlignHCenter
                        spacing: 2
                        Label { text: root.clock(frame.value); font.family: "monospace"; font.pixelSize: 12 }
                        Tool { symbol: "media-skip-backward"; label: KI18n.i18n("Previous frame"); enabled: !root.busy && frame.value>0; onClicked: root.seek(frame.value-1) }
                        Tool {
                            objectName: "motionPlay"
                            symbol: root.playing ? "media-playback-pause" : "media-playback-start"
                            label: root.playing ? KI18n.i18n("Pause") : KI18n.i18n("Play")
                            enabled: !root.busy
                            onClicked: root.togglePlay()
                        }
                        Tool { symbol: "media-skip-forward"; label: KI18n.i18n("Next frame"); enabled: !root.busy && frame.value<frame.to; onClicked: root.seek(frame.value+1) }
                        Label { text: root.clock(root.frameCount); font.family: "monospace"; font.pixelSize: 12; color: root.muted }
                    }
                }
                ColumnLayout {
                    SplitView.preferredWidth: root.width*.3
                    SplitView.minimumWidth: root.showCode ? 280 : 40
                    SplitView.preferredHeight: root.height*.33
                    SplitView.minimumHeight: root.showCode ? 110 : 34
                    SplitView.maximumHeight: root.showCode ? root.height : 34
                    spacing: 0
                    RowLayout {
                        spacing: 0
                        Layout.fillWidth: true
                        RowLayout {
                            id: tabSpace
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            spacing: 0
                            Tool {
                                objectName: "motionTabsBack"
                                visible: tabBar.overflow
                                symbol: "go-previous"
                                label: KI18n.i18n("Scroll tabs left")
                                enabled: !tabBar.atXBeginning
                                onClicked: tabBar.shift(-tabBar.width * .8)
                            }
                            ListView {
                                id: tabBar
                                objectName: "motionTabs"
                                Layout.fillWidth: true
                                Layout.minimumWidth: 0
                                Layout.preferredHeight: 34
                                clip: true
                                orientation: ListView.Horizontal
                                boundsBehavior: Flickable.StopAtBounds
                                highlightMoveDuration: 0
                                model: root.tabs
                                currentIndex: root.tabs.indexOf(root.file)
                                readonly property bool overflow: contentWidth > tabSpace.width
                                function reveal() {
                                    if (currentIndex >= 0) positionViewAtIndex(currentIndex, ListView.Contain)
                                }
                                function shift(delta) {
                                    contentX = Math.max(originX, Math.min(originX + contentWidth - width, contentX + delta))
                                }
                                onWidthChanged: Qt.callLater(reveal)
                                WheelHandler {
                                    enabled: tabBar.overflow
                                    onWheel: event => tabBar.shift(-(event.angleDelta.x || event.angleDelta.y))
                                }
                                delegate: Row {
                                    id: tab
                                    required property string modelData
                                    height: tabBar.height
                                    onWidthChanged: if (root.file === modelData) Qt.callLater(tabBar.reveal)
                                    UnderlineTabButton {
                                        objectName: "motionTab-" + tab.modelData
                                        width: Math.max(48, Math.min(implicitWidth, 190, tabBar.width - 26))
                                        leftPadding: 9
                                        rightPadding: 5
                                        text: root.tabLabel(tab.modelData)
                                        palette.link: Math.abs(root.accent.hslLightness - root.color.hslLightness) < .3
                                            ? Qt.tint(root.accent, Qt.alpha(root.palette.windowText, .55)) : root.accent
                                        checked: root.file === tab.modelData
                                        checkable: false
                                        enabled: !root.busy
                                        onClicked: root.load(tab.modelData)
                                        ToolTip.visible: hovered
                                        ToolTip.delay: 450
                                        ToolTip.text: tab.modelData
                                        TapHandler {
                                            acceptedButtons: Qt.MiddleButton
                                            onTapped: root.closeTab(tab.modelData)
                                        }
                                    }
                                    Tool {
                                        objectName: "motionClose-" + tab.modelData
                                        implicitWidth: 26
                                        anchors.verticalCenter: parent.verticalCenter
                                        symbol: "window-close"
                                        symbolSize: 13
                                        label: KI18n.i18n("Close %1", tab.modelData)
                                        enabled: !root.busy
                                        onClicked: root.closeTab(tab.modelData)
                                    }
                                }
                            }
                            Tool {
                                objectName: "motionTabsForward"
                                visible: tabBar.overflow
                                symbol: "go-next"
                                label: KI18n.i18n("Scroll tabs right")
                                enabled: !tabBar.atXEnd
                                onClicked: tabBar.shift(tabBar.width * .8)
                            }
                        }
                        Tool {
                            id: undoEdit
                            property bool available: false
                            objectName: "motionUndo"
                            symbol: "edit-undo"
                            label: KI18n.i18n("Undo last edit")
                            enabled: !!root.file && available && !root.busy
                            onClicked: editor.undo()
                        }
                        Tool {
                            id: redoEdit
                            property bool available: false
                            objectName: "motionRedo"
                            symbol: "edit-redo"
                            label: KI18n.i18n("Redo last edit")
                            enabled: !!root.file && available && !root.busy
                            onClicked: editor.redo()
                        }
                        Tool {
                            visible: root.width >= 1130
                            symbol: root.sideBySide ? "view-split-top-bottom" : "view-split-left-right"
                            label: KI18n.i18n("Switch layout")
                            onClicked: { root.showCode = true; root.sideBySide = !root.sideBySide }
                        }
                        Tool {
                            symbol: root.showCode ? "go-down" : "go-up"
                            label: KI18n.i18n("Toggle code editor")
                            onClicked: { root.sideBySide = false; root.showCode = !root.showCode }
                        }
                    }
                    Rule {}
                    Label {
                        visible: root.showCode && !root.file
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        color: root.muted
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                        text: KI18n.i18n("Select a scene file to edit it.")
                        wrapMode: Text.Wrap
                    }
                    RowLayout {
                        visible: root.showCode && !!root.file
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        Layout.minimumHeight: 0
                        spacing: 0
                        Rectangle {
                            Layout.preferredWidth: 48
                            Layout.fillHeight: true
                            color: root.palette.base
                            clip: true
                            Text {
                                x: 0
                                y: editor.topPadding - (scroll.contentItem as Flickable).contentY
                                width: parent.width - 6
                                text: Array.from({length:Math.min(5000,editor.lineCount)},(_,i)=>i+1).join("\n")
                                font: editor.font
                                color: root.muted
                                horizontalAlignment: Text.AlignRight
                            }
                        }
                        ScrollView {
                            id: scroll
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            Layout.minimumWidth: 0
                            Layout.minimumHeight: 0
                            clip: true
                            TextArea {
                                id: editor
                                objectName: "motionCode"
                                readOnly: !root.file || root.busy
                                textFormat: TextEdit.PlainText
                                font.family: "monospace"
                                font.pixelSize: 14
                                selectByMouse: true
                                wrapMode: TextEdit.NoWrap
                                padding: 8
                                background: Rectangle { color: root.palette.base }
                            }
                        }
                    }
                }
            }
            Rail {}
            ColumnLayout {
                visible: !!root.sceneId
                Layout.preferredWidth: root.compact ? 174 : Math.min(260,root.width*.19)
                Layout.minimumWidth: Layout.preferredWidth
                Layout.maximumWidth: Layout.preferredWidth
                Layout.fillHeight: true
                Layout.margins: 10
                spacing: 8
                Heading { text: KI18n.i18n("Parameters"); Layout.preferredHeight: 26 }
                Rule {}
                EditorComboBox {
                    objectName: "motionElement"
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    enabled: !root.dirty && !root.busy
                    model: [KI18n.i18n("Composition")].concat(root.choices.map(key=>root.controls[key]?.label || key))
                    currentIndex: 1 + root.choices.indexOf(root.selectedId)
                    onActivated: index => root.choose(index ? root.choices[index-1] : "")
                }
                Label {
                    Layout.fillWidth: true
                    color: root.muted
                    font.pixelSize: 12
                    text: root.selectedId ? KI18n.i18n("Click the background for composition settings.")
                                          : KI18n.i18n("Click an object in the preview or choose it from the list.")
                    wrapMode: Text.Wrap
                }
                Rule {}
                ScrollView {
                    id: inspector
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumHeight: 0
                    contentWidth: availableWidth
                    clip: true
                    enabled: !root.dirty && !root.busy
                    ColumnLayout {
                        width: inspector.availableWidth
                        spacing: 8
                        ColumnLayout {
                            visible: !root.selectedId
                            Label { text: KI18n.i18n("Duration (s)") }
                            RowLayout {
                                SettingsField {
                                    id: durationField
                                    objectName: "motionDuration"
                                    text: String(root.seconds)
                                    validator: DoubleValidator { bottom: 0; top: root.maxSeconds; decimals: 3 }
                                    onAccepted: root.changeDuration()
                                }
                                Tool { symbol: "dialog-ok-apply"; label: KI18n.i18n("Apply"); onClicked: root.changeDuration() }
                            }
                            Label { text: KI18n.i18n("Frame") }
                            NumberInput {
                                id: frame
                                Layout.fillWidth: true
                                from: 0
                                to: root.frameCount-1
                                editable: true
                                onValueModified: root.seek(value)
                            }
                        }
                        SettingsActionButton {
                            visible: !!root.selectedAsset
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            icon.name: "edit-find-replace"
                            text: KI18n.i18n("Replace media")
                            onClicked: mediaDialog.show(root.selectedAsset)
                        }
                        Repeater {
                            model: root.fields
                            delegate: ColumnLayout {
                                required property string modelData
                                Layout.fillWidth: true
                                Label { text: parent.modelData; textFormat: Text.PlainText; elide: Text.ElideRight; Layout.fillWidth: true }
                                RowLayout {
                                    property string fieldKey: parent.modelData
                                    Rectangle {
                                        visible: /^#[a-fA-F0-9]{6}$/.test(fieldInput.text)
                                        color: visible ? fieldInput.text : "transparent"
                                        implicitWidth: 20
                                        implicitHeight: 20
                                        radius: 4
                                        border.color: root.line
                                    }
                                    SettingsField {
                                        id: fieldInput
                                        text: String(root.values[parent.fieldKey] ?? "")
                                        onAccepted: root.applyField(parent.fieldKey,text)
                                    }
                                    Tool {
                                        symbol: "dialog-ok-apply"
                                        label: KI18n.i18n("Apply")
                                        onClicked: root.applyField(parent.fieldKey,fieldInput.text)
                                    }
                                }
                            }
                        }
                        Label {
                            visible: !!root.selectedId && !root.fields.length && !root.selectedAsset
                            Layout.fillWidth: true
                            wrapMode: Text.Wrap
                            text: KI18n.i18n("Edit this object in the source.")
                        }
                    }
                }
                Rule {}
                Label {
                    Layout.fillWidth: true
                    font.pixelSize: 12
                    color: root.muted
                    text: KI18n.i18n("Rendering updates this clip in the bin and on the timeline.")
                    wrapMode: Text.Wrap
                }
                RowLayout {
                    spacing: 0
                    enabled: !root.busy
                    SettingsActionButton {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        highlighted: true
                        icon.name: "video"
                        text: KI18n.i18n("Render clip")
                        onClicked: root.render(false)
                    }
                    SettingsActionButton {
                        objectName: "motionMenuButton"
                        highlighted: true
                        display: AbstractButton.IconOnly
                        icon.name: "go-down"
                        text: KI18n.i18n("Composition actions")
                        ToolTip.visible: hovered
                        ToolTip.text: text
                        ToolTip.delay: 450
                        onClicked: actions.open()
                        EditorMenu {
                            id: actions
                            objectName: "motionActions"
                            implicitWidth: Math.max(244, contentWidth + leftPadding + rightPadding)
                            x: parent.width - width
                            y: -height - 4
                            MenuItem { text: KI18n.i18n("Save source"); icon.name: "document-save"; enabled: root.dirty; onTriggered: root.save() }
                            MenuItem {
                                text: KI18n.i18n("Reload current file")
                                icon.name: "view-refresh"
                                enabled: !!root.file
                                onTriggered: root.modified.includes(root.file) ? reloadDialog.open() : root.reload(true)
                            }
                            MenuItem {
                                text: KI18n.i18n("Render all compositions")
                                icon.name: "document-save-all"
                                onTriggered: {
                                    if (!root.save()) return
                                    root.queue = root.scenes.map(item=>item.scene_id).filter(id=>id!==root.sceneId)
                                    root.startJob("render",root.sceneId)
                                }
                            }
                            MenuSeparator {}
                            MenuItem {
                                text: KI18n.i18n("Duplicate composition")
                                icon.name: "edit-copy"
                                onTriggered: {
                                    if (!root.save()) return
                                    const copy = root.call({action:"duplicate",scene_id:root.sceneId})
                                    if (copy) root.showScene(copy.scene_id)
                                }
                            }
                            MenuItem { text: KI18n.i18n("Export source…"); enabled: !root.dirty; icon.name: "document-export"; onTriggered: exportDialog.open() }
                            MenuSeparator {}
                            MenuItem { text: KI18n.i18n("Delete composition"); enabled: !root.dirty; icon.name: "edit-delete"; onTriggered: removeScene.open() }
                        }
                    }
                }
            }
        }
        Rule {}
        RowLayout {
            Layout.fillWidth: true
            Layout.leftMargin: 10
            Layout.rightMargin: 10
            Layout.minimumHeight: 25
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                text: root.message || root.sceneLabel
                textFormat: Text.PlainText
                elide: Text.ElideRight
                ToolTip.visible: infoHover.hovered && truncated
                ToolTip.text: text
                HoverHandler { id: infoHover }
            }
            Label { color: root.muted; text: root.fps.toFixed(2) + " fps" }
        }
    }
}
