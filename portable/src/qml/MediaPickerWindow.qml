// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtCore
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import Qt.labs.folderlistmodel
import org.kde.ki18n
import org.kde.kirigami as Kirigami

ClipJobWindow {
    id: root
    title: initial.title
    readonly property bool saving: !!initial.saving
    readonly property bool opening: !!initial.opening
    readonly property bool singleFile: opening && !initial.multiple
    readonly property bool importing: !saving && !opening && !attaching
    readonly property bool attaching: !!initial.attachments
    property var paths: []
    property int anchorRow: -1
    preferredWidth: 740
    submitText: opening ? KI18n.i18n("Open") : saving ? KI18n.i18n("Save") : attaching ? KI18n.i18n("Attach") : KI18n.i18n("Import")
    canSubmit: saving ? name.text.trim().length > 0 : paths.length > 0
    onSubmitted: {
        if (backend.confirm(root, files.folder, paths, name.text,
                            {sequence: sequence.checked, flatten: flatten.checked, source: source.checked, filterIndex: filters.currentIndex})) close()
    }

    function navigate(url) {
        if (!url || !url.toString().length) return
        files.folder = url
        address.text = backend.localPath(url)
        addressError.visible = false
        paths = []
        anchorRow = -1
        list.currentIndex = -1
        list.positionViewAtBeginning()
    }
    function filesInRange(first: int, last: int): list<string> {
        const selection = []
        for (let i = first; i <= last; ++i) {
            if (importing || !files.isFolder(i))
                selection.push(files.get(i, "filePath"))
        }
        return selection
    }
    function select(index: int, modifiers: int) {
        if (index < 0 || index >= files.count) return
        const path = files.get(index, "filePath")
        list.currentIndex = index
        if ((opening || attaching) && files.isFolder(index)) {
            if (singleFile || !(modifiers & Qt.ControlModifier)) paths = []
        } else if (singleFile) {
            paths = [path]
        } else if (saving) {
            if (!files.isFolder(index)) name.text = files.get(index, "fileName")
            paths = [path]
        } else if (modifiers & Qt.ShiftModifier && anchorRow >= 0) {
            paths = filesInRange(Math.min(index, anchorRow), Math.max(index, anchorRow))
            return
        } else if (modifiers & Qt.ControlModifier) {
            paths = paths.includes(path) ? paths.filter(p => p !== path) : paths.concat(path)
        } else {
            paths = [path]
        }
        anchorRow = index
    }
    function activate(index: int) {
        if (index < 0) return
        if (files.isFolder(index)) navigate(files.get(index, "fileUrl"))
        else {
            select(index, 0)
            submit()
        }
    }

    Shortcut {
        sequence: "Ctrl+L"
        enabled: root.opening
        onActivated: {
            address.forceActiveFocus()
            address.selectAll()
        }
    }

    FolderListModel {
        id: files
        objectName: "files"
        folder: root.initial.folder
        showDirsFirst: true
        showOnlyReadable: true
        caseSensitive: false
        nameFilters: {
            const label = filters.currentText
            return label ? label.slice(label.lastIndexOf("(") + 1, -1).split(" ") : ["*"]
        }
    }
    Dialogs.FolderDialog {
        id: folders
        currentFolder: files.folder
        onAccepted: root.navigate(selectedFolder)
    }
    RowLayout {
        Layout.fillWidth: true
        spacing: 4
        SettingsIconButton {
            symbol: "go-home"
            label: KI18n.i18n("Home")
            onClicked: root.navigate(root.initial.home)
        }
        SettingsIconButton {
            symbol: "go-up"
            label: KI18n.i18n("Up")
            enabled: files.parentFolder.toString().length > 0 && files.parentFolder !== files.folder
            onClicked: root.navigate(files.parentFolder)
        }
        SettingsField {
            id: address
            Layout.fillWidth: true
            text: root.backend.localPath(files.folder)
            Accessible.name: KI18n.i18n("Folder")
            onAccepted: {
                const target = root.backend.folder(text)
                if (target.toString().length) root.navigate(target)
                else addressError.visible = true
            }
        }
        SettingsIconButton {
            visible: !root.opening
            symbol: "folder-open"
            label: KI18n.i18n("Choose Folder")
            onClicked: folders.open()
        }
        SettingsIconButton {
            visible: !root.attaching
            symbol: "folder-new"
            label: KI18n.i18n("New Folder")
            onClicked: root.navigate(root.backend.newFolder(root, files.folder))
        }
    }
    Label {
        id: addressError
        visible: false
        text: KI18n.i18n("Cannot open this folder.")
    }
    Rectangle {
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.preferredHeight: 300
        Layout.minimumHeight: 100
        color: root.palette.base
        border.color: root.palette.mid
        radius: 5
        ListView {
            id: places
            visible: root.opening
            anchors.left: parent.left
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            anchors.margins: 5
            readonly property bool compact: root.width < 590
            width: compact ? 36 : 176
            clip: true
            spacing: 2
            model: root.opening ? [
                { location: StandardPaths.HomeLocation, icon: "go-home" },
                { location: StandardPaths.DesktopLocation, icon: "video-display" },
                { location: StandardPaths.DownloadLocation, icon: "download" },
                { location: StandardPaths.DocumentsLocation, icon: "folder" },
                { location: StandardPaths.MusicLocation, icon: "audio-x-generic" },
                { location: StandardPaths.PicturesLocation, icon: "image-x-generic" },
                { location: StandardPaths.MoviesLocation, icon: "video" }
            ] : []
            delegate: ItemDelegate {
                id: shortcut
                required property var modelData
                readonly property url target: StandardPaths.writableLocation(modelData.location)
                width: places.width
                height: 34
                text: modelData.location === StandardPaths.DownloadLocation ? KI18n.i18n("Downloads")
                                                                             : StandardPaths.displayName(modelData.location)
                padding: 8
                contentItem: RowLayout {
                    spacing: 8
                    Kirigami.Icon {
                        Layout.preferredWidth: 16
                        Layout.preferredHeight: 16
                        source: shortcut.modelData.icon
                        isMask: true
                        color: placeName.color
                    }
                    Label {
                        id: placeName
                        visible: !places.compact
                        Layout.fillWidth: true
                        color: shortcut.highlighted ? root.palette.highlightedText : root.palette.text
                        text: shortcut.text
                        elide: Text.ElideRight
                    }
                }
                highlighted: target === files.folder
                ToolTip.visible: hovered
                ToolTip.delay: 450
                ToolTip.text: text + "\n" + root.backend.localPath(target)
                onClicked: {
                    const folder = root.backend.folder(root.backend.localPath(target))
                    if (folder.toString().length) root.navigate(folder)
                    else addressError.visible = true
                }
            }
        }
        Rectangle {
            visible: places.visible
            anchors.left: places.right
            anchors.leftMargin: 5
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            width: 1
            color: root.palette.mid
        }
        ListView {
            id: list
            objectName: "mediaEntries"
            anchors.fill: parent
            anchors.margins: 5
            anchors.leftMargin: places.visible ? places.width + 16 : 5
            clip: true
            currentIndex: -1
            focus: root.opening
            model: files
            ScrollBar.vertical: ScrollBar { id: scroll }
            Keys.onSpacePressed: event => root.select(currentIndex, event.modifiers | Qt.ControlModifier)
            Keys.onReturnPressed: root.activate(currentIndex)
            Keys.onPressed: event => {
                if (event.key === Qt.Key_Backspace) {
                    root.navigate(files.parentFolder)
                    event.accepted = true
                    return
                }
                if (!root.saving && !root.singleFile && event.matches(StandardKey.SelectAll)) {
                    root.paths = root.filesInRange(0, files.count - 1)
                    event.accepted = true
                }
            }
            delegate: ItemDelegate {
                id: row
                required property int index
                required property string filePath
                required property real fileSize
                required property string fileName
                required property bool fileIsDir
                width: list.width - (scroll.visible ? scroll.width + 4 : 0)
                height: Math.max(32, label.implicitHeight + 10)
                leftPadding: 8
                rightPadding: 8
                highlighted: root.paths.includes(filePath)
                background: Rectangle {
                    radius: 4
                    color: row.highlighted ? root.palette.highlight : row.hovered ? root.palette.alternateBase : "transparent"
                    border.width: list.activeFocus && row.ListView.isCurrentItem ? 1 : 0
                    border.color: root.palette.highlight
                }
                contentItem: RowLayout {
                    spacing: 8
                    Kirigami.Icon {
                        Layout.preferredWidth: 16
                        Layout.preferredHeight: 16
                        source: row.fileIsDir ? "folder" : "file"
                        isMask: true
                        color: label.color
                    }
                    Label {
                        id: label
                        Layout.fillWidth: true
                        text: row.fileName
                        textFormat: Text.PlainText
                        color: row.highlighted ? root.palette.highlightedText : root.palette.text
                        elide: Text.ElideMiddle
                        ToolTip.visible: truncated && row.hovered
                        ToolTip.delay: 450
                        ToolTip.text: text
                    }
                    Label {
                        visible: root.attaching && !row.fileIsDir
                        text: Qt.locale().formattedDataSize(row.fileSize, 1)
                        color: label.color
                        opacity: row.highlighted ? 1 : 0.76
                    }
                }
                TapHandler {
                    onTapped: eventPoint => {
                        list.forceActiveFocus()
                        root.select(row.index, point.modifiers)
                    }
                    onDoubleTapped: root.activate(row.index)
                }
            }
        }
        Label {
            anchors.centerIn: list
            width: list.width
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.Wrap
            visible: !files.count
            text: files.status === FolderListModel.Loading ? KI18n.i18n("Loading…") : KI18n.i18n("No matching files")
        }
    }
    SettingsField {
        id: name
        objectName: "saveFileName"
        focus: visible
        onActiveFocusChanged: if (activeFocus) select(0, text.lastIndexOf(".") > 0 ? text.lastIndexOf(".") : text.length)
        visible: root.saving
        text: root.initial.name || ""
        Accessible.name: KI18n.i18n("File name")
        onAccepted: root.submit()
    }
    EditorComboBox {
        id: filters
        objectName: "fileFilters"
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        visible: count > 0
        model: root.initial.filters
        indicator: Kirigami.Icon {
            x: filters.mirrored ? filters.leftPadding : filters.width - width - filters.rightPadding
            y: (filters.height - height) / 2
            width: 16
            height: 16
            source: "go-down"
            isMask: true
            color: filters.palette.text
        }
        onActivated: {
            root.paths = []
            root.anchorRow = -1
        }
    }
    CheckBox {
        id: sequence
        visible: root.importing
        text: KI18n.i18n("Import image sequence")
        checked: !!root.initial.sequence
        ToolTip.visible: hovered
        ToolTip.text: KI18n.i18n("When enabled, Wunjo will look for other images with the same name pattern and import them as an image sequence.")
    }
    CheckBox {
        id: flatten
        visible: root.importing
        text: KI18n.i18n("Ignore subfolder structure")
        checked: !!root.initial.flatten
        ToolTip.visible: hovered
        ToolTip.text: KI18n.i18n("Do not create subfolders in Project Bin")
    }
    CheckBox {
        id: source
        visible: !!root.initial.showSource
        text: KI18n.i18n("Export image using source resolution")
        checked: visible && !!root.initial.source
    }
}
