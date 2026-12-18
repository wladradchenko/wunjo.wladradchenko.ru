/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import QtQuick.Templates as T
import org.kde.ki18n

Control {
    id: root
    required property var controller
    readonly property var clip: controller.clip
    readonly property var audio: controller.audioControls
    padding: 0
    background: Rectangle { color: root.palette.window }

    SystemPalette { id: colors }

    component PageScrollBar: ScrollBar {
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        anchors.right: parent.right
        anchors.rightMargin: 2
        policy: ScrollBar.AsNeeded
    }

    component Page: ScrollView {
        id: page
        background: Rectangle { color: colors.base }
        rightPadding: verticalBar.width + 8
        clip: true
        contentWidth: availableWidth
        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
        ScrollBar.vertical: PageScrollBar {
            id: verticalBar
            parent: page
        }
    }

    component EmptyMessage: Label {
        Layout.fillWidth: true
        topPadding: 8
        bottomPadding: 8
        leftPadding: 8
        rightPadding: 8
        wrapMode: Text.Wrap
        horizontalAlignment: Text.AlignHCenter
        color: colors.text
        opacity: 0.75
    }

    component DataRows: Column {
        id: tableRows
        required property var rows
        Repeater {
            model: tableRows.rows
            Rectangle {
                id: dataRow
                required property int index
                required property var modelData
                readonly property bool separator: modelData.label.length === 0 && modelData.value.length === 0
                width: tableRows.width
                height: separator ? 9 : Math.max(labelText.implicitHeight, valueText.implicitHeight) + 8
                color: index % 2 ? colors.alternateBase : colors.base

                Rectangle {
                    visible: dataRow.separator
                    anchors.verticalCenter: parent.verticalCenter
                    width: parent.width
                    height: 1
                    color: colors.mid
                }
                Label {
                    id: labelText
                    visible: !dataRow.separator
                    x: 8
                    y: 4
                    width: Math.max(0, (dataRow.width - 24) * 0.44)
                    text: dataRow.modelData.label
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                }
                Label {
                    id: valueText
                    visible: !dataRow.separator
                    x: labelText.x + labelText.width + 8
                    y: 4
                    width: Math.max(0, dataRow.width - x - 8)
                    text: dataRow.modelData.value
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                }
            }
        }
    }

    component RowButton: T.ToolButton {
        id: button
        checkable: true
        hoverEnabled: true
        implicitWidth: contentItem.implicitWidth + 12
        implicitHeight: contentItem.implicitHeight + 8
        leftPadding: 6
        rightPadding: 6
        topPadding: 4
        bottomPadding: 4
        background: Rectangle {
            color: button.checked ? button.palette.highlight : button.hovered ? button.palette.alternateBase : "transparent"
            border.width: button.visualFocus ? 1 : 0
            border.color: button.palette.highlight
            radius: 3
        }
        contentItem: Label {
            text: button.text
            textFormat: Text.PlainText
            color: button.checked ? button.palette.highlightedText : button.palette.text
            elide: Text.ElideMiddle
        }
    }

    contentItem: ColumnLayout {
        spacing: 2

        Label {
            Layout.fillWidth: true
            Layout.leftMargin: 8
            Layout.rightMargin: 8
            Layout.topMargin: 4
            text: root.clip.name
            textFormat: Text.PlainText
            font.weight: Font.DemiBold
            wrapMode: Text.Wrap
            maximumLineCount: 2
            elide: Text.ElideMiddle
            HoverHandler { id: nameHover }
            ToolTip.visible: truncated && nameHover.hovered
            ToolTip.text: text
        }

        RowButton {
            Layout.fillWidth: true
            Layout.leftMargin: 2
            Layout.rightMargin: 2
            visible: root.clip.path.length > 0
            checkable: false
            text: root.clip.path
            palette.text: colors.accent
            ToolTip.delay: 650
            ToolTip.visible: hovered
            ToolTip.text: root.clip.path + "\n" + KI18n.i18n("Show in file manager")
            onClicked: root.controller.revealFile()
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.margins: 5
            visible: root.clip.variableRate
            Label {
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                text: KI18n.i18n("File uses a variable frame rate, not recommended")
            }
            Button {
                text: KI18n.i18n("Transcode")
                onClicked: root.controller.transcode()
            }
        }

        TabBar {
            id: tabs
            Layout.fillWidth: true
            Layout.preferredWidth: 1
            implicitWidth: 0
            currentIndex: root.controller.page
            property bool ready: false
            Component.onCompleted: ready = true
            onCurrentIndexChanged: {
                if (ready && currentIndex !== root.controller.page)
                    root.controller.activatePage(currentIndex)
            }

            Repeater {
                model: [
                    { title: KI18n.i18n("File info"), icon: "edit-find" },
                    { title: KI18n.i18n("Properties"), icon: "document-edit" },
                    { title: KI18n.i18n("Audio Properties"), icon: "audio-volume-high" },
                    { title: KI18n.i18n("Metadata"), icon: "view-grid" },
                    { title: KI18n.i18n("Analysis"), icon: "visibility" }
                ]
                UnderlineTabButton {
                    required property int index
                    required property var modelData
                    width: (root.availableWidth - tabs.leftPadding - tabs.rightPadding - 4 * tabs.spacing) / 5
                    leftPadding: 5
                    rightPadding: 5
                    text: root.width >= 625 ? modelData.title : ""
                    Accessible.name: modelData.title
                    icon.name: modelData.icon
                    enabled: index !== 0 || root.clip.fileInfoAvailable
                    ToolTip.delay: 500
                    ToolTip.visible: hovered
                    ToolTip.text: modelData.title
                }
            }

            Connections {
                target: root.controller
                function onPageChanged() { tabs.currentIndex = root.controller.page }
            }
        }

        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            currentIndex: root.controller.page

            Page {
                id: infoPage
                ColumnLayout {
                    width: infoPage.availableWidth
                    spacing: 0
                    DataRows {
                        Layout.fillWidth: true
                        rows: root.controller.fileInfo
                    }
                    EmptyMessage {
                        visible: root.controller.fileInfo.length === 0
                        text: KI18n.i18n("No file information")
                    }
                }
            }

            Page {
                id: propertiesPage
                ColumnLayout {
                    width: propertiesPage.availableWidth
                    spacing: 2
                    Button {
                        Layout.fillWidth: true
                        Layout.margins: 6
                        visible: root.clip.editable
                        text: KI18n.i18n("Edit Clip")
                        onClicked: root.controller.openClipEditor()
                    }
                    Repeater {
                        model: root.controller.fields.length
                        PropertyField {
                            required property int index
                            modelData: root.controller.fields[index] ?? {type: "", label: "", key: ""}
                            Layout.fillWidth: true
                        }
                    }
                    EmptyMessage {
                        visible: !root.clip.editable && root.controller.fields.length === 0
                        text: KI18n.i18n("No editable properties")
                    }
                }
            }

            Page {
                id: audioPage
                ColumnLayout {
                    width: audioPage.availableWidth
                    spacing: 3
                    CheckBox {
                        visible: root.controller.audioStreams.length > 0
                        text: KI18n.i18n("Audio streams")
                        checked: root.audio.enabled
                        onClicked: root.controller.setAudioEnabled(checked)
                    }
                    Repeater {
                        model: root.controller.audioStreams.length
                        AudioStreamRow {
                            required property int index
                            modelData: root.controller.audioStreams[index] ?? {title: ""}
                            Layout.fillWidth: true
                            Layout.leftMargin: 5
                            Layout.rightMargin: 5
                        }
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.margins: 5
                        visible: root.controller.audioStreams.length > 0
                        enabled: root.audio.selected >= 0
                        CheckBox {
                            text: KI18n.i18n("Normalize")
                            checked: root.audio.normalize
                            onClicked: root.controller.setAudioEffect("normalize", Number(checked))
                        }
                        CheckBox {
                            text: KI18n.i18n("Swap channels")
                            checked: root.audio.swap
                            onClicked: root.controller.setAudioEffect("swap", Number(checked))
                        }
                        RowLayout {
                            Label { text: KI18n.i18n("Copy channel:") }
                            Repeater {
                                model: [1, 2]
                                CheckBox {
                                    required property int modelData
                                    text: String(modelData)
                                    checked: root.audio.copy === modelData
                                    onClicked: root.controller.setAudioEffect("copy", checked ? modelData : 0)
                                }
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: KI18n.i18n("Gain:") }
                            NumberInput {
                                editable: true
                                from: -100
                                to: 60
                                value: root.audio.gain
                                onValueModified: root.controller.setAudioEffect("gain", value)
                            }
                            Label { text: KI18n.i18n("dB") }
                        }
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        Layout.margins: 5
                        visible: root.controller.audioStreams.length > 0
                        Label { text: KI18n.i18n("Audio sync:") }
                        NumberInput {
                            editable: true
                            from: -1000
                            to: 1000
                            value: root.audio.sync
                            onValueModified: root.controller.setAudioSync(value)
                        }
                        Label { text: KI18n.i18n("ms") }
                    }
                    EmptyMessage {
                        visible: root.controller.audioStreams.length === 0
                        text: KI18n.i18n("No audio streams")
                    }
                }
            }

            Page {
                id: metadataPage
                Column {
                    id: metadataSections
                    width: metadataPage.availableWidth
                    spacing: 2
                    EmptyMessage {
                        width: metadataSections.width
                        visible: root.controller.metadata.length === 0
                        text: KI18n.i18n("No metadata")
                    }
                    Repeater {
                        model: root.controller.metadata
                        Column {
                            id: section
                            required property var modelData
                            width: metadataSections.width
                            CheckBox {
                                id: disclosure
                                checked: true
                                text: section.modelData.title
                            }
                            DataRows {
                                width: section.width
                                rows: section.modelData.rows
                                visible: disclosure.checked
                            }
                        }
                    }
                }
            }

            ColumnLayout {
                id: analysisPage
                property int selectedRow: -1
                spacing: 2

                Rectangle {
                    id: analysisViewport
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    color: colors.base

                    ListView {
                        id: analysisList
                        anchors.fill: parent
                        anchors.rightMargin: analysisScrollBar.width + 8
                        model: root.controller.analyses
                        clip: true
                        currentIndex: analysisPage.selectedRow
                        onCountChanged: {
                            if (analysisPage.selectedRow >= count)
                                analysisPage.selectedRow = -1
                        }
                        ScrollBar.vertical: PageScrollBar {
                            id: analysisScrollBar
                            parent: analysisViewport
                        }
                        delegate: SettingsListItem {
                            id: analysisRow
                            required property int index
                            required property var modelData
                            width: analysisList.width
                            text: modelData.value.length > 0 ? modelData.label + "  " + modelData.value : modelData.label
                            Accessible.name: modelData.label
                            ToolTip.delay: 650
                            ToolTip.visible: hovered
                            ToolTip.text: modelData.value
                            highlighted: analysisPage.selectedRow === index
                            onClicked: analysisPage.selectedRow = index
                            DragHandler {
                                target: null
                                onActiveChanged: {
                                    if (active)
                                        root.controller.dragAnalysis(analysisRow.index)
                                }
                            }
                        }
                        Keys.onDeletePressed: root.controller.removeAnalysis(currentIndex)
                        Keys.onUpPressed: analysisPage.selectedRow = Math.max(0, analysisPage.selectedRow - 1)
                        Keys.onDownPressed: analysisPage.selectedRow = Math.min(count - 1, analysisPage.selectedRow + 1)
                        Label {
                            anchors.centerIn: parent
                            visible: analysisList.count === 0
                            text: KI18n.i18n("No analysis data")
                        }
                    }
                }
                RowLayout {
                    Layout.fillWidth: true
                    Layout.margins: 4
                    ToolButton {
                        icon.name: "edit-delete"
                        text: KI18n.i18n("Delete analysis")
                        display: AbstractButton.IconOnly
                        enabled: analysisPage.selectedRow >= 0
                        ToolTip.visible: hovered
                        ToolTip.text: text
                        onClicked: root.controller.removeAnalysis(analysisPage.selectedRow)
                    }
                    ToolButton {
                        icon.name: "document-save-as"
                        text: KI18n.i18n("Export analysis…")
                        display: AbstractButton.IconOnly
                        enabled: analysisPage.selectedRow >= 0
                        ToolTip.visible: hovered
                        ToolTip.text: text
                        onClicked: {
                            exportDialog.currentFolder = root.clip.analysisDirectory
                            exportDialog.open()
                        }
                    }
                    ToolButton {
                        icon.name: "document-open"
                        text: KI18n.i18n("Import analysis…")
                        display: AbstractButton.IconOnly
                        ToolTip.visible: hovered
                        ToolTip.text: text
                        onClicked: {
                            importDialog.currentFolder = root.clip.analysisDirectory
                            importDialog.open()
                        }
                    }
                    Item { Layout.fillWidth: true }
                }
                Dialogs.FileDialog {
                    id: exportDialog
                    title: KI18n.i18nc("@title:window", "Save Analysis Data")
                    fileMode: Dialogs.FileDialog.SaveFile
                    nameFilters: [KI18n.i18n("Text File (*.txt)")]
                    defaultSuffix: "txt"
                    onAccepted: root.controller.exportAnalysis(analysisPage.selectedRow, selectedFile)
                }
                Dialogs.FileDialog {
                    id: importDialog
                    title: KI18n.i18nc("@title:window", "Open Analysis Data")
                    nameFilters: [KI18n.i18n("Text File (*.txt)")]
                    onAccepted: root.controller.importAnalysis(selectedFile)
                }
            }
        }
    }

    component AudioStreamRow: RowLayout {
        id: streamRow
        required property var modelData
        property bool renaming: false
        CheckBox {
            checked: streamRow.modelData.checked
            Accessible.name: streamRow.modelData.title
            onClicked: {
                const id = streamRow.modelData.id
                const active = checked
                root.controller.selectAudioStream(id)
                root.controller.toggleAudioStream(id, active)
            }
        }
        RowButton {
            Layout.fillWidth: true
            visible: !streamRow.renaming
            text: streamRow.modelData.title
            checked: root.audio.selected === streamRow.modelData.id
            onClicked: {
                root.controller.selectAudioStream(streamRow.modelData.id)
                checked = Qt.binding(() => root.audio.selected === streamRow.modelData.id)
            }
            Keys.onPressed: function(event) {
                if (event.key === Qt.Key_F2 && streamRow.modelData.canRename) {
                    streamRow.renaming = true
                    streamName.forceActiveFocus()
                    event.accepted = true
                }
            }
        }
        TextField {
            id: streamName
            Layout.fillWidth: true
            visible: streamRow.renaming
            text: streamRow.modelData.title
            selectByMouse: true
            onActiveFocusChanged: {
                if (activeFocus)
                    selectAll()
            }
            onEditingFinished: {
                if (streamRow.renaming) {
                    streamRow.renaming = false
                    root.controller.renameAudioStream(streamRow.modelData.id, text)
                }
            }
            Keys.onEscapePressed: streamRow.renaming = false
        }
        ToolButton {
            visible: streamRow.modelData.hasEffects
            enabled: false
            icon.name: "favorite"
        }
        ToolButton {
            visible: streamRow.modelData.canRename
            icon.name: "document-edit"
            text: KI18n.i18n("Rename stream")
            display: AbstractButton.IconOnly
            ToolTip.delay: 500
            ToolTip.visible: hovered
            ToolTip.text: text
            onClicked: {
                streamRow.renaming = true
                streamName.forceActiveFocus()
            }
        }
    }

    component PropertyField: ColumnLayout {
        id: row
        required property var modelData
        readonly property var field: modelData
        readonly property bool hasOverride: field.overridable ?? false
        readonly property bool fieldEnabled: !hasOverride || field.checked
        spacing: 2

        function commit(value) {
            root.controller.editField(field.key, value, true)
        }

        GridLayout {
            id: fieldLayout
            Layout.fillWidth: true
            Layout.leftMargin: 6
            Layout.rightMargin: 6
            readonly property real labelWidth: override.visible ? override.implicitWidth : fieldLabel.visible ? fieldLabel.implicitWidth : 0
            columns: editor.sourceComponent && labelWidth + Math.min(editor.implicitWidth, 195) + columnSpacing <= width ? 2 : 1
            columnSpacing: 4
            rowSpacing: 2
            visible: row.field.type !== "text"

            CheckBox {
                id: override
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                visible: row.hasOverride || row.field.type === "toggle" || row.field.type === "video"
                text: row.field.type === "video" ? KI18n.i18n("Video stream") : row.field.label
                checked: row.field.type === "toggle" ? row.field.value : (row.field.checked ?? false)
                onClicked: {
                    const value = row.field.type === "toggle" ? checked : row.field.value
                    root.controller.editField(row.field.key, value, checked)
                }
            }
            Label {
                id: fieldLabel
                visible: !override.visible && row.field.type !== "proxy"
                text: row.field.label
                Layout.fillWidth: true
                wrapMode: Text.Wrap
            }
            Loader {
                id: editor
                readonly property bool wideEditor: row.field.type === "proxy" || (fieldLayout.columns === 1 && row.field.type === "choice")
                visible: sourceComponent !== null
                Layout.alignment: Qt.AlignRight | Qt.AlignVCenter
                Layout.fillWidth: wideEditor
                Layout.minimumWidth: 0
                Layout.maximumWidth: wideEditor ? -1 : 195
                enabled: row.fieldEnabled
                sourceComponent: {
                    switch (row.field.type) {
                    case "timecode": return timecodeEditor
                    case "ratio": return ratioEditor
                    case "decimal": return decimalEditor
                    case "choice": return choiceEditor
                    case "video": return row.field.options.length > 1 ? choiceEditor : null
                    case "color": return colorEditor
                    case "proxy": return proxyEditor
                    }
                    return null
                }
            }
        }
        ColumnLayout {
            Layout.fillWidth: true
            Layout.margins: 6
            visible: row.field.type === "text"
            TextArea {
                id: templateText
                Layout.fillWidth: true
                Layout.minimumHeight: 60
                text: row.field.type === "text" ? row.field.value : ""
                placeholderText: row.field.label
                wrapMode: TextEdit.Wrap
                selectByMouse: true
                textFormat: TextEdit.PlainText
            }
            Button {
                Layout.alignment: Qt.AlignRight
                text: KI18n.i18n("Apply")
                onClicked: row.commit(templateText.text)
            }
        }

        Component {
            id: timecodeEditor
            RowLayout {
                id: timecode
                readonly property int frames: row.field.value
                readonly property int minimum: row.field.key === "force_duration" ? 1 : 0

                function step(amount) {
                    const value = Math.max(minimum, frames + amount)
                    if (value !== frames)
                        row.commit(value)
                }

                TextField {
                    id: timecodeText
                    Layout.preferredWidth: 112
                    Layout.fillWidth: true
                    text: root.controller.formatTimecode(timecode.frames)
                    selectByMouse: true
                    horizontalAlignment: TextInput.AlignRight
                    Accessible.name: row.field.label
                    validator: RegularExpressionValidator { regularExpression: /[0-9:;]+/ }
                    onEditingFinished: {
                        if (enabled && acceptableInput) {
                            const value = Math.max(timecode.minimum, root.controller.parseTimecode(text))
                            if (value !== timecode.frames)
                                row.commit(value)
                        }
                        text = Qt.binding(() => root.controller.formatTimecode(timecode.frames))
                    }
                    Keys.onUpPressed: timecode.step(1)
                    Keys.onDownPressed: timecode.step(-1)
                    Keys.onEscapePressed: text = Qt.binding(() => root.controller.formatTimecode(timecode.frames))
                }
                ColumnLayout {
                    spacing: 0
                    Repeater {
                        model: [1, -1]
                        ToolButton {
                            required property int modelData
                            Layout.preferredWidth: 22
                            Layout.preferredHeight: 17
                            padding: 0
                            icon.name: modelData > 0 ? "go-up" : "go-down"
                            icon.width: 12
                            icon.height: 12
                            Accessible.name: modelData > 0 ? KI18n.i18n("Increase by one frame") : KI18n.i18n("Decrease by one frame")
                            focusPolicy: Qt.NoFocus
                            autoRepeat: true
                            onClicked: timecode.step(modelData)
                        }
                    }
                }
            }
        }

        Component {
            id: ratioEditor
            RowLayout {
                NumberInput {
                    id: numerator
                    Layout.minimumWidth: 62
                    Layout.preferredWidth: 80
                    editable: true
                    from: 1
                    to: 8000
                    value: row.field.value[0]
                    Accessible.name: KI18n.i18n("Pixel aspect ratio numerator")
                    onValueModified: row.commit([value, denominator.value])
                }
                Label { text: ":" }
                NumberInput {
                    id: denominator
                    Layout.minimumWidth: 62
                    Layout.preferredWidth: 80
                    editable: true
                    from: 1
                    to: 8000
                    value: row.field.value[1]
                    Accessible.name: KI18n.i18n("Pixel aspect ratio denominator")
                    onValueModified: row.commit([numerator.value, value])
                }
            }
        }

        Component {
            id: decimalEditor
            TextField {
                readonly property real value: row.field.value
                implicitWidth: 135
                text: value.toLocaleString(Qt.locale(), "f", 3)
                selectByMouse: true
                horizontalAlignment: TextInput.AlignRight
                Accessible.name: row.field.label
                validator: DoubleValidator { bottom: 0; top: 1000; decimals: 3 }
                onEditingFinished: {
                    if (enabled && acceptableInput) {
                        const number = Number.fromLocaleString(Qt.locale(), text)
                        if (number !== value)
                            row.commit(number)
                    }
                    text = Qt.binding(() => value.toLocaleString(Qt.locale(), "f", 3))
                }
                Keys.onUpPressed: row.commit(Math.min(1000, value + 0.01))
                Keys.onDownPressed: row.commit(Math.max(0, value - 0.01))
            }
        }

        Component {
            id: choiceEditor
            EditorComboBox {
                enabled: row.field.type !== "video" || row.field.checked
                model: row.field.options
                textRole: "label"
                valueRole: "value"
                currentIndex: Math.max(0, row.field.options.findIndex(option => option.value === row.field.value))
                Accessible.name: row.field.label
                onActivated: row.commit(currentValue)
            }
        }

        Component {
            id: colorEditor
            Button {
                id: colorButton
                Accessible.name: KI18n.i18n("Choose Color")
                text: row.field.value.toString()
                contentItem: Rectangle {
                    implicitWidth: 72
                    implicitHeight: 14
                    color: row.field.value
                    border.color: colors.mid
                    radius: 2
                }
                onClicked: {
                    colorDialog.selectedColor = row.field.value
                    colorDialog.open()
                }
                Dialogs.ColorDialog {
                    id: colorDialog
                    title: KI18n.i18n("Choose Color")
                    onAccepted: row.commit(selectedColor)
                }
            }
        }

        Component {
            id: proxyEditor
            RowLayout {
                CheckBox {
                    Layout.fillWidth: true
                    text: row.field.label
                    enabled: root.clip.proxyEnabled
                    tristate: true
                    checkState: root.clip.proxyState
                    nextCheckState: function() { return checkState }
                    onClicked: root.controller.toggleProxy()
                }
                Label {
                    text: root.clip.proxyCodec
                    visible: text.length > 0
                }
                ToolButton {
                    text: KI18n.i18n("Delete proxy file")
                    icon.name: "edit-delete"
                    display: AbstractButton.IconOnly
                    enabled: root.clip.proxyState === Qt.Checked
                    ToolTip.delay: 500
                    ToolTip.visible: hovered
                    ToolTip.text: text
                    onClicked: root.controller.removeProxy()
                }
                ToolButton {
                    text: KI18n.i18n("Proxy options")
                    icon.name: "application-menu"
                    display: AbstractButton.IconOnly
                    enabled: root.clip.proxyState === Qt.Checked
                    ToolTip.delay: 500
                    ToolTip.visible: hovered
                    ToolTip.text: text
                    onClicked: proxyMenu.popup()
                    EditorMenu {
                        id: proxyMenu
                        MenuItem {
                            text: KI18n.i18n("Open folder…")
                            onTriggered: root.controller.revealProxy()
                        }
                        MenuItem {
                            text: KI18n.i18n("Play proxy clip")
                            onTriggered: root.controller.playProxy()
                        }
                        MenuItem {
                            text: KI18n.i18n("Copy file location to clipboard")
                            onTriggered: root.controller.copyProxyPath()
                        }
                    }
                }
            }
        }
    }
}
