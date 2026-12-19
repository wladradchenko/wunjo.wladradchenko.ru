// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18n("Manage Bin Clip Jobs")
    preferredWidth: 900
    minimumWidth: 720
    minimumHeight: 450
    height: Math.min(760, Screen.desktopAvailableHeight)
    singleAction: true
    submitText: KI18n.i18n("Close")
    property var jobs: initial.jobs
    property int selected: initial.current
    readonly property var job: jobs[selected]
    readonly property bool custom: !job.builtin
    property bool failed: false
    property bool showHelp: false
    readonly property bool folder: job.FolderUse === "rootfolder" || job.FolderUse === "subfolder"
    readonly property string warning: custom ? backend.warning(job.Binary, job.Parameters) : ""
    readonly property bool named: job.Ids.trim().length > 0

    function change(key, value) {
        if (job[key] === value)
            return
        const copy = jobs.slice()
        copy[selected] = Object.assign({}, job)
        copy[selected][key] = value
        jobs = copy
        failed = false
    }
    function select(index) {
        if (index < 0 || index >= jobs.length || !named)
            return
        selected = index
        showHelp = false
        scroll.ScrollBar.vertical.position = 0
        list.positionViewAtIndex(index, ListView.Contain)
    }
    function add() {
        jobs = jobs.concat([backend.newJob(jobs.map(entry => entry.Ids))])
        select(jobs.length - 1)
        editName()
    }
    function editName() {
        if (custom) {
            name.forceActiveFocus()
            name.selectAll()
        }
    }
    function remove() {
        const remaining = jobs.filter(entry => entry.id !== job.id)
        selected = 0
        jobs = remaining
        select(0)
    }
    function toggleType(key, enabled) {
        const types = ["v", "a", "i"].filter(t => t === key ? enabled : job.EnabledTypes.includes(t))
        change("EnabledTypes", types.join(""))
    }
    onSubmitted: {
        if (backend.save(jobs))
            close()
        else
            failed = true
    }
    canSubmit: named && !confirmDelete.visible

    component TypeOption: CheckBox {
        required property string code
        checked: root.job.EnabledTypes.includes(code)
        onToggled: root.toggleType(code, checked)
        padding: 0
    }
    component Heading: Label {
        font.bold: true
        Layout.fillWidth: true
        wrapMode: Text.Wrap
    }
    component Parameter: ColumnLayout {
        id: param
        required property int number
        readonly property string prefix: "Param" + number
        readonly property string type: root.job[prefix + "Type"] || "file"
        Layout.fillWidth: true
        spacing: 5
        ColumnLayout {
            Layout.fillWidth: true
            Label { text: param.number === 1 ? KI18n.i18n("Parameter 1 {param1}") : KI18n.i18n("Parameter 2 {param2}") }
            EditorComboBox {
                Layout.fillWidth: true
                Layout.minimumWidth: 130
                implicitHeight: 32
                Accessible.name: KI18n.i18n("Parameter %1", param.number)
                model: {
                    const types = [KI18n.i18n("Request file path"), KI18n.i18n("Request option from list")]
                    if (param.number === 1)
                        types.push(KI18n.i18n("Current clip frame"))
                    return types
                }
                currentIndex: ["file", "list", "frame"].indexOf(param.type)
                onActivated: index => root.change(param.prefix + "Type", ["file", "list", "frame"][index])
                ToolTip.visible: hovered
                ToolTip.text: param.type === "frame" ? KI18n.i18n("The current frame is extracted to a temporary image file.")
                            : param.type === "list" ? KI18n.i18n("A dropdown list of values will be shown on execution.")
                            : KI18n.i18n("A file path will be requested on execution.")
            }
        }
        SettingsField {
            text: root.job[param.prefix + "Name"] || ""
            placeholderText: KI18n.i18n("Parameter description")
            Accessible.name: placeholderText
            onTextEdited: root.change(param.prefix + "Name", text)
        }
        JobTextArea {
            visible: param.type === "list"
            label: KI18n.i18n("List of options")
            placeholderText: KI18n.i18n("List of options, one per line")
            text: (root.job[param.prefix + "List"] || "").split("  ").join("\n")
            onEdited: value => root.change(param.prefix + "List", value.split("\n").join("  "))
        }
    }

    RowLayout {
        Layout.fillWidth: true
        Layout.fillHeight: true
        spacing: 16
        ColumnLayout {
            Layout.preferredWidth: Math.min(218, Math.max(198, root.width * 0.24))
            Layout.fillHeight: true
            RowLayout {
                Heading { text: KI18n.i18n("Custom clip jobs") }
                SettingsIconButton {
                    objectName: "addJob"
                    symbol: "list-add"
                    label: KI18n.i18n("Add Job")
                    enabled: root.named
                    onClicked: root.add()
                }
                SettingsIconButton {
                    objectName: "deleteJob"
                    symbol: "list-remove"
                    label: KI18n.i18n("Delete Job")
                    enabled: root.custom
                    onClicked: confirmDelete.ask(label, KI18n.i18n("Permanently delete this Clip Job:\n%1 ?", root.job.Ids),
                                                 KI18n.i18n("Delete"), root.remove, true)
                }
            }
            Rectangle {
                Layout.fillWidth: true
                Layout.fillHeight: true
                color: palette.base
                radius: 4
                border.color: palette.mid
                ListView {
                    id: list
                    anchors.fill: parent
                    anchors.margins: 5
                    model: root.jobs
                    currentIndex: root.selected
                    clip: true
                    activeFocusOnTab: true
                    keyNavigationEnabled: false
                    Keys.onUpPressed: root.select(root.selected - 1)
                    Keys.onDownPressed: root.select(root.selected + 1)
                    Keys.onPressed: event => {
                        if (event.key === Qt.Key_F2) {
                            root.editName()
                            event.accepted = true
                        }
                    }
                    ScrollBar.vertical: ScrollBar { id: bar }
                    delegate: ItemDelegate {
                        id: entry
                        required property int index
                        required property var modelData
                        width: list.width - (bar.visible ? bar.width + 6 : 0)
                        padding: 0
                        implicitHeight: Math.max(34, implicitContentHeight)
                        highlighted: index === root.selected
                        text: modelData.Ids
                        onClicked: root.select(index)
                        onDoubleClicked: root.editName()
                        background: Rectangle { color: entry.highlighted ? palette.highlight : entry.hovered ? palette.alternateBase : "transparent"; radius: 3 }
                        contentItem: Label {
                            padding: 8
                            verticalAlignment: Text.AlignVCenter
                            text: entry.text
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                            color: entry.highlighted ? palette.highlightedText : palette.text
                        }
                    }
                }
            }
        }

        ScrollView {
            id: scroll
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumWidth: 410
            contentWidth: availableWidth
            rightPadding: 18
            clip: true
            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
            ColumnLayout {
                width: scroll.availableWidth
                spacing: 9
                Heading { Layout.minimumHeight: 32; verticalAlignment: Text.AlignVCenter; text: root.custom ? KI18n.i18n("Job parameters") : root.job.Ids }
                SettingsField {
                    id: name
                    objectName: "jobName"
                    visible: root.custom
                    text: root.job.Ids
                    Accessible.name: KI18n.i18n("Job name")
                    onTextEdited: root.change("Ids", text)
                }
                SettingsNotice { visible: !root.named; showIcon: false; warning: true; text: KI18n.i18n("Enter a job name.") }
                RowLayout {
                    visible: root.custom
                    spacing: 14
                    Label { text: KI18n.i18n("Applies to") }
                    TypeOption { code: "v"; text: KI18n.i18n("Video") }
                    TypeOption { code: "a"; text: KI18n.i18n("Audio") }
                    TypeOption { code: "i"; text: KI18n.i18n("Images") }
                }
                GridLayout {
                    visible: root.custom
                    Layout.fillWidth: true
                    columns: 2
                    columnSpacing: 10
                    rowSpacing: 8
                    Label { id: exe; text: KI18n.i18n("Executable") }
                    JobPathField {
                        objectName: "binary"
                        backend: root.backend
                        label: exe.text
                        text: root.job.Binary || ""
                        onEdited: path => root.change("Binary", path)
                    }
                    RowLayout {
                        Label { id: args; text: KI18n.i18n("Arguments") }
                        SettingsIconButton {
                            symbol: "dialog-information"
                            label: KI18n.i18n("Arguments for the command line script")
                            checked: root.showHelp
                            onClicked: root.showHelp = !root.showHelp
                        }
                    }
                    JobTextArea {
                        objectName: "arguments"
                        label: args.text
                        text: root.job.Parameters || ""
                        onEdited: value => root.change("Parameters", value)
                    }
                    SettingsNotice {
                        Layout.columnSpan: 2
                        visible: root.showHelp
                        showIcon: false
                        text: KI18n.i18n("{source} is the original clip path. {param1} and {param2} are the requested values. {output} is the output filename. If omitted, it is appended to the arguments. Existing names receive a numbered suffix such as -0001.")
                    }
                    SettingsNotice { Layout.columnSpan: 2; visible: !!text; showIcon: false; warning: true; text: root.warning }
                    Label { id: ext; text: KI18n.i18n("Output file extension") }
                    SettingsField {
                        Accessible.name: ext.text
                        text: root.job.Output || ""
                        onTextEdited: root.change("Output", text)
                    }
                    Label { id: desc; text: KI18n.i18n("Job Description") }
                    JobTextArea {
                        implicitHeight: 58
                        label: desc.text
                        placeholderText: KI18n.i18n("Optional description that will show up if a parameter is requested")
                        text: root.job.Description || ""
                        onEdited: value => root.change("Description", value)
                    }
                }
                GridLayout {
                    visible: root.custom
                    Layout.fillWidth: true
                    columns: width >= 610 ? 2 : 1
                    uniformCellWidths: true
                    columnSpacing: 12
                    rowSpacing: 10
                    Parameter { number: 1; Layout.alignment: Qt.AlignTop }
                    Parameter { number: 2; Layout.alignment: Qt.AlignTop }
                }
                Heading { text: KI18n.i18n("Project Bin behavior on completion") }
                ColumnLayout {
                    enabled: root.folder || root.job.FolderUse === "replace"
                    Layout.fillWidth: true
                    RadioButton {
                        text: KI18n.i18n("Replace original with result")
                        checked: root.job.FolderUse === "replace"
                        onClicked: root.change("FolderUse", "replace")
                    }
                    RadioButton {
                        text: KI18n.i18n("Put resulting clip in a folder")
                        checked: root.folder
                        onClicked: root.change("FolderUse", placement.currentIndex === 1 ? "subfolder" : "rootfolder")
                    }
                    EditorComboBox {
                        id: placement
                        Layout.fillWidth: true
                        implicitHeight: 32
                        enabled: root.folder
                        model: [KI18n.i18n("Placed at top level"), KI18n.i18n("Placed in the original clip folder")]
                        currentIndex: root.job.FolderUse === "subfolder" ? 1 : 0
                        onActivated: index => root.change("FolderUse", index === 1 ? "subfolder" : "rootfolder")
                    }
                    RowLayout {
                        enabled: root.folder
                        CheckBox {
                            id: subfolder
                            text: KI18n.i18n("Use a subfolder")
                            checked: !!root.job.FolderName
                            onToggled: if (!checked) root.change("FolderName", "")
                        }
                        SettingsField {
                            enabled: subfolder.checked
                            text: root.job.FolderName || ""
                            placeholderText: KI18n.i18n("Folder name")
                            Accessible.name: placeholderText
                            onTextEdited: root.change("FolderName", text)
                        }
                    }
                }
            }
        }
    }
    SettingsNotice {
        visible: root.failed
        showIcon: false
        warning: true
        text: KI18n.i18n("Could not save clip jobs.")
    }
    SettingsConfirmation { id: confirmDelete }
}
