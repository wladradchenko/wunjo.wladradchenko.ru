// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as Wunjo

ApplicationWindow {
    id: root
    palette: EditorPalette {}
    required property var backend
    flags: Qt.Dialog
    modality: Qt.WindowModal
    width: 600
    height: 736
    minimumWidth: 504
    minimumHeight: 470
    title: form.oldName ? KI18n.i18n("Edit Render Preset") : KI18n.i18n("Create Render Preset")

    property var form: backend.draft("", false)
    property string errorMessage
    property real aspect: 0
    readonly property var preview: backend.preview(form)
    readonly property var rates: [KI18n.i18n("(Not set)"), KI18n.i18n("Average Bitrate"), KI18n.i18n("CBR – Constant Bitrate"),
                                  KI18n.i18n("VBR – Variable Bitrate"), KI18n.i18n("Constrained VBR")]
    readonly property var pixelRatios: ["1:1", "10:11", "12:11", "59:54", "4:3", "64:45", "11:9", "118:81"]

    function openPreset(source, edit) {
        form = backend.draft(source, edit)
        aspect = form.width / form.height
        errorMessage = ""
        tabs.currentIndex = 0
        show()
        requestActivate()
        name.forceActiveFocus()
        name.selectAll()
    }

    function save(overwrite) {
        const result = backend.save(form, overwrite)
        if (result.saved)
            close()
        else if (result.confirm)
            confirm.open()
        else
            errorMessage = result.error
    }

    function ratio(n, d) {
        let a = n
        let b = d
        while (b) {
            const rest = a % b
            a = b
            b = rest
        }
        return [n / a, d / a]
    }

    function update(key, value) {
        if (form[key] === value)
            return
        const next = Object.assign({}, form)
        next[key] = value
        if (key === "gop") {
            next.bFrames = value > 1 ? Math.min(next.bFrames, value - 1) : -1
            if (value <= 1)
                next.fixed = false
        }
        if (key === "format")
            next.extension = value === "matroska" ? "mkv" : value
        if (key === "manual")
            next.parameters = preview.parameters
        if (key === "width" || key === "height" || key === "par") {
            if (aspect && key === "width")
                next.height = Math.max(1, Math.min(8192, Math.round(value / aspect)))
            if (aspect && key === "height")
                next.width = Math.max(1, Math.min(8192, Math.round(value * aspect)))
            const par = next.par.split(":")
            const dar = ratio(next.width * Number(par[0]), next.height * Number(par[1]))
            next.darNum = dar[0]
            next.darDen = dar[1]
        } else if (key === "darNum" || key === "darDen") {
            next.par = ratio(next.darNum * next.height, next.darDen * next.width).join(":")
        }
        errorMessage = ""
        form = next
    }

    component Toggle: CheckBox {
        required property string key
        implicitHeight: 29
        padding: 1
        checked: root.form[key]
        onClicked: root.update(key, checked)
    }
    component Field: Wunjo.SettingsField {
        required property string key
        Layout.minimumWidth: 70
        implicitHeight: 29
        text: root.form[key]
        onTextEdited: root.update(key, text)
    }
    component Choice: EditorComboBox {
        required property string key
        property var choices: model
        Layout.fillWidth: true
        Layout.minimumWidth: 80
        implicitHeight: 29
        wheelEnabled: false
        currentIndex: choices ? choices.indexOf(root.form[key]) : root.form[key]
        onActivated: root.update(key, choices ? choices[currentIndex] : currentIndex)
    }
    component Numeric: Wunjo.SettingsSpinBox {
        required property string key
        Layout.fillWidth: true
        Layout.minimumWidth: 96
        implicitHeight: 29
        number: root.form[key]
        from: 0
        to: 8192
        wheelEnabled: false
        onNumberEdited: newValue => root.update(key, newValue)
    }
    component ParameterText: ScrollView {
        required property string key
        property bool editable: true
        id: box
        Layout.fillWidth: true
        Layout.preferredHeight: 98
        Layout.minimumHeight: 55
        TextArea {
            text: box.editable ? root.form[box.key] : root.preview.parameters
            readOnly: !box.editable
            textFormat: TextEdit.PlainText
            wrapMode: TextEdit.Wrap
            rightPadding: 18
            selectByMouse: true
            onTextChanged: if (activeFocus && box.editable) root.update(box.key, text)
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 8
        Keys.onEscapePressed: root.close()
        GridLayout {
            columns: 2
            columnSpacing: 12
            rowSpacing: 6
            Label { text: KI18n.i18n("Group") }
            Choice { key: "group"; model: root.form.groups; choices: root.form.groupIds }
            Label { text: KI18n.i18n("Preset name") }
            Field { id: name; key: "name" }
            Label { text: KI18n.i18n("Container") }
            RowLayout {
                spacing: 8
                Choice { key: "format"; model: root.form.formats; enabled: !root.form.manual }
                Label { text: KI18n.i18n("Extension") }
                Field { key: "extension"; Layout.maximumWidth: 114 }
            }
        }
        TabBar {
            id: tabs
            visible: !root.form.manual
            Layout.fillWidth: true
            implicitHeight: 32
            spacing: 0
            padding: 0
            background: Item {}
            Wunjo.UnderlineTabButton { text: KI18n.i18n("Video") }
            Wunjo.UnderlineTabButton { text: KI18n.i18n("Audio") }
            Wunjo.UnderlineTabButton { text: KI18n.i18n("Other") }
        }
        StackLayout {
            visible: !root.form.manual
            currentIndex: tabs.currentIndex
            Layout.fillHeight: true
            Layout.fillWidth: true
            Layout.minimumHeight: 80
            Wunjo.SettingsScrollView {
                padding: 0
                GridLayout {
                    Layout.fillWidth: true
                    columns: 2
                    rowSpacing: 5
                    columnSpacing: 12
                    Toggle { key: "withSize"; text: KI18n.i18n("Resolution"); Layout.minimumWidth: 172 }
                    RowLayout {
                        enabled: root.form.withSize
                        Numeric { key: "width"; from: 1 }
                        Label { text: "×" }
                        Numeric { key: "height"; from: 1 }
                        Wunjo.SettingsIconButton {
                            symbol: "link"
                            label: KI18n.i18n("Preserve aspect ratio")
                            checkable: true
                            checked: root.aspect > 0
                            onClicked: root.aspect = checked ? root.form.width / root.form.height : 0
                        }
                    }
                    Toggle { key: "withPar"; text: KI18n.i18n("Pixel Aspect Ratio") }
                    Choice {
                        key: "par"
                        enabled: root.form.withPar
                        model: root.pixelRatios.includes(root.form.par) ? root.pixelRatios : root.pixelRatios.concat(root.form.par)
                    }
                    Toggle { key: "withDar"; text: KI18n.i18n("Display Aspect Ratio") }
                    RowLayout {
                        enabled: root.form.withDar
                        Numeric { key: "darNum"; from: 1; to: 100000000 }
                        Label { text: ":" }
                        Numeric { key: "darDen"; from: 1; to: 100000000 }
                    }
                    Toggle { key: "withFps"; text: KI18n.i18n("Frame Rate") }
                    RowLayout {
                        enabled: root.form.withFps
                        Numeric { key: "fpsNum"; from: 1; to: 1000000 }
                        Label { text: "/" }
                        Numeric { key: "fpsDen"; from: 1; to: 9999 }
                        Label { text: KI18n.i18n("%1 fps", Number((root.form.fpsNum / root.form.fpsDen).toFixed(3))) }
                    }
                    Toggle { key: "withScan"; text: KI18n.i18n("Scanning") }
                    Choice {
                        key: "scan"
                        enabled: root.form.withScan
                        choices: null
                        model: [KI18n.i18n("Interlaced"), KI18n.i18n("Progressive")]
                    }
                    Toggle { key: "withOrder"; text: KI18n.i18n("Field Order"); enabled: root.form.scan === 0 }
                    Choice {
                        key: "order"
                        enabled: root.form.scan === 0 && root.form.withOrder
                        choices: null
                        model: [KI18n.i18n("Bottom Field First"), KI18n.i18n("Top Field First")]
                    }
                    Label { text: KI18n.i18n("Codec") }
                    Choice { key: "video"; model: root.form.videoCodecs }
                    Label { text: KI18n.i18n("Rate Control") }
                    Choice { key: "videoRate"; model: root.rates; choices: null }
                    Label { text: KI18n.i18n("Bitrate (kbit/s)") }
                    Numeric { key: "vBitrate"; to: 500000; enabled: [1, 2, 4].includes(root.form.videoRate) }
                    Label { text: KI18n.i18n("Buffer Size (KiB)") }
                    Numeric { key: "buffer"; to: 9999; enabled: [2, 4].includes(root.form.videoRate) }
                    Label { text: KI18n.i18n("Quality") }
                    Numeric { key: "vQuality"; to: 500000; enabled: root.form.videoRate >= 3 }
                    Label { text: KI18n.i18n("GOP (frames)") }
                    RowLayout {
                        Numeric { key: "gop"; to: 999 }
                        Toggle { key: "fixed"; text: KI18n.i18n("Fixed"); enabled: root.form.gop > 1 }
                    }
                    Label { text: KI18n.i18n("B Frames"); enabled: root.form.gop > 1 }
                    Numeric {
                        key: "bFrames"
                        from: -1
                        to: root.form.gop > 1 ? root.form.gop - 1 : -1
                        enabled: root.form.gop > 1
                        textFromValue: value => value === -1 ? KI18n.i18n("Auto") : String(value)
                    }
                }
            }
            Wunjo.SettingsScrollView {
                padding: 0
                GridLayout {
                    Layout.fillWidth: true
                    columns: 2
                    rowSpacing: 5
                    columnSpacing: 12
                    Label { text: KI18n.i18n("Codec"); Layout.minimumWidth: 172 }
                    Choice { key: "audio"; model: root.form.audioCodecs }
                    Label { text: KI18n.i18n("Rate Control") }
                    Choice {
                        id: audioRate
                        key: "audioRate"
                        choices: null
                        enabled: !root.form.audio.startsWith("pcm_")
                        model: root.rates.slice(0, 4)
                    }
                    Label { text: KI18n.i18n("Bitrate (kbit/s)") }
                    Numeric { key: "aBitrate"; to: 500000; enabled: audioRate.enabled && [1, 2].includes(root.form.audioRate) }
                    Label { text: KI18n.i18n("Quality") }
                    RowLayout {
                        enabled: audioRate.enabled && root.form.audioRate === 3
                        Numeric { key: "aQuality"; to: 100 }
                        Label {
                            visible: ["aac", "libmp3lame", "vorbis", "libvorbis"].includes(root.form.audio)
                            text: "%   (aq=" + Number(Number(root.preview.audioQuality).toFixed(3)) + ")"
                        }
                    }
                    Toggle { key: "withChannels"; text: KI18n.i18n("Channels") }
                    Choice {
                        key: "channels"
                        enabled: root.form.withChannels
                        choices: [1, 2, 4, 6]
                        model: [KI18n.i18n("Mono"), KI18n.i18n("Stereo"), "4", "6"]
                    }
                    Toggle { key: "withSample"; text: KI18n.i18n("Sample Rate (Hz)") }
                    Choice {
                        key: "sample"
                        editable: true
                        enabled: root.form.withSample
                        model: Array.from(new Set([8000, 12000, 16000, 22050, 32000, 44100, 48000, 96000, root.form.sample])).sort((a, b) => a - b)
                        validator: IntValidator { bottom: 1; top: 768000 }
                        onAccepted: root.update(key, Number(editText))
                        onActiveFocusChanged: if (!activeFocus && acceptableInput) root.update(key, Number(editText))
                    }
                }
            }
            Wunjo.SettingsScrollView {
                padding: 0
                RowLayout {
                    Label { text: KI18n.i18n("Additional Parameters") }
                    Item { Layout.fillWidth: true }
                    Wunjo.SettingsIconButton {
                        symbol: "help-contents"
                        label: KI18n.i18n("Show parameter documentation")
                        onClicked: Qt.openUrlExternally("https://www.mltframework.org/plugins/ConsumerAvformat/")
                    }
                }
                ParameterText { key: "extra" }
                Label { text: KI18n.i18n("Speed options (one per line, slowest to fastest)") }
                ParameterText { key: "speeds" }
                Wunjo.SettingsActionButton {
                    text: KI18n.i18n("Switch to manual editing")
                    onClicked: root.update("manual", true)
                }
            }
        }
        Label { visible: root.form.manual; text: KI18n.i18n("Parameters") }
        ParameterText {
            key: "parameters"
            visible: root.form.manual || root.form.showParameters
            editable: root.form.manual
            Layout.fillHeight: root.form.manual
        }
        Wunjo.SettingsNotice {
            text: root.errorMessage || root.preview.warning
            visible: !!text
            warning: true
            showIcon: false
        }
        RowLayout {
            Wunjo.SettingsIconButton {
                visible: !root.form.manual
                symbol: "settings-configure"
                label: KI18n.i18n("Show parameters")
                checkable: true
                checked: root.form.showParameters
                onClicked: {
                    root.backend.showParameters(checked)
                    root.update("showParameters", checked)
                }
            }
            Item { Layout.fillWidth: true }
            Wunjo.SettingsActionButton { text: KI18n.i18n("Cancel"); onClicked: root.close() }
            Wunjo.SettingsActionButton { text: KI18n.i18n("OK"); enabled: !!root.form.name.trim(); onClicked: root.save(false) }
        }
    }
    EditorDialog {
        id: confirm
        modal: true
        focus: true
        anchors.centerIn: parent
        title: KI18n.i18n("Overwrite")
        padding: 16
        width: 400
        standardButtons: Dialog.Yes | Dialog.No
        contentItem: Label {
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
            text: KI18n.i18n("A preset named %1 already exists. Overwrite it?", root.form.name)
        }
        onAccepted: root.save(true)
    }
}
