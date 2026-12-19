// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs as Dialogs
import org.kde.ki18n
import org.kde.kirigami as Kirigami

Frame {
    id: root
    required property var backend
    required property var theme
    required property var hardware
    required property var savedProfile
    required property int videoTracks
    required property int audioTracks
    required property bool palFps
    required property bool crashRecovery
    readonly property bool testing: devices.testing
    readonly property color muted: Qt.tint(palette.window, Qt.alpha(palette.windowText, 0.68))
    readonly property bool dark: theme ? theme.dark : palette.window.hslLightness < 0.5
    readonly property color accent: theme ? theme.accent : palette.highlight
    readonly property bool dense: width < 490 || Window.height < 790
    property string step: ""
    property var applied: null
    property var snapshot: null
    signal create(bool advanced)
    signal chooseTheme(bool dark)
    padding: dense ? 15 : 22
    bottomPadding: 9
    background: Rectangle {
        radius: 10
        color: Qt.tint(root.palette.window, Qt.alpha(root.palette.windowText, 0.045))
        border.color: Qt.alpha(root.palette.windowText, 0.09)
    }
    property var horizontalModel: [{value: "3840x2160x709x1x1x16x9", text: KI18n.i18n("4K UHD 3840x2160")}, {value: "4096x2160x709x1x1x256x135", text: KI18n.i18n("4K DCI 4096x2160")}, {value: "2560x1440x709x1x1x16x9", text: KI18n.i18n("2.5K QHD 2560x1440")}, {value: "1920x1080x709x1x1x16x9", text: KI18n.i18n("Full HD 1920x1080")}, {value: "1280x720x709x1x1x16x9", text: KI18n.i18n("HD 1280x720")}, {value: "720x480x601x32x27x16x9", text: KI18n.i18n("SD NTSC Wide 720x480")}, {value: "720x480x601x8x9x4x3", text: KI18n.i18n("SD NTSC 720x480")}, {value: "720x576x601x64x45x16x9", text: KI18n.i18n("SD PAL Wide 720x576")}, {value: "720x576x601x16x15x4x3", text: KI18n.i18n("SD PAL 720x576")}]
    property var verticalModel: [{value: "1080x1920x709x1x1x9x16", text: KI18n.i18n("Full HD 1080x1920")}, {value: "720x1280x709x1x1x9x16", text: KI18n.i18n("HD 720x1280")}]
    property var horizontalFpsModel: [{value: "24000/1001", text: KI18n.i18n("23.98 fps")},
        {value: "24", text: KI18n.i18n("24 fps")}, {value: "25", text: KI18n.i18n("25 fps")}, {value: "30000/1001", text: KI18n.i18n("29.97 fps")}, {value: "30", text: KI18n.i18n("30 fps")}, {value: "50", text: KI18n.i18n("50 fps")}, {value: "60000/1001", text: KI18n.i18n("59.94 fps")}, {value: "60", text: KI18n.i18n("60 fps")}]
    property var verticalFpsModel: [{value: "25", text: KI18n.i18n("25 fps")}, {value: "30", text: KI18n.i18n("30 fps")}, {value: "60", text: KI18n.i18n("60 fps")}]
    function fields() {
        return { resolution: format.currentValue, fps: rate.currentValue,
                 interlaced: !vertical.checked && (format.sd || interlace.checked),
                 video: video.value, audio: audio.value }
    }
    function editProfile(createNew) {
        snapshot = {vertical: vertical.checked, sizes: orientations.sizes.slice(), rates: orientations.rates.slice(),
                    interlace: interlace.checked, video: video.value, audio: audio.value}
        step = createNew ? "new" : "profile"
    }
    function back() {
        if (snapshot) {
            orientations.sizes = snapshot.sizes
            orientations.rates = snapshot.rates
            orientations.choose(snapshot.vertical)
            interlace.checked = snapshot.interlace
            video.value = snapshot.video
            audio.value = snapshot.audio
            snapshot = null
        }
        step = ""
    }
    function apply(advanced) {
        const creating = step === "new"
        if (snapshot) {
            applied = fields()
            snapshot = null
        }
        step = ""
        if (creating || advanced) create(advanced)
    }
    Component.onCompleted: {
        const p = savedProfile
        const portrait = verticalModel.some(item => item.value === p.resolution)
        const size = (portrait ? verticalModel : horizontalModel).findIndex(item => item.value === p.resolution)
        const fps = (portrait ? verticalFpsModel : horizontalFpsModel).findIndex(item => item.value === p.fps)
        if (size >= 0 && fps >= 0) {
            orientations.sizes[portrait ? 1 : 0] = size
            orientations.rates[portrait ? 1 : 0] = fps
            interlace.checked = !!p.interlaced
        }
        orientations.choose(portrait)
    }

    component ThemePreview: AbstractButton {
        id: preview
        required property bool night
        readonly property color surface: night ? "#282a30" : "#ffffff"
        readonly property color line: night ? "#535660" : "#c4c9d2"
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.minimumWidth: 0
        Layout.minimumHeight: root.dense ? 111 : 131
        hoverEnabled: true
        checked: night === root.dark
        enabled: !root.crashRecovery
        onClicked: root.chooseTheme(night)
        background: Rectangle {
            radius: 8
            color: preview.night ? "#15161a" : "#eceef3"
            border.width: preview.checked || preview.visualFocus ? 2 : 1
            border.color: preview.checked || preview.visualFocus ? root.palette.link
                : preview.hovered ? Qt.alpha(root.palette.link, 0.75) : Qt.alpha(root.palette.windowText, 0.14)
            Behavior on border.color { ColorAnimation { duration: 100 } }
        }
        contentItem: ColumnLayout {
            spacing: 0
            ColumnLayout {
                Layout.margins: 7
                spacing: 4
                Rectangle {
                    Layout.fillWidth: true
                    implicitHeight: 7
                    color: preview.surface
                    radius: 2
                    Rectangle { width: parent.width * 0.13; height: parent.height; anchors.right: parent.right; radius: 2; color: root.accent }
                }
                RowLayout {
                    Layout.fillHeight: true
                    spacing: 4
                    GridLayout {
                        Layout.preferredWidth: 22
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        columns: 2
                        rowSpacing: 2
                        columnSpacing: 2
                        Repeater {
                            model: ["coast", "portrait", "night", "falls", "portrait", "coast"]
                            delegate: Image {
                                required property string modelData
                                Layout.fillHeight: true
                                Layout.fillWidth: true
                                Layout.preferredHeight: 1
                                Layout.preferredWidth: 1
                                source: "qrc:/pics/welcome-" + modelData + ".webp"
                                sourceSize.width: 72
                                fillMode: Image.PreserveAspectCrop
                                clip: true
                            }
                        }
                    }
                    Image {
                        Layout.fillHeight: true
                        Layout.fillWidth: true
                        Layout.preferredHeight: 50
                        Layout.preferredWidth: 60
                        source: "qrc:/pics/welcome-coast.webp"
                        sourceSize.width: 260
                        fillMode: Image.PreserveAspectCrop
                        clip: true
                    }
                    Rectangle {
                        Layout.preferredWidth: 18
                        Layout.fillHeight: true
                        Layout.fillWidth: true
                        color: preview.surface
                        Column {
                            anchors.fill: parent
                            anchors.margins: 4
                            spacing: Math.max(2, height / 10)
                            Repeater {
                                model: 5
                                delegate: Rectangle {
                                    required property int index
                                    width: parent.width * (index % 2 ? 1 : 0.64)
                                    height: parent.height * 0.10
                                    color: index === 2 ? root.accent : preview.line
                                }
                            }
                        }
                    }
                }
                Rectangle {
                    Layout.fillHeight: true
                    Layout.fillWidth: true
                    Layout.preferredHeight: 27
                    color: preview.surface
                    Column {
                        anchors.fill: parent
                        anchors.margins: 3
                        spacing: 2
                        Repeater {
                            model: ["#a7498b", "#347bc9", "#1b937b"]
                            delegate: Row {
                                required property int index
                                required property string modelData
                                readonly property real split: [0.42, 0.62, 0.29][index]
                                width: parent.width
                                height: (parent.height - 4) / 3
                                spacing: 2
                                Rectangle { width: parent.width * 0.1; height: parent.height; color: preview.line }
                                Rectangle { width: parent.width * parent.split; height: parent.height; color: parent.modelData }
                                Rectangle { width: parent.width * (0.90 - parent.split) - 4; height: parent.height; color: parent.modelData }
                            }
                        }
                    }
                    Rectangle { x: parent.width * 0.48; width: 1; height: parent.height; color: root.accent }
                }
            }
            Rectangle {
                Layout.fillWidth: true
                Layout.margins: 2
                Layout.topMargin: 0
                implicitHeight: previewText.implicitHeight + 13
                radius: 5
                color: preview.checked ? Qt.tint(root.palette.window, Qt.alpha(root.palette.link, 0.14))
                    : preview.hovered ? Qt.tint(root.palette.button, Qt.alpha(root.palette.link, 0.07)) : root.palette.button
                Behavior on color { ColorAnimation { duration: 100 } }
                Label {
                    id: previewText
                    anchors.centerIn: parent
                    width: parent.width - 6
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.Wrap
                    text: preview.text
                    color: preview.checked ? root.palette.link : root.palette.windowText
                }
            }
        }
    }
    component Setting: AbstractButton {
        id: option
        required property string symbol
        required property string summary
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        Layout.leftMargin: -horizontalPadding
        Layout.rightMargin: -horizontalPadding
        horizontalPadding: 8
        verticalPadding: root.dense ? 10 : 14
        hoverEnabled: true
        Accessible.name: text + ", " + summary
        background: Item {
            Rectangle {
                x: option.horizontalPadding
                width: option.availableWidth
                height: 1
                color: Qt.alpha(root.palette.windowText, 0.095)
            }
            Rectangle {
                anchors.fill: parent
                anchors.topMargin: 4
                anchors.bottomMargin: 3
                radius: 7
                color: option.down ? Qt.alpha(root.palette.link, 0.14)
                    : Qt.alpha(root.palette.windowText, option.hovered ? (root.dark ? 0.075 : 0.05) : 0)
                border.color: option.visualFocus ? root.palette.link : "transparent"
                Behavior on color { ColorAnimation { duration: 100 } }
            }
        }
        contentItem: RowLayout {
            spacing: 9
            Kirigami.Icon { source: option.symbol; implicitWidth: 17; implicitHeight: 17; isMask: true; color: root.muted }
            Label { Layout.fillWidth: true; Layout.minimumWidth: 0; text: option.text; wrapMode: Text.Wrap }
            Label {
                Layout.maximumWidth: option.availableWidth * 0.44
                text: option.summary
                textFormat: Text.PlainText
                horizontalAlignment: Text.AlignRight
                color: root.muted
                wrapMode: Text.Wrap
                font.pixelSize: 13
            }
            Kirigami.Icon { source: "go-next"; implicitWidth: 15; implicitHeight: 15; isMask: true; color: option.hovered || option.visualFocus ? root.palette.link : root.muted }
        }
    }
    contentItem: ColumnLayout {
        spacing: root.dense ? 8 : 13
        RowLayout {
            Layout.fillWidth: true
            SettingsIconButton {
                visible: !!root.step
                symbol: "arrow-left"
                label: KI18n.i18n("Back")
                onClicked: root.back()
            }
            Label {
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                font.pixelSize: root.dense ? 18 : 21
                font.weight: Font.DemiBold
                wrapMode: Text.Wrap
                text: root.step === "new" ? KI18n.i18n("New Project") : root.step === "profile" ? KI18n.i18n("Project profile")
                    : root.step === "hardware" ? KI18n.i18n("Hardware acceleration") : KI18n.i18n("Quick setup")
            }
            SettingsActionButton {
                objectName: "welcomeApply"
                visible: !!root.step
                icon.name: "dialog-ok"
                text: root.step === "new" ? KI18n.i18n("Create") : KI18n.i18n("Done")
                highlighted: true
                onClicked: root.apply(false)
            }
        }
        ColumnLayout {
            visible: !root.step
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0
            RowLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 12
                ThemePreview { objectName: "welcomeDark"; night: true; text: KI18n.i18n("Dark") }
                ThemePreview { objectName: "welcomeLight"; night: false; text: KI18n.i18n("Light") }
            }
            GridLayout {
                Layout.fillWidth: true
                Layout.topMargin: root.dense ? 8 : 14
                Layout.bottomMargin: Layout.topMargin
                columns: width > caption.implicitWidth + paletteRow.implicitWidth + 12 ? 2 : 1
                Label { id: caption; text: KI18n.i18n("Primary color"); Layout.fillWidth: true; wrapMode: Text.Wrap }
                RowLayout {
                    id: paletteRow
                    enabled: !root.crashRecovery
                    spacing: 6
                    AccentSwatches {
                        diameter: root.dense ? 29 : 33
                        spacing: root.dense ? 3 : 5
                        selected: root.accent
                        onPicked: choice => root.theme?.setAccent(choice)
                    }
                    SettingsIconButton {
                        id: customColor
                        symbol: "color-picker"
                        label: KI18n.i18n("Custom color…")
                        onClicked: { picker.selectedColor = root.accent; picker.open() }
                        background: Rectangle {
                            radius: width / 2
                            border.color: Qt.alpha(root.palette.windowText, 0.12)
                            color: Qt.alpha(root.accent, customColor.hovered ? 0.46 : 0.19)
                        }
                    }
                }
            }
            Setting {
                objectName: "welcomeProfile"
                symbol: "video-display"
                text: KI18n.i18n("Project profile")
                summary: !root.applied && root.savedProfile.description ? root.savedProfile.description : format.currentText + ", " + rate.currentText
                onClicked: root.editProfile(false)
            }
            Setting {
                objectName: "welcomeHardware"
                symbol: "speedometer"
                text: KI18n.i18n("Hardware acceleration")
                summary: devices.hardware.codec || KI18n.i18n("Check")
                onClicked: root.step = "hardware"
            }
        }
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            visible: root.step === "hardware"
            Label {
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                text: KI18n.i18n("Check whether your graphics card can speed up video processing.")
            }
            HardwareOptions {
                id: devices
                Layout.fillWidth: true
                backend: root.backend
                hardware: root.hardware
            }
            Item { Layout.fillHeight: true }
        }
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 9
            visible: root.step === "profile" || root.step === "new"
            RowLayout {
                id: orientations
                Layout.fillWidth: true
                property var sizes: [3, 0]
                property var rates: [root.palFps ? 2 : 3, root.palFps ? 0 : 1]
                function choose(portrait) {
                    vertical.checked = portrait
                    format.currentIndex = sizes[portrait ? 1 : 0]
                    rate.currentIndex = rates[portrait ? 1 : 0]
                }
                SettingsActionButton {
                    Layout.fillWidth: true
                    text: KI18n.i18n("Horizontal")
                    checked: !vertical.checked
                    onClicked: orientations.choose(false)
                }
                SettingsActionButton {
                    id: vertical
                    objectName: "portraitProfile"
                    Layout.fillWidth: true
                    text: KI18n.i18n("Vertical")
                    onClicked: orientations.choose(true)
                }
            }
            GridLayout {
                Layout.fillWidth: true
                columns: 2
                columnSpacing: 14
                rowSpacing: 7
                Label { text: KI18n.i18n("Resolution") }
                EditorComboBox {
                    id: format
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    model: vertical.checked ? root.verticalModel : root.horizontalModel
                    textRole: "text"
                    valueRole: "value"
                    readonly property bool sd: !vertical.checked && /^720x(480|576)x/.test(String(currentValue))
                    onActivated: index => orientations.sizes[vertical.checked ? 1 : 0] = index
                }
                Label { text: KI18n.i18n("Frame Rate") }
                EditorComboBox {
                    id: rate
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    model: vertical.checked ? root.verticalFpsModel : root.horizontalFpsModel
                    textRole: "text"
                    valueRole: "value"
                    onActivated: index => orientations.rates[vertical.checked ? 1 : 0] = index
                }
                Label { text: KI18n.i18n("Video Tracks") }
                NumberInput { id: video; Layout.fillWidth: true; value: root.videoTracks }
                Label { text: KI18n.i18n("Audio Tracks") }
                NumberInput { id: audio; Layout.fillWidth: true; value: root.audioTracks }
            }
            Switch {
                id: interlace
                text: KI18n.i18n("Interlaced")
                enabled: !format.sd && !vertical.checked
            }
            SettingsActionButton {
                text: KI18n.i18n("Project Settings…")
                icon.name: "configure"
                flat: true
                onClicked: root.apply(true)
            }
        }
    }
    Dialogs.ColorDialog {
        id: picker
        title: KI18n.i18n("Choose primary color")
        options: Dialogs.ColorDialog.DontUseNativeDialog
        onAccepted: root.theme?.setAccent(selectedColor)
    }
}
