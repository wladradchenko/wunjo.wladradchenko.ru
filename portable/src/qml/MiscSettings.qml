// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

SettingsScrollView {
    id: root

    required property var backend
    readonly property int fieldHeight: Math.max(30, Math.ceil(metrics.height) + 8)
    readonly property int durationWidth: Math.max(108, Math.ceil(metrics.advanceWidth("00:00:00:000")) + 16)
    readonly property bool compact: width < 600

    leftPadding: 16
    readonly property var values: backend.values
    property string searchQuery
    readonly property string searchText: Object.values(labels).join("\n")
    readonly property var labels: ({
        project: KI18n.i18n("Project"),
        defaultDurations: KI18n.i18n("Default durations"),
        clipImport: KI18n.i18n("Clip import"),
        editingAndLayout: KI18n.i18n("Editing and layout"),
        openlastproject: KI18n.i18n("Open last project on startup"),
        crashrecovery: KI18n.i18n("Autosave every"),
        checkfirstprojectclip: KI18n.i18n("Check if first added clip matches project profile"),
        keep_original_frame_size: KI18n.i18n("Keep clip original frame size on import"),
        automultistreams: KI18n.i18n("Automatically import all streams in multi stream clips"),
        autoimagesequence: KI18n.i18n("Automatically import image sequences"),
        use_exiftool: KI18n.i18n("Get clip metadata with ExifTool"),
        use_magicLantern: KI18n.i18n("Get clip metadata created by Magic Lantern"),
        ignoresubdirstructure: KI18n.i18n("Ignore subfolder structure on import"),
        exportframe_usingsourceres: KI18n.i18n("Export image using source resolution"),
        disable_effect_parameters: KI18n.i18n("Disable parameters when the effect is disabled"),
        enableBuiltInEffects: KI18n.i18n("Enable Built-in Effects"),
        color_duration: KI18n.i18n("Color clips"),
        image_duration: KI18n.i18n("Image clips"),
        title_duration: KI18n.i18n("Title clips"),
        sequence_duration: KI18n.i18n("Image sequence"),
        transition_duration: KI18n.i18n("Transitions"),
        fade_duration: KI18n.i18n("Fades"),
        mix_duration: KI18n.i18n("Mixes"),
        subtitle_duration: KI18n.i18n("Subtitles"),
        tabposition: KI18n.i18n("Tab position"),
        preferredcomposite: KI18n.i18n("Track compositing")
    })

    FontMetrics { id: metrics; font: root.font }
    SystemPalette { id: colors }

    background: Rectangle { color: colors.window }

    component SearchLabel: Label {
        id: label
        readonly property string query: root.searchQuery.trim().toLowerCase()
        background: Rectangle {
            visible: label.query.length > 0 && label.text.toLowerCase().includes(label.query)
            color: colors.highlight
            opacity: 0.28
            radius: 3
        }
    }

    component SectionHeading: SearchLabel {
        Layout.preferredWidth: root.compact ? -1 : 148
        Layout.fillWidth: root.compact
        Layout.alignment: Qt.AlignTop
        Layout.topMargin: root.compact ? 0 : 4
        font.weight: Font.DemiBold
        wrapMode: Text.WordWrap
    }

    component Option: CheckBox {
        id: option

        required property string setting
        readonly property int contentWidth: Math.ceil(metrics.advanceWidth(text)) + (indicator?.width ?? 0)
                                            + spacing + leftPadding + rightPadding + 4

        Layout.fillWidth: true
        Layout.preferredWidth: contentWidth
        Layout.maximumWidth: contentWidth
        implicitHeight: Math.max(24, implicitContentHeight, implicitIndicatorHeight)
        topPadding: 0
        bottomPadding: 0
        enabled: root.backend.editable(setting)
        checked: root.values[setting]
        text: root.labels[setting]
        onToggled: root.backend.setValue(setting, checked)

        contentItem: SearchLabel {
            leftPadding: option.mirrored ? 0 : option.indicator.width + option.spacing
            rightPadding: option.mirrored ? option.indicator.width + option.spacing : 0
            verticalAlignment: Text.AlignVCenter
            wrapMode: Text.WordWrap
            text: option.text
            font: option.font
        }
    }

    component OptionWithHelp: Row {
        id: optionRow

        required property string setting
        required property string help

        Layout.fillWidth: true
        spacing: 3

        Option {
            id: option
            setting: optionRow.setting
            width: Math.min(contentWidth, Math.max(0, optionRow.width - (helpButton.visible ? helpButton.width + optionRow.spacing : 0)))
        }

        SettingsActionButton {
            id: helpButton

            visible: optionRow.help.length > 0
            flat: true
            display: AbstractButton.IconOnly
            icon.name: "dialog-information"
            text: KI18n.i18n("About %1", option.text)
            width: 24
            height: 24
            anchors.verticalCenter: option.verticalCenter
            checkable: true
            ToolTip.visible: hovered || checked
            ToolTip.text: optionRow.help
            onHoveredChanged: {
                if (!hovered)
                    checked = false
            }
        }

    }

    component AutosaveValue: SettingsSpinBox {
        required property string setting
        number: root.values[setting]
        enabled: root.values.crashrecovery && root.backend.editable(setting)
        implicitHeight: root.fieldHeight
        Layout.preferredWidth: 80
        onNumberEdited: newValue => root.backend.setValue(setting, newValue)
    }

    component Duration: RowLayout {
        id: duration

        required property string setting
        readonly property string label: root.labels[setting]
        readonly property string savedText: root.backend.formatDuration(root.values[setting])

        Layout.fillWidth: true
        spacing: 8

        SearchLabel {
            Layout.fillWidth: true
            text: duration.label
            wrapMode: Text.WordWrap
        }
        TextField {
            id: input

            Layout.preferredWidth: root.durationWidth
            implicitHeight: root.fieldHeight
            Accessible.name: duration.label
            enabled: root.backend.editable(duration.setting)
            inputMask: root.backend.durationMask
            leftPadding: 8
            selectByMouse: true
            background: Rectangle {
                color: colors.alternateBase
                border.color: input.activeFocus ? input.palette.link : colors.mid
                radius: 4
            }
            text: duration.savedText
            onTextEdited: {
                if (acceptableInput)
                    root.backend.setValue(duration.setting, text)
            }
            onEditingFinished: {
                if (!acceptableInput)
                    text = Qt.binding(() => duration.savedText)
            }
        }
    }

    GridLayout {
        Layout.fillWidth: true
        columns: root.compact ? 1 : 2
        rowSpacing: 14
        columnSpacing: 14

        SectionHeading { text: root.labels.project }
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 2

            Option { setting: "openlastproject" }
            GridLayout {
                id: autosaveRow
                Layout.fillWidth: true
                columns: root.compact ? 1 : 3
                columnSpacing: 6
                rowSpacing: 4

                Option { setting: "crashrecovery" }

                RowLayout {
                    spacing: 6

                    AutosaveValue {
                        setting: "autosave_time"
                        Accessible.name: KI18n.i18n("Autosave interval in seconds")
                        from: 5
                        to: 600
                    }
                    Label { text: KI18n.i18n("seconds or"); enabled: root.values.crashrecovery }
                    AutosaveValue {
                        setting: "autosave_ops"
                        Accessible.name: KI18n.i18n("Autosave interval in operations")
                        from: 10
                        to: 200
                    }
                    Label { text: KI18n.i18n("operations"); enabled: root.values.crashrecovery }
                }
                Item { Layout.fillWidth: true; visible: autosaveRow.columns > 1 }
            }
        }

        SectionHeading { text: root.labels.clipImport }
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 1

            Option { setting: "checkfirstprojectclip" }
            Option { setting: "keep_original_frame_size" }
            Option { setting: "automultistreams" }
            Option { setting: "autoimagesequence" }
            OptionWithHelp {
                setting: "use_exiftool"
                help: root.backend.exifToolAvailable ? "" : KI18n.i18n("ExifTool was not found. Install it to read clip metadata with ExifTool.")
            }
            Option { setting: "use_magicLantern" }
            OptionWithHelp {
                setting: "ignoresubdirstructure"
                help: KI18n.i18n("This will import all files into a top-level folder.")
            }
        }

        SectionHeading { text: root.labels.editingAndLayout }
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 3

            Option { setting: "exportframe_usingsourceres" }
            Option { setting: "disable_effect_parameters" }
            OptionWithHelp {
                setting: "enableBuiltInEffects"
                help: KI18n.i18n("Adds Flip, Transform and Volume controls to clips. The effects are applied when you change a parameter.")
            }
            GridLayout {
                columns: 2
                columnSpacing: 10
                rowSpacing: 4

                SearchLabel { text: root.labels.tabposition; wrapMode: Text.WordWrap }
                EditorComboBox {
                    Layout.preferredWidth: 166
                    implicitHeight: root.fieldHeight
                    enabled: root.backend.editable("tabposition")
                    model: [KI18n.i18n("Top"), KI18n.i18n("Bottom")]
                    currentIndex: root.values.tabposition
                    wheelEnabled: false
                    Accessible.name: root.labels.tabposition
                    onActivated: root.backend.setValue("tabposition", currentIndex)
                }

                SearchLabel { text: root.labels.preferredcomposite; wrapMode: Text.WordWrap }
                EditorComboBox {
                    Layout.preferredWidth: 166
                    implicitHeight: root.fieldHeight
                    enabled: root.backend.editable("preferredcomposite")
                    model: [KI18n.i18n("Auto")].concat(root.backend.compositingModes)
                    currentIndex: root.backend.compositingModes.indexOf(root.values.preferredcomposite) + 1
                    wheelEnabled: false
                    Accessible.name: root.labels.preferredcomposite
                    onActivated: root.backend.setValue("preferredcomposite", currentIndex === 0 ? "" : root.backend.compositingModes[currentIndex - 1])
                }
            }
        }

        SectionHeading { text: root.labels.defaultDurations }
        GridLayout {
            Layout.fillWidth: true
            Layout.maximumWidth: 518
            columns: width >= 475 ? 2 : 1
            uniformCellWidths: true
            columnSpacing: 20
            rowSpacing: 5

            Duration { setting: "color_duration" }
            Duration { setting: "image_duration" }
            Duration { setting: "title_duration" }
            Duration { setting: "sequence_duration" }
            Duration { setting: "transition_duration" }
            Duration { setting: "fade_duration" }
            Duration { setting: "mix_duration" }
            Duration { setting: "subtitle_duration" }
        }
    }
}
