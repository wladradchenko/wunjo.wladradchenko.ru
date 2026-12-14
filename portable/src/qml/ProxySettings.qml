// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

SettingsScrollView {
    id: root

    required property var backend
    required property var encodingProfiles
    readonly property var values: backend.values
    readonly property bool narrow: width < 600
    readonly property bool twoFieldColumns: width >= 456
    readonly property int labelWidth: projectDialog ? 268 : 220
    readonly property int fieldHeight: Math.max(32, Math.ceil(metrics.height) + 8)
    property bool showAllowedParameters: false
    property var projectDialog: null
    property string searchQuery
    readonly property string query: searchQuery.trim().toLowerCase()
    readonly property var labels: ({
        enableproxy: projectDialog ? KI18n.i18n("Proxy clips") : KI18n.i18n("Enable proxy clips"),
        video: KI18n.i18n("Video"),
        images: KI18n.i18n("Images"),
        camcorder: KI18n.i18n("Camcorder"),
        generateproxy: projectDialog ? KI18n.i18n("Generate for videos larger than") : KI18n.i18n("Generate for videos above"),
        proxyminsize: KI18n.i18n("Minimum video width"),
        proxyscale: projectDialog ? KI18n.i18n("Proxy video resize (width)") : KI18n.i18n("Proxy video width"),
        videoProfile: KI18n.i18n("Encoding profile"),
        alphaProfile: KI18n.i18n("Alpha channel profile"),
        generateimageproxy: projectDialog ? KI18n.i18n("Generate for images larger than") : KI18n.i18n("Generate for images above"),
        proxyimageminsize: KI18n.i18n("Minimum image size"),
        proxyimagesize: KI18n.i18n("Proxy image size"),
        externalproxy: projectDialog ? KI18n.i18n("Camcorder proxy clips") : KI18n.i18n("Use camcorder proxy clips"),
        allowed: KI18n.i18n("Allowed FFmpeg parameters for proxy clips")
    })
    readonly property string searchText: Object.values(labels).join("\n")
    onQueryChanged: {
        if (query.length > 0 && labels.allowed.toLowerCase().includes(query))
            showAllowedParameters = true
    }

    leftPadding: 16
    FontMetrics { id: metrics; font: root.font }
    SystemPalette { id: colors }
    background: Rectangle { color: colors.window }

    component Caption: Label {
        id: caption
        visible: !root.projectDialog
        Layout.preferredWidth: root.narrow ? -1 : 116
        Layout.alignment: Qt.AlignTop
        Layout.topMargin: 5
        wrapMode: Text.WordWrap
        font.weight: Font.DemiBold
        background: Rectangle {
            visible: root.query.length > 0 && caption.text.toLowerCase().includes(root.query)
            color: colors.highlight
            opacity: 0.28
            radius: 3
        }
    }

    component FieldLabel: Label {
        id: label
        wrapMode: Text.WordWrap
        Layout.fillWidth: true
        Layout.preferredWidth: root.twoFieldColumns ? root.labelWidth : -1
        Layout.minimumWidth: root.projectDialog && root.twoFieldColumns ? root.labelWidth : 0
        Layout.maximumWidth: root.twoFieldColumns ? root.labelWidth : Infinity
        background: Rectangle {
            visible: root.query.length > 0 && label.text.toLowerCase().includes(root.query)
            color: colors.highlight
            opacity: 0.28
            radius: 3
        }
    }

    component Option: CheckBox {
        id: option
        required property string setting
        property bool inForm: true
        Layout.preferredWidth: inForm && root.twoFieldColumns ? root.labelWidth : -1
        Layout.minimumWidth: root.projectDialog && inForm && root.twoFieldColumns ? root.labelWidth : 0
        Layout.maximumWidth: inForm && root.twoFieldColumns ? root.labelWidth : Infinity
        enabled: root.backend.editable(setting)
        text: root.labels[setting]
        checked: root.values[setting]
        onToggled: root.backend.setValue(setting, checked)

        contentItem: FieldLabel {
            text: option.text
            leftPadding: option.mirrored ? 0 : option.indicator.width + option.spacing
            rightPadding: option.mirrored ? option.indicator.width + option.spacing : 0
            verticalAlignment: Text.AlignVCenter
        }
    }

    component IconButton: SettingsActionButton {
        display: AbstractButton.IconOnly
        ToolTip.text: text
        ToolTip.visible: hovered
    }

    component PixelValue: RowLayout {
        id: field
        required property string setting
        required property int minimum
        required property int maximum
        property bool active: true

        Layout.fillWidth: true
        enabled: active && root.backend.editable(setting)
        spacing: 5
        SettingsSpinBox {
            leftPadding: 7
            Layout.preferredWidth: 93
            implicitHeight: root.fieldHeight
            Accessible.name: root.labels[field.setting]
            from: field.minimum
            to: field.maximum
            number: root.values[field.setting]
            onNumberEdited: newValue => root.backend.setValue(field.setting, newValue)
        }
        Label { text: KI18n.i18n("px") }
        Item { Layout.fillWidth: true }
    }

    component ProfileRow: ColumnLayout {
        id: profileRow
        required property bool alpha
        readonly property string selection: alpha ? root.values.alphaProfile : root.values.videoProfile

        Layout.fillWidth: true
        spacing: 4

        RowLayout {
            Layout.fillWidth: true
            spacing: 6

            ComboBox {
                Layout.fillWidth: true
                implicitHeight: root.fieldHeight
                Accessible.name: profileRow.alpha ? root.labels.alphaProfile : root.labels.videoProfile
                model: profileRow.alpha ? root.backend.alphaProfiles : root.backend.videoProfiles
                textRole: "name"
                valueRole: "value"
                currentValue: profileRow.selection
                wheelEnabled: false
                onActivated: root.backend.selectEncoding(profileRow.alpha, currentValue)
            }
            IconButton {
                text: KI18n.i18n("Manage Encoding Profiles")
                icon.name: "configure"
                onClicked: encodingEditor.openFor(profileRow.alpha ? 1 : 0)
            }
            IconButton {
                visible: !!root.projectDialog && !profileRow.alpha
                icon.name: "run-build"
                text: KI18n.i18n("Compare proxy profiles efficiency")
                onClicked: root.projectDialog.compareProxies()
            }
            IconButton {
                id: info
                text: KI18n.i18n("Show Profile Parameters")
                icon.name: "dialog-information"
                checkable: true
            }
        }
        Label {
            Layout.fillWidth: true
            visible: info.checked
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
            text: profileRow.selection ? profileRow.selection.split(";")[0] : KI18n.i18n("Wunjo Make selects the encoding profile automatically.")
        }
    }

    Label {
        visible: !root.projectDialog
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        text: KI18n.i18n("These defaults apply to new projects. Use Project Settings to change the current project.")
    }

    Option { setting: "enableproxy"; inForm: false }

    GridLayout {
        Layout.fillWidth: true
        Layout.maximumWidth: 630
        columns: root.narrow || root.projectDialog ? 1 : 2
        enabled: root.values.enableproxy
        rowSpacing: 14
        columnSpacing: 10

        Caption { text: root.labels.video }
        GridLayout {
            Layout.fillWidth: true
            columns: root.twoFieldColumns ? 2 : 1
            columnSpacing: 13
            rowSpacing: 5

            Option { setting: "generateproxy"; Layout.fillWidth: true }
            PixelValue { setting: "proxyminsize"; minimum: 0; maximum: 10000; active: root.values.generateproxy }

            FieldLabel { text: root.labels.proxyscale }
            PixelValue { setting: "proxyscale"; minimum: 200; maximum: 100000 }

            FieldLabel { text: root.labels.videoProfile }
            ProfileRow { alpha: false }

            FieldLabel { visible: !root.projectDialog; text: root.labels.alphaProfile }
            ProfileRow { visible: !root.projectDialog; alpha: true }
        }

        Caption { text: root.labels.images }
        GridLayout {
            Layout.fillWidth: true
            columns: root.twoFieldColumns ? 2 : 1
            columnSpacing: 13
            rowSpacing: 5

            Option { setting: "generateimageproxy"; Layout.fillWidth: true }
            PixelValue { setting: "proxyimageminsize"; minimum: 500; maximum: 100000; active: root.values.generateimageproxy }

            FieldLabel { text: root.labels.proxyimagesize }
            PixelValue { setting: "proxyimagesize"; minimum: 200; maximum: 100000 }
        }

        Caption { text: root.labels.camcorder }
        GridLayout {
            Layout.fillWidth: true
            columns: root.twoFieldColumns ? 2 : 1
            columnSpacing: 13
            rowSpacing: 5

            Option { setting: "externalproxy"; Layout.fillWidth: true }
            RowLayout {
                Layout.fillWidth: true
                spacing: 6

                ComboBox {
                    Layout.fillWidth: true
                    implicitHeight: root.fieldHeight
                    Accessible.name: KI18n.i18n("Camcorder proxy profile")
                    model: root.backend.camcorderProfiles
                    textRole: "name"
                    valueRole: "value"
                    currentValue: root.values.camcorderProfile
                    wheelEnabled: false
                    onActivated: root.backend.selectCamcorder(currentValue)
                }
                IconButton {
                    text: KI18n.i18n("Manage camcorder profiles")
                    icon.name: "configure"
                    onClicked: root.backend.camcorderEditorRequested()
                }
            }
        }
    }

    GridLayout {
        visible: !!root.projectDialog && root.values.enableproxy && root.values.externalproxy
        Layout.fillWidth: true
        Layout.maximumWidth: 630
        columns: 1
        Repeater {
            model: [KI18n.i18n("Relative path from clip to proxy:"), KI18n.i18n("Prefix of proxy:"), KI18n.i18n("Suffix of proxy:"),
                    KI18n.i18n("Relative path from proxy to clip:"), KI18n.i18n("Prefix of clip:"), KI18n.i18n("Suffix of clip:")]
            delegate: RowLayout {
                id: row
                required property int index
                required property string modelData
                Layout.fillWidth: true
                spacing: 13
                Label { Layout.preferredWidth: root.labelWidth; text: row.modelData; wrapMode: Text.WordWrap }
                SettingsField { readOnly: true; text: root.projectDialog?.cameraFields[row.index] ?? "" }
            }
        }
    }
    SettingsActionButton {
        visible: !root.projectDialog
        text: root.labels.allowed
        icon.name: root.showAllowedParameters ? "arrow-down" : "arrow-right"
        flat: true
        checkable: true
        checked: root.showAllowedParameters
        onToggled: root.showAllowedParameters = checked
    }
    ColumnLayout {
        Layout.fillWidth: true
        Layout.maximumWidth: 630
        visible: root.showAllowedParameters
        spacing: 6

        Label {
            Layout.fillWidth: true
            text: KI18n.i18n("Separate parameter names with commas.")
            wrapMode: Text.WordWrap
        }
        ScrollView {
            Layout.fillWidth: true
            Layout.preferredHeight: 98
            clip: true
            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
            TextArea {
                text: root.backend.allowedParameters
                Accessible.name: root.labels.allowed
                readOnly: !root.backend.editable("safeFFmpegParams")
                selectByMouse: true
                wrapMode: TextEdit.Wrap
                rightPadding: 16
                onTextChanged: {
                    if (activeFocus)
                        root.backend.setAllowedParameters(text)
                }
            }
        }
        SettingsActionButton {
            text: KI18n.i18n("Reset")
            icon.name: "view-refresh"
            enabled: root.backend.editable("safeFFmpegParams")
            onClicked: root.backend.resetAllowedParameters()
        }
    }

    EncodingProfileManager {
        id: encodingEditor
        parent: Overlay.overlay
        backend: root.encodingProfiles
    }
}
