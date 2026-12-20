// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import org.kde.kirigami as Kirigami

ApplicationWindow {
    id: root
    objectName: "pluginSetupWindow"
    required property var backend
    readonly property var env: backend.environment.state
    readonly property var variants: backend.variants
    readonly property var models: backend.modelRows
    readonly property var transferKeys: Object.keys(backend.transfers)
    readonly property string activeKey: transferKeys[0] ?? ""
    readonly property var job: backend.transfers[activeKey]
    readonly property bool busy: env.busy || transferKeys.length > 0
    readonly property bool needsEnvironment: env.required && !env.ready
    property string chosen: ""
    readonly property var selected: variants.find(v => v.id === (chosen || backend.info.variant))
    readonly property var missing: models.filter(m => !m.ready && m.key.startsWith("file:"))
    readonly property bool ready: !busy && !needsEnvironment && !missing.length && (!variants.length || !!selected?.ready)
    readonly property bool blocked: missing.some(m => !m.downloadable)
        || (variants.length > 0 && !selected?.ready && !selected?.downloadable)
    property bool accepted: false
    property bool preparing: false
    property string downloading: ""
    title: KI18n.i18n("Set up %1", backend.info.name)
    flags: Qt.Dialog | Qt.WindowTitleHint | Qt.WindowCloseButtonHint | Qt.WindowMinimizeButtonHint
    palette: EditorPalette {}
    color: palette.window
    width: 448
    minimumWidth: 310
    minimumHeight: 170
    height: Math.max(minimumHeight, Math.min(520, Screen.desktopAvailableHeight - 80, body.implicitHeight + footerRow.implicitHeight + 58))
    onClosing: event => {
        if (busy) {
            event.accepted = false
            showMinimized()
        }
    }
    Shortcut { sequences: [StandardKey.Cancel]; onActivated: root.close() }

    function advance() {
        if (!preparing || busy) return
        // A finished transfer removes its key even after failure or cancellation.
        // Never skip that model or immediately retry a broken download.
        if (needsEnvironment || (downloading && !models.concat(variants).some(m => m.key === downloading && m.ready))) {
            preparing = false
            return
        }
        const next = missing[0] ?? (selected && !selected.ready ? selected : null)
        if (next) {
            downloading = next.key
            backend.startDownload(next.key)
            if (!backend.transfers[next.key]) preparing = false
            return
        }
        preparing = false
        if (selected) backend.setVariant(selected.id)
    }
    function prepare() {
        preparing = true
        downloading = ""
        if (needsEnvironment)
            backend.environment.install()
        else
            advance()
    }
    onBusyChanged: if (!busy) Qt.callLater(advance)
    SettingsLogDialog { id: logView; logText: root.backend.environment.log }

    ScrollView {
        id: area
        anchors.fill: parent
        anchors.margins: 18
        anchors.bottomMargin: footerRow.height + 34
        clip: true
        contentWidth: availableWidth
        contentHeight: body.implicitHeight
        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
        ColumnLayout {
            id: body
            width: area.availableWidth - 8
            spacing: 12
            RowLayout {
                Layout.fillWidth: true
                spacing: 12
                Rectangle {
                    radius: 10
                    implicitWidth: 40
                    implicitHeight: 40
                    color: Qt.alpha(root.palette.link, 0.12)
                    Kirigami.Icon {
                        anchors.centerIn: parent
                        width: 21
                        height: 21
                        isMask: true
                        source: root.ready ? "dialog-ok" : "download"
                        color: root.palette.link
                    }
                }
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 3
                    Label {
                        Layout.fillWidth: true
                        text: root.backend.info.name
                        textFormat: Text.PlainText
                        font.pixelSize: 18
                        font.bold: true
                        wrapMode: Text.Wrap
                    }
                    Label {
                        Layout.fillWidth: true
                        opacity: 0.78
                        wrapMode: Text.Wrap
                        text: root.ready ? KI18n.i18n("Ready to use") : root.busy ? KI18n.i18n("Preparing the plugin…")
                              : KI18n.i18n("Download the components needed for first use.")
                    }
                }
            }
            ProgressBar {
                Layout.fillWidth: true
                visible: root.busy
                indeterminate: root.env.busy
                from: 0
                to: 100
                value: root.job?.progress ?? 0
            }
            Label {
                Layout.fillWidth: true
                visible: root.env.required && !root.ready && !root.job
                text: root.env.message || KI18n.i18n("Python environment")
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
            }
            Label {
                Layout.fillWidth: true
                visible: !!root.job
                text: root.job ? KI18n.i18n("%1, %2%", root.job.detail || root.models.concat(root.variants).find(m => m.key === root.activeKey)?.label || "", root.job.progress) : ""
                textFormat: Text.PlainText
                wrapMode: Text.Wrap
            }
            Label {
                Layout.fillWidth: true
                visible: root.variants.length > 0
                text: KI18n.i18n("Model")
                font.bold: true
            }
            Repeater {
                model: root.variants
                delegate: RadioButton {
                    id: variantButton
                    required property var modelData
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    enabled: !root.busy && (modelData.ready || modelData.downloadable)
                    checked: root.selected?.id === modelData.id
                    onClicked: root.chosen = modelData.id
                    text: [modelData.label, modelData.blocker || modelData.status || modelData.size,
                           root.backend.info.recommended === modelData.label ? KI18n.i18n("Recommended") : ""].filter(Boolean).join(", ")
                    contentItem: Label {
                        leftPadding: variantButton.indicator.width + 8
                        text: variantButton.text
                        textFormat: Text.PlainText
                        wrapMode: Text.Wrap
                    }
                }
            }
            Button {
                id: files
                visible: root.missing.length > 0 && !root.busy
                checkable: true
                flat: true
                text: KI18n.i18n("Required files (%1)", root.missing.length)
                icon.name: checked ? "go-up" : "go-down"
            }
            Repeater {
                model: files.visible && files.checked ? root.missing : []
                delegate: Label {
                    required property var modelData
                    Layout.fillWidth: true
                    text: [modelData.label, modelData.size].filter(Boolean).join(", ")
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                }
            }
            SettingsNotice {
                visible: !!text
                warning: true
                text: root.backend.modelMessage || (root.blocked ? KI18n.i18n("Some files are unavailable. Check the plugin settings.") : "")
            }
        }
    }
    Flow {
        id: footerRow
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 16
        spacing: 6
        layoutDirection: Qt.RightToLeft
        SettingsActionButton {
            objectName: "pluginSetupAction"
            visible: !root.busy
            highlighted: true
            enabled: root.ready || (!root.blocked && !root.preparing)
            text: root.ready ? KI18n.i18n("Continue") : KI18n.i18n("Install")
            onClicked: {
                if (!root.ready) {
                    root.prepare()
                    return
                }
                if (root.selected) root.backend.setVariant(root.selected.id)
                root.accepted = true
                root.close()
            }
        }
        SettingsActionButton {
            visible: !!root.job
            text: root.job?.paused ? KI18n.i18n("Resume") : KI18n.i18n("Pause")
            onClicked: root.backend.pauseDownload(root.activeKey)
        }
        SettingsActionButton {
            visible: !root.busy || root.env.canCancel || !!root.job
            text: KI18n.i18n("Cancel")
            onClicked: {
                root.preparing = false
                if (root.job) root.backend.cancelDownload(root.activeKey)
                else if (root.env.canCancel) root.backend.environment.cancel()
                else root.close()
            }
        }
        SettingsActionButton {
            visible: root.busy
            text: KI18n.i18n("Minimize")
            onClicked: root.showMinimized()
        }
        SettingsActionButton {
            visible: !!root.backend.environment.log && !root.job
            text: KI18n.i18n("Show log")
            onClicked: logView.open()
        }
    }
}
