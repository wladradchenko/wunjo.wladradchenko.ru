// SPDX-License-Identifier: GPL-3.0-only
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

Dialog {
    id: motionRender
    required property var motion
    property bool automatic: false
    readonly property var updateJob: automatic ? motion?.timelineUpdate : null
    readonly property string phase: updateJob?.phase ?? ""
    readonly property int progress: (automatic ? updateJob : job)?.progress ?? 0
    readonly property bool preparing: phase === "waiting" || phase === "applying" || !!waiting
    property bool hiddenByUser: false
    popupType: Popup.Window
    objectName: automatic ? "motionUpdate" : "motionImport"
    parent: Overlay.overlay
    anchors.centerIn: parent
    width: Math.min(420, parent ? parent.width - 32 : 420)
    modal: !automatic
    closePolicy: error ? Popup.CloseOnEscape : Popup.NoAutoClose
    standardButtons: error ? Dialog.Close : Dialog.NoButton
    title: {
        if (!automatic) return KI18n.i18n("Render motion clip")
        if (phase === "waiting") return KI18n.i18n("Waiting to pre-render changes")
        if (phase === "applying") return KI18n.i18n("Updating clips on the timeline")
        if (phase === "failed") return KI18n.i18n("Could not update timeline clips")
        return KI18n.i18n("Pre-rendering changes for the timeline")
    }
    readonly property string error: automatic ? updateJob?.error ?? "" : job.error || job.timeline_error || ""
    property var job: ({})
    property var waiting
    // A single dialog belongs to the workspace, even with several timeline tabs.
    // Hiding it must not cancel the job or reopen it on the next progress tick.
    onPhaseChanged: Qt.callLater(syncUpdate)
    function syncUpdate() {
        if (!phase) {
            hiddenByUser = false
            close()
        } else if (!visible && (!hiddenByUser || phase === "failed")) {
            // Measure the name and controls before centering the popup window.
            contents.forceLayout()
            open()
        }
    }
    function start(id, track, position) {
        if (!motion) return
        const current = motion.request({action: "status"})
        waiting = current.state === "running" && current.preview ? {id, track, position} : null
        job = waiting ? current : motion.dropScene(id, track, position)
        open()
    }
    contentItem: Column {
        id: contents
        spacing: 10
        Label {
            width: parent.width
            text: motionRender.title
            font.weight: Font.DemiBold
            wrapMode: Text.Wrap
        }
        Label {
            width: parent.width
            wrapMode: Text.Wrap
            textFormat: Text.PlainText
            text: motionRender.automatic ? motionRender.updateJob?.name ?? "" : motionRender.job.name || ""
        }
        Label {
            visible: !!motionRender.error
            width: parent.width
            text: motionRender.error
            textFormat: Text.PlainText
            maximumLineCount: 8
            wrapMode: Text.Wrap
            elide: Text.ElideRight
            ToolTip.visible: truncated && hover.hovered
            ToolTip.text: text
            HoverHandler { id: hover }
        }
        RowLayout {
            visible: !motionRender.error
            width: parent.width
            height: Math.max(20, implicitHeight)
            spacing: 10
            ProgressBar {
                objectName: "motionRenderProgress"
                Layout.fillWidth: true
                indeterminate: visible && (motionRender.preparing || !motionRender.progress)
                to: 100
                value: motionRender.progress
                Accessible.name: motionRender.title
            }
            Label {
                objectName: "motionRenderPercent"
                visible: !motionRender.preparing && motionRender.progress > 0
                text: motionRender.progress + "%"
                horizontalAlignment: Text.AlignRight
                Layout.minimumWidth: 42
            }
        }
        SettingsActionButton {
            objectName: "hideMotionProgress"
            visible: motionRender.automatic && !motionRender.error
            anchors.right: parent.right
            text: KI18n.i18n("Hide progress")
            onClicked: {
                motionRender.hiddenByUser = true
                motionRender.close()
            }
        }
    }
    Timer {
        interval: 150
        repeat: true
        running: !motionRender.automatic && motionRender.visible && !motionRender.error && !!motionRender.motion
        onTriggered: {
            const next = motionRender.motion.request({action: "status"})
            if (next.id !== motionRender.job.id) { motionRender.close(); return }
            if (motionRender.waiting && next.state !== "running") {
                const target = motionRender.waiting
                motionRender.start(target.id, target.track, target.position)
                return
            }
            motionRender.job = next
            if (!motionRender.error && next.state === "done") motionRender.close()
        }
    }
}
