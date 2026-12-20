// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n
import online.wunjo.make as K

Item {
    id: root
    property var notice: ({})
    property var workspace
    property var scene
    property K.MonitorAutomask maskSource
    property url maskFrames
    readonly property bool editingClipMask: !!maskSource && (maskSource.maskMode === K.MaskModeType.MaskInput
        || maskSource.maskMode === K.MaskModeType.MaskEdit)
    readonly property var activeScene: editingClipMask ? maskSource : scene
    readonly property int mode: activeScene?.viewType ?? K.SceneType.MonitorSceneNone
    readonly property bool mask: mode === K.SceneType.MonitorSceneAutoMask
    readonly property bool roto: mode === K.SceneType.MonitorSceneRoto
    readonly property bool incompleteShape: roto && !scene.isDefined
        && scene.centerPoints.length > 0 && scene.centerPoints.length < 3
    readonly property bool transforming: mode === K.SceneType.MonitorSceneGeometry
        || mode === K.SceneType.MonitorSceneRotatedGeometry || mode === K.SceneType.MonitorSceneCorners
    readonly property bool editing: mask || roto || transforming
    implicitHeight: footer.implicitHeight

    function finishEditing() {
        if (roto && !scene.isDefined && scene.centerPoints.length > 2)
            scene.closeShape()
        K.Core.triggerAction("monitor_editmode")
    }

    // The video is a native child window. Keep this layer in its content item
    // so it follows fullscreen and survives replacement of the effect scene.
    Item {
        id: layer
        parent: root.workspace?.clipMonitor ? null : (root.workspace?.video?.contentItem ?? null)
        anchors.fill: parent
        z: 20
        visible: !!parent && !!root.scene
        onVisibleChanged: if (visible) reveal(3000)
        function reveal(delay: int) {
            hideTimer.interval = delay
            hideTimer.restart()
        }
        Connections {
            target: root.workspace?.video ?? null
            function onVisibleChanged() {
                if (root.workspace?.video?.visible) layer.reveal(3000)
            }
        }
        Connections {
            target: root
            function onSceneChanged() { layer.reveal(3000) }
        }
        HoverHandler {
            enabled: !root.editing
            blocking: false
            property point lastPosition
            onPointChanged: {
                if (hovered && (lastPosition.x !== point.position.x || lastPosition.y !== point.position.y)) {
                    lastPosition = point.position
                    layer.reveal(1800)
                }
            }
            onHoveredChanged: layer.reveal(hovered ? 1800 : 300)
        }
        Timer { id: hideTimer }

        Binding {
            target: root.maskSource
            property: "projectEditorVisible"
            when: !!root.maskSource
            value: maskView.status === Loader.Ready && maskView.visible && !!root.workspace?.video?.visible
        }
        Loader {
            id: maskView
            anchors.fill: parent
            active: root.editingClipMask && !!root.scene
            onActiveChanged: if (!active) layer.reveal(1800)
            sourceComponent: K.MonitorAutomask {
                objectName: "projectMaskEditor"
                controller: root.maskSource.controller
                sourceFrames: root.maskFrames
                isClipMonitor: false
                center: root.scene.center
                scalex: root.scene.scalex
                scaley: root.scene.scaley
                offsetx: root.scene.offsetx
                offsety: root.scene.offsety
                maskStart: root.maskSource.maskStart
                maskEnd: root.maskSource.maskEnd
                duration: root.maskSource.duration
                keyframes: root.maskSource.keyframes
                boxCoords: root.maskSource.boxCoords
                centerPoints: root.maskSource.centerPoints
                centerPointsTypes: root.maskSource.centerPointsTypes
                onAddControlPoint: (x, y, extend, exclude) => root.maskSource.addControlPoint(x, y, extend, exclude)
                onMoveControlPoint: (index, x, y) => root.maskSource.moveControlPoint(index, x, y)
                onAddControlRect: (x, y, w, h, extend) => root.maskSource.addControlRect(x, y, w, h, extend)
                onGenerateMask: root.maskSource.generateMask()
                onExitMaskPreview: root.maskSource.exitMaskPreview()
            }
        }

        Item {
            id: player
            objectName: "monitorToolbar"
            readonly property var bar: children[0] ?? null
            readonly property bool shown: hideTimer.running || overPlayer.hovered || !!bar?.menuOpen
                || !!bar?.timeField?.activeFocus || !!bar?.timeField?.adjusting
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.bottom: parent.bottom
            anchors.bottomMargin: (root.scene?.controller?.rulerHeight ?? 0) + (layer.height < 270 ? 6 : 14)
            width: Math.max(0, Math.min(layer.width - 12, bar?.implicitWidth ?? 0))
            height: bar?.implicitHeight ?? 0
            visible: !root.editing && opacity > 0
            opacity: shown ? 1 : 0
            Behavior on opacity { NumberAnimation { duration: 160 } }
            HoverHandler { id: overPlayer; blocking: false }
        }

        Rectangle {
            id: status
            objectName: "monitorEditStatus"
            visible: root.transforming || root.roto
            anchors.top: parent.top
            anchors.right: parent.right
            anchors.topMargin: 9
            anchors.rightMargin: Math.min(48, Math.max(6, layer.width - content.implicitWidth - 24))
            width: Math.max(0, Math.min(layer.width - anchors.rightMargin - 6, content.implicitWidth + 16))
            height: content.implicitHeight + 8
            radius: 9
            color: "#dc191a1e"
            MouseArea { anchors.fill: parent; acceptedButtons: Qt.AllButtons }
            RowLayout {
                id: content
                anchors.centerIn: parent
                width: parent.width - 16
                spacing: 12
                Label {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    color: "white"
                    font.pixelSize: 13
                    text: root.transforming ? KI18n.i18n("Transform") : KI18n.i18n("Selection mode")
                    wrapMode: Text.Wrap
                }
                Button {
                    id: finish
                    objectName: "finishMonitorEdit"
                    text: root.incompleteShape ? KI18n.i18n("Cancel") : KI18n.i18n("Finish")
                    onClicked: root.finishEditing()
                    horizontalPadding: 10
                    verticalPadding: 5
                    contentItem: Label {
                        color: "white"
                        font.pixelSize: 13
                        font.weight: Font.DemiBold
                        text: finish.text
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                    background: Rectangle {
                        radius: 6
                        color: finish.down ? "#55ffffff" : finish.hovered ? "#40ffffff" : "#25ffffff"
                        border.color: finish.visualFocus ? "white" : "transparent"
                    }
                }
            }
        }
    }

    ColumnLayout {
        id: footer
        width: parent.width
        spacing: 0
        // Clip playback, recording and trimming share the fixed row below the image.
        Item {
            objectName: "monitorAuxToolbar"
            Layout.fillWidth: true
            implicitHeight: {
                for (const panel of children) {
                    if (panel.visible) return Math.max(38, panel.implicitHeight)
                }
                return 0
            }
        }
        PanelNotice {
            messageData: root.notice
            onDismissed: root.notice = ({})
        }
    }
    Timer {
        id: dismiss
        onTriggered: root.notice = ({})
    }
    onNoticeChanged: {
        dismiss.stop()
        if (notice.timeout > 0) {
            dismiss.interval = notice.timeout
            dismiss.start()
        }
    }
}
