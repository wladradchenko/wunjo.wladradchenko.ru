// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick

// The controller owns the editor. Delegates only arrange it in the shared scene.
Rectangle {
    id: slot
    color: "transparent"
    required property var controller
    readonly property Item editor: controller?.item ?? null
    implicitHeight: editor?.implicitHeight ?? 0
    implicitWidth: editor?.implicitWidth ?? 0
    visible: !!controller?.shown

    // Repeater may install a new delegate before it destroys the previous one.
    // Only the current visual parent may detach an editor during a move.
    property Item attachedEditor
    function detach() {
        if (attachedEditor && attachedEditor.parent === slot) {
            attachedEditor.anchors.fill = undefined
            attachedEditor.parent = null
        }
        attachedEditor = null
    }
    onEditorChanged: {
        detach()
        if (editor) {
            editor.parent = slot
            editor.anchors.fill = slot
            attachedEditor = editor
        }
    }
    Component.onDestruction: detach()
}
