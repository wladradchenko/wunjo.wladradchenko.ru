// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18n("Create animation")
    property int frames: initial.duration
    canSubmit: path.text.trim().length > 0 && frames > 0
    onSubmitted: {
        duration.commit()
        backend.accept({path: path.text.trim(), duration: frames})
        close()
    }
    Label { text: path.label }
    JobPathField {
        id: path
        label: KI18n.i18n("Save animation as")
        text: root.initial.path
        backend: root.backend
        save: true
        onEdited: value => text = value
    }
    RowLayout {
        Layout.fillWidth: true
        Label { text: KI18n.i18n("Animation duration"); Layout.fillWidth: true }
        ClipTimeField {
            id: duration
            objectName: "duration"
            Layout.preferredWidth: 164
            backend: root.initial.clock
            frame: root.frames
            minimumFrame: 1
            relativeEditing: true
            onFrameEdited: value => root.frames = value
            onSubmitted: root.submit()
        }
    }
}
