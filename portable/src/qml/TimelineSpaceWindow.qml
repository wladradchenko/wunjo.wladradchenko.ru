// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18n("Add Space")
    preferredWidth: 430
    property int duration: initial.duration
    canSubmit: duration > 0
    onSubmitted: {
        backend.accept({duration, allTracks: allTracks.checked})
        close()
    }
    RowLayout {
        Label { Layout.fillWidth: true; text: KI18n.i18n("Duration:") }
        ClipTimeField {
            relativeEditing: true
            backend: root.backend
            frame: root.duration
            minimumFrame: 1
            Layout.preferredWidth: 160
            onFrameEdited: n => root.duration = n
            onSubmitted: root.submit()
        }
    }
    CheckBox { id: allTracks; text: KI18n.i18n("Insert space in all tracks") }
}
