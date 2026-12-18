// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18n("Replace Clip")
    canSubmit: audio.checked || video.checked
    onSubmitted: {
        backend.accept({audio: audio.checked, video: video.checked})
        close()
    }
    Label {
        text: root.initial.message
        textFormat: Text.StyledText
        Layout.fillWidth: true
        wrapMode: Text.Wrap
    }
    CheckBox {
        id: audio
        text: KI18n.i18n("Replace audio")
        enabled: root.initial.audio
        checked: enabled
    }
    CheckBox {
        id: video
        text: KI18n.i18n("Replace video")
        enabled: root.initial.video
        checked: enabled && !root.initial.audio
    }
    SettingsNotice {
        visible: root.initial.difference !== 0
        warning: root.initial.difference < 0
        text: warning ? KI18n.i18n("Replacement clip is shorter than source clip.\nSome clips in timeline might not be replaced.")
                      : KI18n.i18n("Replacement clip duration is longer than your source clip")
    }
}
