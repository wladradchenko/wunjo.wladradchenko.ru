// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18n("Invalid clip")
    singleAction: true
    onSubmitted: {
        backend.accept({})
        close()
    }
    Shortcut { sequence: "Ctrl+Return"; onActivated: root.submit() }
    SettingsNotice { text: root.initial.message; warning: true }
    JobTextArea {
        readOnly: true
        label: root.title
        text: root.backend.paths.join("\n")
        implicitHeight: 144
    }
}
