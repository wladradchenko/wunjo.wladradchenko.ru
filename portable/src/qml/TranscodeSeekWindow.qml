// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.ki18n

ClipJobWindow {
    id: root
    title: KI18n.i18nc("@title:window", "Transcode Clip")
    modality: Qt.NonModal
    preferredWidth: 590
    canSubmit: backend.sources.length > 0 && profile.currentIndex >= 0
    submitText: backend.action(backend.profile)
    onSubmitted: {
        backend.accept({profile: backend.profile, replace: replace.checked})
        close()
    }
    Label {
        Layout.fillWidth: true
        visible: !root.initial.userRequest
        wrapMode: Text.Wrap
        text: KI18n.i18n("The following clips are not usable for editing. This will transcode them in an edit friendly format and replace the original ones in your project.")
    }
    JobFileList { files: root.backend.sources }
    SettingsNotice { visible: text.length > 0; text: root.backend.message; showIcon: false; warning: true }
    RowLayout {
        spacing: 12
        Label { id: label; text: KI18n.i18n("Convert to") }
        EditorComboBox {
            id: profile
            objectName: "profile"
            Layout.fillWidth: true
            Layout.minimumWidth: 100
            implicitHeight: 32
            Accessible.name: label.text
            model: root.initial.profiles
            currentIndex: model.indexOf(root.backend.profile)
            onActivated: root.backend.profile = currentText
        }
    }
    CheckBox {
        id: replace
        objectName: "replace"
        text: KI18n.i18n("Replace clip by transcoded version in project")
        visible: root.initial.showReplace
        checked: root.initial.replace
        padding: 0
    }
}
