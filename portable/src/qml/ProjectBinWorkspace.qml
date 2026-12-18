// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts

ColumnLayout {
    id: root
    signal noticeDismissed()
    required property var controls
    required property var tagPanel
    property bool tagsVisible: false
    property var notice: ({})
    spacing: 0
    function focusSearch() { toolbar.focusSearch() }

    ProjectBinToolbar {
        id: toolbar
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        controls: root.controls
    }
    ProjectBinTags {
        Layout.fillWidth: true
        Layout.minimumWidth: 0
        visible: root.tagsVisible
        tagPanel: root.tagPanel
    }
    Item {
        objectName: "binViewport"
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.preferredWidth: 350
        Layout.preferredHeight: 300
        clip: true
    }
    PanelNotice {
        messageData: root.notice
        onDismissed: root.noticeDismissed()
    }
}
