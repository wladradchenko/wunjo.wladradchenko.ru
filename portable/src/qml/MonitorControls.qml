// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts

ColumnLayout {
    id: root
    property var notice: ({})
    spacing: 0
    Item {
        objectName: "monitorToolbar"
        Layout.fillWidth: true
        Layout.preferredHeight: {
            for (const panel of children) {
                if (panel.visible) return Math.max(38, panel.implicitHeight)
            }
            return 38
        }
    }
    PanelNotice {
        messageData: root.notice
        onDismissed: root.notice = ({})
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
