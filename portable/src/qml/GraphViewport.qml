// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls

Item {
    id: viewport
    required property var graph
    clip: true
    Component.onCompleted: {
        graph.parent = viewport
        graph.anchors.fill = viewport
    }

    ToolTip.text: graph?.hint ?? ""
    ToolTip.visible: ToolTip.text.length > 0
    ToolTip.delay: 450
}
