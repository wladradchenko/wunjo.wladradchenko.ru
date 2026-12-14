// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
TextField {
    id: field
    implicitHeight: Math.max(32, Math.ceil(fontMetrics.height) + 8)
    FontMetrics { id: fontMetrics; font: field.font }
    Layout.fillWidth: true
    Layout.minimumWidth: 50
    leftPadding: 8
    selectByMouse: true
}
