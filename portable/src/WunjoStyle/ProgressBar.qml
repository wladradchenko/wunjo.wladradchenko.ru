// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.ProgressBar {
    id: bar
    // Keep the native indeterminate animation.
    SystemPalette { id: colors }
    palette.dark: colors.accent
    background: Rectangle {
        implicitWidth: 160
        implicitHeight: 5
        radius: height / 2
        color: Qt.alpha(bar.palette.windowText, 0.12)
    }
}
