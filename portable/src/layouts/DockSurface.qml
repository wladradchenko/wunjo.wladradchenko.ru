// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick

// KDDockWidgets puts this surface behind each guest, including floating panels.
Rectangle {
    readonly property QtObject dockWidgetCpp: parent
    anchors.fill: parent
    SystemPalette { id: colors }
    color: colors.window
}
