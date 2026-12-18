// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls

Frame {
    id: card
    padding: 12
    background: Rectangle {
        radius: 10
        color: Qt.tint(card.palette.window, Qt.alpha(card.palette.windowText, 0.065))
    }
}
