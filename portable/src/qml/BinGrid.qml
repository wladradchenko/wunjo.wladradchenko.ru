// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick

GridView {
    required property real thumbnailHeight
    property bool tiles: true
    // Bin zoom controls tile width independently of project aspect ratio.
    readonly property real preferredCellWidth: Math.max(74, thumbnailHeight + 8)
    readonly property real tileImageHeight: Math.max(42, Math.round((cellWidth - 8) * 9 / 16))
    cellWidth: Math.max(1, tiles ? Math.min(width, preferredCellWidth) : width)
    cellHeight: tiles ? tileImageHeight + Math.ceil(gridFont.height) * 2 + 10 : Math.ceil(gridFont.height) * 2 + 16
    FontMetrics { id: gridFont }
    clip: true
    focus: true
}
