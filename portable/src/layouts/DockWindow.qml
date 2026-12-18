// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import online.wunjo.make
import Wunjo.Dock 1.0

DockWindowBase {
    id: frame
    SystemPalette { id: colors }
    color: colors.window
    border.color: colors.mid

    // Floating docks live in a separate QQuickWindow with its own palette.
    Binding {
        target: frame.Window.window
        property: "palette"
        value: EditorPalette {}
        when: !!frame.Window.window
    }
}
