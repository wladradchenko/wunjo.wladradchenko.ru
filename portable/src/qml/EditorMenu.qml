// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls

Menu {
    id: surface

    // The overlay can attach after construction. Follow the host even when
    // the popup is moved into a floating dock with a different window.
    readonly property var hostPalette: parent?.Window.window?.palette
    readonly property MenuPalette contrast: MenuPalette {
        accentColor: surface.hostPalette?.link ?? "transparent"
    }
    Binding on palette {
        when: !!surface.hostPalette
        value: surface.hostPalette?.window.hslLightness > 0.5 ? surface.contrast : surface.hostPalette
    }
}
