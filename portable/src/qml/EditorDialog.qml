// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls.Basic as Basic

Basic.Dialog {
    id: surface

    // The overlay can attach after construction. Follow the host even when
    // the popup is moved into a floating dock with a different window.
    Binding on palette {
        when: !!surface.parent?.Window.window
        value: surface.parent?.Window.window?.palette
    }
}
