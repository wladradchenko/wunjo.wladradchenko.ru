// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls

SpinBox {
    id: control

    // Preserve the native space for step buttons on either side of the editor.
    Binding {
        target: control.contentItem
        property: "leftPadding"
        value: Math.max(0, 8 - control.leftPadding)
        when: control.contentItem instanceof TextInput
    }
}
