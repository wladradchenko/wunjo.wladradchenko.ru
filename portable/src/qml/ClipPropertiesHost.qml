// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick
import org.kde.ki18n

FocusScope {
    Accessible.name: KI18n.i18n("Bin Clip Properties")
    property string clipId
    PanelHint {
        visible: !parent.clipId
        symbol: "adjustlevels"
        message: KI18n.i18n("Select a file in the Project Bin to see its properties.")
    }
}
