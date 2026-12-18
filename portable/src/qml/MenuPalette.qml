// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick

// Contrasting command lists on light workspaces. Keep the user's accent
// readable against charcoal, including for keyboard selection and checks.
Palette {
    required property color accentColor
    window: "#202020"
    base: window
    button: window
    alternateBase: "#2c2c2c"
    windowText: "#ffffff"
    text: windowText
    buttonText: windowText
    mid: "#424242"
    light: "#5c5c5c"
    dark: "#171717"
    link: Qt.tint(accentColor, "#66ffffff")
    highlight: Qt.tint(window, Qt.alpha(link, 0.32))
    highlightedText: windowText
    disabled.windowText: "#999999"
    disabled.text: disabled.windowText
    disabled.buttonText: disabled.windowText
}
