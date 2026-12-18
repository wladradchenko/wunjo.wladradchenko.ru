// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
import QtQuick

// Top-level Quick windows do not inherit their transient parent's palette.
// Follow the application color scheme, including changes made while a dialog is open.
Palette {
    readonly property SystemPalette colors: SystemPalette {}
    readonly property SystemPalette muted: SystemPalette { colorGroup: SystemPalette.Disabled }
    window: colors.window
    windowText: colors.windowText
    base: colors.base
    alternateBase: colors.alternateBase
    text: colors.text
    button: colors.button
    buttonText: colors.buttonText
    highlight: colors.highlight
    highlightedText: colors.highlightedText
    placeholderText: colors.placeholderText
    light: colors.light
    mid: colors.mid
    link: colors.accent
    linkVisited: colors.accent
    midlight: colors.midlight
    dark: colors.dark
    shadow: colors.shadow
    disabled.text: muted.text
    disabled.windowText: muted.windowText
    disabled.buttonText: muted.buttonText
}
