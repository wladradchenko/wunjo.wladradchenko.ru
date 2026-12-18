/*
    SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QColor>
#include <QObject>

// Shared color scheme and accent for the application palette and QML.
class WunjoTheme : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QColor accent READ accent NOTIFY accentChanged)
    Q_PROPERTY(bool dark READ isDark NOTIFY themeChanged)

public:
    static WunjoTheme *instance();

    QColor accent() const { return m_accent; }
    bool isDark() const { return m_dark; }

    /** Derived accent shades used by the editor. */
    QColor accentHover() const;
    QColor accentTint() const;

    /** @brief The accent as *ink* — accent text, borders, underlines, the reply
     *  dot: everything drawn directly on the window background.
     *
     * Preserve hue and saturation. Adjust lightness for contrast on both
     * backgrounds, including custom accent colors.
     */
    QColor accentInk() const;

    /** @brief Text and glyphs placed *on* the accent fill (selection blocks, the
     *  chat send button), i.e. the counterpart of accentInk(). */
    QColor onAccent() const;

    /** Load the persisted theme + accent from WunjoSettings and apply. Call once at startup. */
    void init();
    void setAppearance(bool dark, const QColor &accent);
    /** Re-activate the scheme and update the palette, then notify. */
    void apply();

public Q_SLOTS:
    void setDark(bool dark);
    void setAccent(const QColor &accent);

Q_SIGNALS:
    void accentChanged(const QColor &accent);
    void themeChanged(bool dark);

private:
    explicit WunjoTheme();
    void applyScheme();
    /** @brief Push the chosen accent into the application palette, so widgets
     *  that draw from it follow the theme instead of the scheme's mint. */
    void applyPalette();
    void applyIconTheme();

    bool m_dark = true;
    QColor m_accent = QColor(59, 130, 246); // #3B82F6
};
