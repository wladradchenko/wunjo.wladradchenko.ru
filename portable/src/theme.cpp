/*
    SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "theme.h"
#include "wunjosettings.h"

#include <KConfigGroup>
#include <KSharedConfig>
#include <KColorSchemeManager>
#include <KIconTheme>

#include <QApplication>
#include <QCoreApplication>
#include <QEvent>
#include <QDir>
#include <QRegularExpression>
#include <QStandardPaths>
#include <QFile>
#include <QGuiApplication>
#include <QIcon>
#include <QList>
#include <QPalette>
#include <QPixmapCache>
#include <QWindow>

#include <cmath>

namespace {

QColor blend(const QColor &a, const QColor &b, qreal t)
{
    return QColor(qRound(a.red() * t + b.red() * (1 - t)), qRound(a.green() * t + b.green() * (1 - t)), qRound(a.blue() * t + b.blue() * (1 - t)));
}

/** WCAG relative luminance, and the contrast a colour reaches against white —
 *  the light theme's base. 4.5:1 is the body-text threshold, 3:1 the one for
 *  borders and other non-text UI. */
qreal luminance(const QColor &c)
{
    const auto channel = [](qreal v) { return v <= 0.03928 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * channel(c.redF()) + 0.7152 * channel(c.greenF()) + 0.0722 * channel(c.blueF());
}

qreal contrastOnWhite(const QColor &c)
{
    return 1.05 / (luminance(c) + 0.05);
}

// Canonical mint accent shades from data/color-schemes/Wunjo.colors.
const QColor kMint(200, 237, 210);    // #C8EDD2
const QColor kMintDim(162, 224, 178); // #A2E0B2
const QColor kMintTint(43, 58, 50);   // #2B3A32
} // namespace

WunjoTheme *WunjoTheme::instance()
{
    static WunjoTheme *s_instance = new WunjoTheme;
    return s_instance;
}

WunjoTheme::WunjoTheme()
    : QObject(nullptr)
{
}

QColor WunjoTheme::accentInk() const
{
    float h, s, l, a;
    m_accent.getHslF(&h, &s, &l, &a);
    if (h < 0) {
        h = 0; // achromatic accent: no hue to preserve, only lightness matters
    }
    QColor ink = m_accent;
    const auto readable = [this](const QColor &color) {
        return m_dark ? (luminance(color) + 0.05) / (luminance(QColor(34, 34, 36)) + 0.05) >= 4.5
                      : contrastOnWhite(color) >= 4.5;
    };
    for (int i = 0; i < 100 && !readable(ink); ++i) {
        l = qBound(0.0f, l + (m_dark ? 0.01f : -0.01f), 1.0f);
        ink = QColor::fromHslF(h, s, l, a);
    }
    return ink;
}

QColor WunjoTheme::onAccent() const
{
    // Saturated green can have low HSL lightness but poor contrast with white.
    return contrastOnWhite(m_accent) >= 4.5 ? Qt::white : Qt::black;
}

QColor WunjoTheme::accentHover() const
{
    if (!m_dark) {
        // Hover/focus feedback lands on the light background just like the ink
        // does, so it is a step deeper into the ink rather than off the pastel.
        return accentInk().darker(115);
    }
    if (m_accent == kMint) {
        return kMintDim;
    }
    // A slightly deeper accent for hover/pressed feedback.
    return m_accent.lightness() > 128 ? m_accent.darker(112) : m_accent.lighter(118);
}

QColor WunjoTheme::accentTint() const
{
    if (m_accent == kMint && m_dark) {
        return kMintTint; // keep the current dark theme pixel-identical
    }
    // Selection/checked backgrounds: a faint wash of the accent over the base.
    return m_dark ? blend(m_accent, QColor(20, 20, 20), 0.20) : blend(m_accent, QColor(255, 255, 255), 0.26);
}


void WunjoTheme::applyScheme()
{
    KColorSchemeManager::instance()->activateSchemeId(m_dark ? QStringLiteral("Wunjo") : QStringLiteral("WunjoLight"));
}

void WunjoTheme::applyIconTheme()
{
    // The bundled icons bake a white (#fcfcfc) stroke and are loaded via plain
    // QIcon (no palette recoloring), so a light theme needs a dark-stroke copy.
    // "wunjo-light" is generated from "wunjo" at build time (data/icons-wunjo).
    const QString iconTheme = m_dark ? QStringLiteral("wunjo") : QStringLiteral("wunjo-light");
    if (QIcon::themeName() == iconTheme) {
        return;
    }
    // Only "breeze" exists on macOS: Craft's breeze-icons is a resource library
    // carrying a single theme of that name, so asking for "breeze-dark" there
    // leaves the fallback stage with nothing — see main.cpp for what that costs.
#ifdef Q_OS_MACOS
    QIcon::setFallbackThemeName(QStringLiteral("breeze"));
#else
    QIcon::setFallbackThemeName(m_dark ? QStringLiteral("breeze-dark") : QStringLiteral("breeze"));
#endif
    QIcon::setThemeName(iconTheme);
    KIconTheme::forceThemeForTests(iconTheme);
    QPixmapCache::clear();
    // Prod already-created windows to re-resolve their icons (no-op at startup
    // when none exist yet — icons then load with the correct theme directly).
    QEvent themeEvent(QEvent::ThemeChange);
    const auto windows = QGuiApplication::topLevelWindows();
    for (QWindow *w : windows) {
        QCoreApplication::sendEvent(w, &themeEvent);
    }
}

void WunjoTheme::applyPalette()
{
    if (qApp == nullptr) {
        return;
    }
    // Apply the selected accent after loading the colour scheme.
    QPalette palette = qApp->palette();
    // On the dark theme the selection is the accent damped towards the base
    // rather than the accent itself: text stays white on it, which is what
    // every icon in the application already is. Flipping the label to black on
    // a bright mint left those icons — pale monochrome strokes — invisible, and
    // they cannot follow the text the way a colour can.
    const QColor selection = m_dark ? blend(m_accent, QColor(20, 20, 20), 0.45) : m_accent;
    const QColor onSelection = m_dark ? QColor(255, 255, 255) : onAccent();
    palette.setColor(QPalette::Highlight, selection);
    palette.setColor(QPalette::HighlightedText, onSelection);
    palette.setColor(QPalette::Disabled, QPalette::Highlight, accentTint());
    palette.setColor(QPalette::Disabled, QPalette::HighlightedText, palette.color(QPalette::Active, QPalette::Text));
    // Links follow the accent too; a mint link on a blue theme reads as a
    // leftover rather than as a link. A link is ink by definition — on the light
    // theme it takes the darkened shade, not the pastel one.
    palette.setColor(QPalette::Accent, accentInk());
    palette.setColor(QPalette::Link, accentInk());
    palette.setColor(QPalette::Mid, blend(palette.windowText().color(), palette.window().color(), 0.14));
    palette.setColor(QPalette::PlaceholderText, blend(palette.text().color(), palette.base().color(), 0.63));
    palette.setColor(QPalette::LinkVisited, accentHover());
    qApp->setPalette(palette);

}

void WunjoTheme::apply()
{
    applyScheme();
    applyPalette();
    applyIconTheme();
    Q_EMIT themeChanged(m_dark);
    Q_EMIT accentChanged(m_accent);
}

void WunjoTheme::init()
{
    m_dark = WunjoSettings::apptheme() == WunjoSettings::EnumApptheme::dark;
    const QColor c = WunjoSettings::accentcolor();
    if (c.isValid()) {
        m_accent = c;
    }
    apply();
}

void WunjoTheme::setAppearance(bool dark, const QColor &accent)
{
    if (!accent.isValid()) {
        return;
    }
    m_dark = dark;
    m_accent = accent;
    WunjoSettings::setApptheme(dark ? WunjoSettings::EnumApptheme::dark : WunjoSettings::EnumApptheme::light);
    WunjoSettings::setAccentcolor(accent);
    WunjoSettings::self()->save();
    apply();
}

void WunjoTheme::setDark(bool dark)
{
    setAppearance(dark, m_accent);
}

void WunjoTheme::setAccent(const QColor &accent)
{
    setAppearance(m_dark, accent);
}
