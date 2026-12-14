/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#include "appearancesettings.h"

#include "theme.h"
#include "wunjosettings.h"

AppearanceSettings::AppearanceSettings(QObject *parent)
    : QObject(parent)
    , m_saved(read())
    , m_draft(m_saved)
{
}

AppearanceSettings::Values AppearanceSettings::read(bool defaults)
{
    const QColor color = WunjoSettings::accentcolor();
    return {defaults ? WunjoSettings::defaultAppthemeValue() : WunjoSettings::apptheme(),
            defaults || !color.isValid() ? WunjoSettings::defaultAccentcolorValue() : color};
}

int AppearanceSettings::theme() const { return m_draft.theme; }
QColor AppearanceSettings::primaryColor() const { return m_draft.primaryColor; }
bool AppearanceSettings::hasChanges() const { return m_draft != m_saved; }
bool AppearanceSettings::isDefault() const { return m_draft == read(true); }

void AppearanceSettings::setTheme(int theme)
{
    if ((theme == WunjoSettings::EnumApptheme::dark || theme == WunjoSettings::EnumApptheme::light) && theme != m_draft.theme) {
        m_draft.theme = theme;
        Q_EMIT changed();
    }
}

void AppearanceSettings::setPrimaryColor(const QColor &color)
{
    if (color.isValid() && color != m_draft.primaryColor) {
        m_draft.primaryColor = color;
        Q_EMIT changed();
    }
}

void AppearanceSettings::reset(bool defaults)
{
    m_saved = read();
    m_draft = defaults ? read(true) : m_saved;
    Q_EMIT changed();
}

void AppearanceSettings::apply()
{
    if (!hasChanges()) {
        return;
    }
    m_saved = m_draft;
    WunjoTheme::instance()->setAppearance(m_saved.theme == WunjoSettings::EnumApptheme::dark, m_saved.primaryColor);
    Q_EMIT changed();
}
