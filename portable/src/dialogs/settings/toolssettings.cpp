// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "toolssettings.h"

#include "wunjosettings.h"

ToolsSettings::ToolsSettings(QObject *parent)
    : QObject(parent)
    , m_saved(read())
    , m_draft(m_saved)
{
}

bool ToolsSettings::razorModeEditable() const
{
    return !WunjoSettings::isSubtitle_razor_modeImmutable();
}

bool ToolsSettings::intervalEditable() const
{
    return !WunjoSettings::isLimitAutoKeyframesIntervalImmutable();
}

ToolsSettings::Values ToolsSettings::read(bool defaults) const
{
    const int mode = defaults && razorModeEditable() ? WunjoSettings::defaultSubtitle_razor_modeValue() : WunjoSettings::subtitle_razor_mode();
    const int interval = defaults && intervalEditable() ? WunjoSettings::defaultLimitAutoKeyframesIntervalValue() : WunjoSettings::limitAutoKeyframesInterval();
    return {mode == 1 ? 1 : 0, qBound(2, interval, 99)};
}

void ToolsSettings::setRazorMode(int mode)
{
    if (razorModeEditable() && (mode == 0 || mode == 1) && mode != m_draft.razorMode) {
        m_draft.razorMode = mode;
        Q_EMIT changed();
    }
}

void ToolsSettings::setKeyframeInterval(int interval)
{
    interval = qBound(2, interval, 99);
    if (intervalEditable() && interval != m_draft.keyframeInterval) {
        m_draft.keyframeInterval = interval;
        Q_EMIT changed();
    }
}

bool ToolsSettings::isDefault() const
{
    return m_draft == read(true);
}

void ToolsSettings::reset(bool defaults)
{
    m_saved = read();
    m_draft = defaults ? read(true) : m_saved;
    Q_EMIT changed();
}

void ToolsSettings::apply()
{
    if (!hasChanges()) {
        return;
    }
    if (m_draft.razorMode != m_saved.razorMode) {
        WunjoSettings::setSubtitle_razor_mode(m_draft.razorMode);
    }
    if (m_draft.keyframeInterval != m_saved.keyframeInterval) {
        WunjoSettings::setLimitAutoKeyframesInterval(m_draft.keyframeInterval);
        // The active limit stores the interval itself, with zero meaning disabled.
        if (WunjoSettings::limitAutoKeyframes() > 0) {
            WunjoSettings::setLimitAutoKeyframes(m_draft.keyframeInterval);
        }
    }
    WunjoSettings::self()->save();
    reset();
}
