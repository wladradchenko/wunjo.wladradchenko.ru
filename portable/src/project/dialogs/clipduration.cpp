// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "clipduration.h"
#include <limits>

using namespace Qt::StringLiterals;

ClipDuration::ClipDuration(const Timecode &timecode, bool frames)
    : m_timecode(timecode)
    , m_frames(frames)
{
}

QString ClipDuration::formatFrame(int frame, int offset) const
{
    return m_frames ? QString::number(frame) : m_timecode.getTimecodeFromFrames(frame + offset);
}

int ClipDuration::parseFrame(const QString &text, int offset) const
{
    if (m_frames) {
        return int(qBound(qint64(0), text.toLongLong(), qint64(std::numeric_limits<int>::max())));
    }
    return text.size() < 11 ? 0 : qMax(0, m_timecode.getFrameCount(text) - offset);
}

ColorClipDialog::ColorClipDialog(const Timecode &timecode, bool frames, const QColor &color, int defaultDuration, int suggestedDuration)
    : ClipDuration(timecode, frames)
    , m_initialColor(color.toRgb())
    , m_initialDuration(suggestedDuration > 0 ? qMin(defaultDuration, suggestedDuration) : defaultDuration)
{
}

bool ColorClipDialog::accept(const QString &name, const QColor &color, int frames)
{
    if (!color.isValid() || frames < 0) {
        return false;
    }
    m_color = QColor::fromRgb(color.rgb());
    m_duration = frames;
    m_name = name;
    return true;
}

QString ColorClipDialog::resource() const
{
    return u"0x"_s + m_color.name().mid(1) + u"ff"_s;
}
