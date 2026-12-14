// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "timelinesettings.h"

#include "core.h"
#include "wunjosettings.h"

#include <QFontDatabase>
#include <QFontInfo>

using namespace Qt::StringLiterals;

namespace
{
const auto trackHeightKey = u"trackheight"_s;
const auto streamModeKey = u"multistream"_s;
constexpr int maximumTrackHeight = 999;

const QStringList optionKeys{
    u"videothumbnails"_s, u"audiothumbnails"_s, u"displayallchannels"_s, u"showmarkers"_s, trackHeightKey,
    u"pauseonseek"_s, u"jumptostart"_s, u"seekonaddeffect"_s, u"rewindOnStop"_s,
    u"raisepropsclips"_s, u"raisepropscompositions"_s, u"raisepropsmixes"_s, u"raisepropstracks"_s,
    u"autoscroll"_s, u"centeredplayhead"_s, u"scrollvertically"_s,
    streamModeKey, u"multistream_checktrack"_s, u"uiDebugMode"_s,
};
}

TimelineSettings::TimelineSettings(QObject *parent)
    : QObject(parent)
    , m_minimumTrackHeight(qMax(28, qRound(QFontInfo(QFontDatabase::systemFont(QFontDatabase::SmallestReadableFont)).pixelSize() * 1.8)))
    , m_defaultTrackHeight(qBound(50, int(2.2 * m_minimumTrackHeight + 6), maximumTrackHeight))
    , m_saved(loadValues())
    , m_draft(m_saved)
{
}

QVariantMap TimelineSettings::loadValues(bool defaults) const
{
    auto *settings = WunjoSettings::self();
    QVariantMap values;
    for (const auto &key : optionKeys) {
        const auto *item = settings->findItem(key);
        values.insert(key, defaults && !item->isImmutable() ? item->getDefault() : item->property());
    }
    if (defaults && editable(trackHeightKey) && values.value(trackHeightKey).toInt() == 0) {
        values[trackHeightKey] = m_defaultTrackHeight;
    }
    return values;
}

QVariantMap TimelineSettings::values() const
{
    return m_draft;
}

bool TimelineSettings::editable(const QString &key) const
{
    const auto *item = WunjoSettings::self()->findItem(key);
    return item && !item->isImmutable();
}

void TimelineSettings::setValue(const QString &key, const QVariant &value)
{
    auto option = m_draft.find(key);
    if (option == m_draft.end() || !editable(key)) {
        return;
    }
    QVariant candidate = value;
    if (!candidate.convert(option->metaType())) {
        return;
    }
    if (key == trackHeightKey) {
        candidate = qBound(0, candidate.toInt(), maximumTrackHeight);
    } else if (key == streamModeKey && (candidate.toInt() < 0 || candidate.toInt() > 2)) {
        return;
    }
    if (*option != candidate) {
        *option = candidate;
        Q_EMIT changed();
    }
}

bool TimelineSettings::hasChanges() const
{
    return m_saved != m_draft;
}

bool TimelineSettings::isDefault() const
{
    return m_draft == loadValues(true);
}

void TimelineSettings::reset(bool defaults)
{
    m_saved = loadValues();
    m_draft = defaults ? loadValues(true) : m_saved;
    Q_EMIT changed();
}

void TimelineSettings::apply()
{
    if (!hasChanges()) {
        if (m_saved != loadValues()) {
            reset();
        }
        return;
    }
    auto *settings = WunjoSettings::self();
    const auto originalHeight = WunjoSettings::trackheight();
    const auto originalAutoscroll = WunjoSettings::autoscroll();
    const auto originalCenteredPlayhead = WunjoSettings::centeredplayhead();
    for (auto option = m_draft.cbegin(); option != m_draft.cend(); ++option) {
        if (*option == m_saved.value(option.key())) {
            continue;
        }
        if (option.key() == trackHeightKey) {
            const auto height = option->toInt();
            WunjoSettings::setTrackheight(height ? qMin(maximumTrackHeight, qMax(height, m_minimumTrackHeight)) : m_defaultTrackHeight);
        } else {
            settings->setProperty(option.key().toLatin1().constData(), *option);
        }
    }
    settings->save();
    reset();
    if (originalHeight != WunjoSettings::trackheight()) {
        Q_EMIT trackHeightChanged();
    }
    if (originalAutoscroll != WunjoSettings::autoscroll()) {
        Q_EMIT pCore->autoScrollChanged();
    }
    if (originalCenteredPlayhead != WunjoSettings::centeredplayhead()) {
        Q_EMIT pCore->centeredPlayheadChanged();
    }
}
