// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "colorssettings.h"
#include "project/dialogs/guidecategories.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "mainwindow.h"
#include "timeline2/view/timelinecontroller.h"
#include "timeline2/view/timelinewidget.h"

using namespace Qt::StringLiterals;

namespace
{
const QMap<QString, ClipType::ProducerType> clipTypes{
    {u"videoColor"_s, ClipType::Video}, {u"audioColor"_s, ClipType::Audio}, {u"titleColor"_s, ClipType::Text},
    {u"imageColor"_s, ClipType::Image}, {u"slideshowColor"_s, ClipType::SlideShow},
};
const auto guides = u"guidesCategories"_s;

TimelineController *controller()
{
    auto *timeline = pCore->window()->getCurrentTimeline();
    return timeline ? timeline->controller() : nullptr;
}
}

ColorsSettings::ColorsSettings(QObject *parent)
    : SettingsDraft(clipTypes.keys() + QStringList{u"thumbColor1"_s, u"thumbColor2"_s, u"overlayColor"_s, u"safeColor"_s,
                                                u"window_background"_s, u"monitorGridH"_s, u"monitorGridV"_s, guides}, parent)
    , m_markers(new GuideCategories(nullptr, editable(guides), this))
{
    if (editable(guides)) {
        m_defaults[guides] = WunjoDoc::getDefaultGuideCategories();
    }
    connect(m_markers, &GuideCategories::changed, this, [this] { setValue(guides, m_markers->entries()); });
}

QObject *ColorsSettings::markers() const
{
    return m_markers;
}

void ColorsSettings::restoreDefaults()
{
    SettingsDraft::restoreDefaults();
    m_markers->reset(m_values.value(guides).toStringList());
}

QColor ColorsSettings::clipColor(const QString &key) const
{
    const auto color = m_values.value(key).value<QColor>();
    if (color.alpha() || !clipTypes.contains(key)) {
        return color;
    }
    if (key == u"audioColor") {
        return m_values.value(u"thumbColor1"_s).value<QColor>().darker(150);
    }
    auto *timeline = controller();
    return timeline ? timeline->getDefaultClipColor(clipTypes.value(key)) : color;
}

void ColorsSettings::resetClipColors()
{
    for (auto it = clipTypes.cbegin(); it != clipTypes.cend(); ++it) {
        m_values[it.key()] = m_defaults.value(it.key());
    }
    Q_EMIT changed();
}

void ColorsSettings::apply()
{
    auto *timeline = controller();
    bool refresh = modified(u"thumbColor1"_s);
    for (auto it = clipTypes.cbegin(); it != clipTypes.cend(); ++it) {
        if (timeline && modified(it.key())) {
            const QColor fallback = it.value() == ClipType::Audio ? m_values.value(u"thumbColor1"_s).value<QColor>().darker(150)
                                                                 : timeline->getDefaultClipColor(it.value());
            if (m_values.value(it.key()).value<QColor>() == fallback) {
                m_values[it.key()] = m_defaults.value(it.key());
            }
        }
        refresh |= modified(it.key());
    }
    SettingsDraft::apply();
    if (refresh && timeline) {
        Q_EMIT timeline->colorsChanged();
    }
}
