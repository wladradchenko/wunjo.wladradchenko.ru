// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "miscsettings.h"

#include "core.h"
#include "doc/wunjodoc.h"
#include "mainwindow.h"
#include "project/projectmanager.h"
#include "timeline2/view/timelinecontroller.h"
#include "timeline2/view/timelinewidget.h"
#include "wunjosettings.h"

#include <QRegularExpression>
#include <QStandardPaths>
#include <kddockwidgets/Config.h>
#include <kddockwidgets/LayoutSaver.h>

using namespace Qt::StringLiterals;

namespace
{
const QStringList optionKeys{
    u"openlastproject"_s, u"crashrecovery"_s, u"autosave_time"_s, u"autosave_ops"_s,
    u"checkfirstprojectclip"_s, u"keep_original_frame_size"_s, u"automultistreams"_s, u"autoimagesequence"_s,
    u"use_exiftool"_s, u"use_magicLantern"_s, u"ignoresubdirstructure"_s, u"disable_effect_parameters"_s, u"exportframe_usingsourceres"_s,
    u"enableBuiltInEffects"_s, u"tabposition"_s, u"preferredcomposite"_s,
    u"color_duration"_s, u"title_duration"_s, u"image_duration"_s, u"sequence_duration"_s,
    u"transition_duration"_s, u"mix_duration"_s, u"fade_duration"_s, u"subtitle_duration"_s,
};

const QRegularExpression durationPattern(u"^\\d{2}:\\d{2}:\\d{2}[:;,]\\d{2,3}$"_s);
}

MiscSettings::MiscSettings(QObject *parent)
    : QObject(parent)
    , m_durationMask(pCore->timecode().mask())
    , m_compositingModes(WunjoSettings::compositingList())
    , m_exifToolAvailable(!QStandardPaths::findExecutable(u"exiftool"_s).isEmpty())
    , m_saved(loadValues(false))
    , m_draft(m_saved)
{
}

QVariantMap MiscSettings::values() const
{
    return m_draft;
}

QString MiscSettings::durationMask() const
{
    return m_durationMask;
}

QStringList MiscSettings::compositingModes() const
{
    return m_compositingModes;
}

bool MiscSettings::exifToolAvailable() const
{
    return m_exifToolAvailable;
}

QVariantMap MiscSettings::loadValues(bool defaults) const
{
    auto *settings = WunjoSettings::self();
    QVariantMap values;
    for (const auto &key : optionKeys) {
        const auto *item = settings->findItem(key);
        values.insert(key, defaults && !item->isImmutable() ? item->getDefault() : item->property());
    }
    // Older configurations can store the translated name of the automatic mode.
    if (!m_compositingModes.contains(values.value(u"preferredcomposite"_s).toString())) {
        values[u"preferredcomposite"_s] = QString();
    }
    return values;
}

bool MiscSettings::editable(const QString &key) const
{
    return m_draft.contains(key) && (key != u"use_exiftool" || m_exifToolAvailable) && !WunjoSettings::self()->findItem(key)->isImmutable();
}

void MiscSettings::setValue(const QString &key, const QVariant &value)
{
    if (!editable(key)) {
        return;
    }
    auto option = m_draft.find(key);
    QVariant candidate = value;
    if (!candidate.convert(option->metaType()) || *option == candidate) {
        return;
    }
    if (key.endsWith(u"_duration") && !durationPattern.match(candidate.toString()).hasMatch()) {
        return;
    }
    *option = candidate;
    Q_EMIT changed();
}

QString MiscSettings::formatDuration(const QString &value) const
{
    if (!durationPattern.match(value).hasMatch()) {
        return value;
    }
    return value.left(8) + m_durationMask.at(8) + value.mid(9).rightJustified(m_durationMask.size() - 9, u'0');
}

bool MiscSettings::hasChanges() const
{
    return m_draft != m_saved;
}

bool MiscSettings::isDefault() const
{
    return m_draft == loadValues(true);
}

void MiscSettings::reset(bool defaults)
{
    m_saved = loadValues(false);
    m_draft = defaults ? loadValues(true) : m_saved;
    Q_EMIT changed();
}

void MiscSettings::apply()
{
    if (!hasChanges()) {
        return;
    }
    auto *settings = WunjoSettings::self();
    const auto previous = m_saved;
    for (auto option = m_draft.cbegin(); option != m_draft.cend(); ++option) {
        if (*option != previous.value(option.key())) {
            settings->setProperty(option.key().toLatin1().constData(), *option);
        }
    }
    settings->save();
    m_saved = loadValues(false);
    m_draft = m_saved;

    if (previous.value(u"enableBuiltInEffects"_s) != m_saved.value(u"enableBuiltInEffects"_s)) {
        pCore->window()->reloadAssetPanel();
    }
    if (previous.value(u"autosave_time"_s) != m_saved.value(u"autosave_time"_s)) {
        pCore->projectManager()->updateAutoSaveTimer();
    }
    if (previous.value(u"tabposition"_s) != m_saved.value(u"tabposition"_s)) {
        KDDockWidgets::LayoutSaver layout(KDDockWidgets::RestoreOption_AbsoluteFloatingDockWindows);
        const auto savedLayout = layout.serializeLayout();
        KDDockWidgets::Config::self().setTabsAtBottom(WunjoSettings::tabposition() == 1);
        layout.restoreLayout(savedLayout);
    }
    if (previous.value(u"preferredcomposite"_s) != m_saved.value(u"preferredcomposite"_s)) {
        updateCompositing();
    }
    Q_EMIT changed();
}

void MiscSettings::updateCompositing() const
{
    auto *document = pCore->currentDoc();
    auto *timeline = pCore->window()->getCurrentTimeline();
    if (!document || !timeline) {
        return;
    }
    const bool enabled = document->getSequenceProperty(timeline->getUuid(), u"compositing"_s).toInt() != 0;
    timeline->controller()->switchCompositing(enabled);
    document->setModified();
}
