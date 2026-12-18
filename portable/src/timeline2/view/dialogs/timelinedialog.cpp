// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "timelinedialog.h"
#include "timeline2/model/timelineitemmodel.hpp"
#include "core.h"
#include "project/dialogs/projectdialog.h"
#include "wunjosettings.h"
#include <QGuiApplication>
#include <utility>

using namespace Qt::StringLiterals;

TimelineDialog::TimelineDialog(const Timecode &timecode, QVariantMap initial, bool frames)
    : ClipDuration(timecode, frames)
    , m_initial(std::move(initial))
{
}

std::optional<QVariantMap> TimelineDialog::run(const QString &type, QVariantMap initial)
{
    TimelineDialog dialog(pCore->timecode(), std::move(initial), WunjoSettings::frametimecode());
    ProjectDialog::exec(Core::sharedQmlEngine(), QGuiApplication::focusWindow(), type, &dialog);
    return dialog.result();
}

QVariantMap TimelineDialog::tracks(const TimelineItemModel &model, int reference, bool deleting, int active)
{
    QVariantList rows;
    for (int i = model.getTracksCount() - 1; i >= 0; --i) {
        const int id = model.getTrackIndexFromPosition(i);
        const QString name = model.getTrackFullName(id);
        rows.append(QVariantMap{{u"id"_s, id}, {u"name"_s, name.isEmpty() ? QString::number(i) : name}, {u"position"_s, i},
                                {u"audio"_s, model.isAudioTrack(id)}, {u"clips"_s, deleting ? model.getTrackClipsCount(id) : 0}});
    }
    return {{u"tracks"_s, rows}, {u"reference"_s, reference}, {u"active"_s, active}, {u"deleting"_s, deleting}};
}

int TimelineDialog::insertionPosition(int position, bool audio, bool under, bool mixed)
{
    if (position < 0) {
        return audio ? 0 : -1;
    }
    // MLT reserves track zero. Mixed mode reverses the order of audio tracks.
    const bool before = audio && mixed ? !under : under;
    return before ? position : position + 1;
}

void TimelineDialog::accept(const QVariantMap &values)
{
    m_result = values;
}
