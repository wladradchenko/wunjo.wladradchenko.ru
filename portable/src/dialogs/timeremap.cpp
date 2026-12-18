/*
    SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "timeremap.h"
#include <QEvent>

#include "bin/projectclip.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "doc/kthumb.h"
#include "wunjosettings.h"
#include "macros.hpp"
#include "mainwindow.h"
#include "monitor/monitor.h"
#include "project/projectmanager.h"
#include "timeline2/model/clipmodel.hpp"
#include "timeline2/model/groupsmodel.hpp"
#include "timeline2/view/timelinecontroller.h"
#include "project/dialogs/clipduration.h"
#include <KLocalizedString>
#include <QQuickItem>
#include <QScopedValueRollback>

RemapCurve::RemapCurve(QObject *parent)
    : QObject(parent)
{
    timer.setInterval(500);
    timer.setSingleShot(true);
    connect(&timer, &QTimer::timeout, this, &RemapCurve::reloadProducer);
}

void RemapCurve::reset(std::shared_ptr<Mlt::Producer> service, int start, int duration, int sourceLength)
{
    if (timer.isActive()) {
        timer.stop();
        reloadProducer();
    }
    m_clip.reset();
    m_service = std::move(service);
    m_sourceDuration = sourceLength;
    m_duration = duration;
    m_inFrame = start;
    m_points.clear();
    m_selected = -1;
    m_source = 0;
    m_output = m_service ? 0 : -1;
    Q_EMIT changed();
}

void RemapCurve::setBinClipDuration(const std::shared_ptr<ProjectClip> &clip, int start, int duration)
{
    reset(clip->originalProducer(), start, duration, clip->getFramePlaytime());
    m_clip = clip;
}

void RemapCurve::loadKeyframes(const QString &mapData)
{
    if (!m_service) {
        return;
    }
    m_points.clear();
    const auto entries = mapData.split(QLatin1Char(';'), Qt::SkipEmptyParts);
    for (auto it = entries.cbegin(); it != entries.cend(); ++it) {
        const auto &entry = *it;
        const int separator = entry.indexOf(QLatin1Char('='));
        if (separator < 1) {
            continue;
        }
        int output = m_service->time_to_frames(entry.left(separator).toUtf8().constData());
        // MLT stores the end boundary one frame after the last visible output frame.
        if (it + 1 == entries.cend()) {
            --output;
        }
        m_points.insert(output, GenTime(entry.mid(separator + 1).toDouble()).frames(pCore->getCurrentFps()));
    }
    if (m_points.isEmpty()) {
        if (m_inFrame > 0) {
            m_points.insert(0, 0);
        }
        const int last = m_inFrame + qMax(0, m_duration - 1);
        m_points.insert(m_inFrame, m_inFrame);
        m_points.insert(last, last);
        Q_EMIT initializeMap();
    }
    if (!m_points.contains(m_selected)) {
        m_selected = m_points.contains(m_inFrame) ? m_inFrame : m_points.firstKey();
    }
    Q_EMIT changed();
}

QString RemapCurve::serialize(const QMap<int, int> &points) const
{
    QStringList data;
    Mlt::Properties props;
    props.set("_profile", pCore->getProjectProfile().get_profile(), 0);
    for (auto it = points.cbegin(); it != points.cend(); ++it) {
        const int frame = it.key() + (it.key() == points.lastKey() ? 1 : 0);
        data.append(QStringLiteral("%1=%2").arg(props.frames_to_time(frame, mlt_time_clock)).arg(GenTime(it.value(), pCore->getCurrentFps()).seconds()));
    }
    return data.join(QLatin1Char(';'));
}

int RemapCurve::interpolate(int output) const
{
    auto right = m_points.lowerBound(output);
    if (right == m_points.end()) {
        return m_points.last();
    }
    if (right == m_points.begin() || right.key() == output) {
        return right.value();
    }
    const auto left = std::prev(right);
    const double fraction = double(output - left.key()) / (right.key() - left.key());
    return left.value() + qRound(fraction * (right.value() - left.value()));
}

void RemapCurve::slotSetPosition(int pos)
{
    m_source = pos - m_inFrame;
    Q_EMIT cursorChanged(m_source, m_output);
}

void RemapCurve::slotSetBottomPosition(int pos)
{
    m_output = pos < 0 || m_points.isEmpty() || pos + m_inFrame > m_points.lastKey() ? -1 : pos;
    Q_EMIT cursorChanged(m_source, m_output);
}

void RemapCurve::seek(bool source, int frame)
{
    if (m_points.isEmpty()) {
        return;
    }
    if (source) {
        slotSetPosition(qBound(0, frame + m_inFrame, qMax(0, m_sourceDuration - 1)));
    } else {
        slotSetBottomPosition(qBound(0, frame, qMax(0, m_points.lastKey() - m_inFrame)));
        slotSetPosition(interpolate(m_output + m_inFrame));
    }
    Q_EMIT seekToPos(m_source + m_inFrame, source ? -1 : m_output);
}

void RemapCurve::selectPoint(int index)
{
    if (index < 0 || index >= m_points.size()) {
        return;
    }
    m_selected = std::next(m_points.cbegin(), index).key();
    seek(false, m_selected - m_inFrame);
    Q_EMIT changed();
}

void RemapCurve::stepPoint(bool next)
{
    const int pos = m_inFrame + m_output;
    auto it = next ? m_points.upperBound(pos) : m_points.lowerBound(pos);
    if (!next && it != m_points.begin()) {
        --it;
    }
    if (it != m_points.end()) {
        m_selected = it.key();
        seek(false, m_selected - m_inFrame);
        Q_EMIT changed();
    }
}

void RemapCurve::commit(const QMap<int, int> &next, int selected)
{
    if (next == m_points || next.isEmpty()) {
        return;
    }
    const auto previous = m_points;
    m_selected = selected;
    m_points = next;
    Q_EMIT edited(next, previous);
    if (m_points.contains(m_selected)) {
        seek(false, m_selected - m_inFrame);
    }
    Q_EMIT changed();
}

void RemapCurve::togglePoint()
{
    if (m_output < 0 || m_points.isEmpty()) {
        return;
    }
    const int frame = m_inFrame + m_output;
    auto next = m_points;
    if (next.contains(frame)) {
        if (frame == next.firstKey() || frame == next.lastKey()) {
            return;
        }
        next.remove(frame);
        commit(next, -1);
    } else {
        next.insert(frame, interpolate(frame));
        commit(next, frame);
    }
}

void RemapCurve::movePoint(int index, bool source, int frame, const QVariantList &selection)
{
    if (index < 0 || index >= m_points.size() || frame < 0) {
        return;
    }
    const auto current = std::next(m_points.cbegin(), index);
    const qint64 delta = qint64(frame) + m_inFrame - (source ? current.value() : current.key());
    QSet<int> selected{index};
    for (const auto &entry : selection) {
        selected.insert(entry.toInt());
    }
    QMap<int, int> next;
    int i = 0;
    for (auto it = m_points.cbegin(); it != m_points.cend(); ++it, ++i) {
        const bool move = selected.contains(i) || (m_preserve && i > index);
        const qint64 key = it.key() + (move && !source ? delta : 0);
        const qint64 value = it.value() + (move && source ? delta : 0);
        if (key < 0 || key >= INT_MAX || (!next.isEmpty() && key <= next.lastKey()) ||
            (move && source && (value < 0 || (m_sourceDuration > 0 && value >= m_sourceDuration)))) {
            return;
        }
        next.insert(int(key), int(value));
    }
    commit(next, source ? current.key() : frame + m_inFrame);
}

void RemapCurve::changeSpeed(bool before, double speed)
{
    auto left = m_points.constFind(m_selected);
    if (left == m_points.cend() || (before && left == m_points.cbegin()) || !std::isfinite(speed)) {
        return;
    }
    if (before) {
        --left;
    }
    auto right = std::next(left);
    if (right == m_points.cend()) {
        return;
    }
    const int length = right.key() - left.key();
    const int diff = right.value() - left.value();
    const int index = int(std::distance(m_points.cbegin(), right));
    const bool changeSource = speed * diff <= 0;
    const double change = changeSource ? speed * length / 100. : diff * 100. / speed;
    const double frame = (changeSource ? left.value() : left.key()) + change - m_inFrame;
    if (frame < 0 || frame > INT_MAX - m_inFrame) {
        return;
    }
    const int keep = m_selected;
    movePoint(index, changeSource, qRound(frame), {});
    if (!before && m_points.contains(keep)) {
        m_selected = keep;
        seek(false, keep - m_inFrame);
        Q_EMIT changed();
    }
}

void RemapCurve::reloadProducer()
{
    if (!m_clip || !m_clip->clipUrl().endsWith(QLatin1String(".mlt"))) {
        return;
    }
    QReadLocker lock(&pCore->xmlMutex);
    Mlt::Consumer c(pCore->getProjectProfile(), "xml", m_clip->clipUrl().toUtf8().constData());
    QScopedPointer<Mlt::Service> serv(m_clip->originalProducer()->producer());
    if (serv == nullptr) {
        return;
    }
    Mlt::Multitrack s2(*serv.data());
    Mlt::Tractor s(pCore->getProjectProfile());
    s.set_track(*s2.track(0), 0);
    int ignore = s.get_int("ignore_points");
    if (ignore) {
        s.set("ignore_points", 0);
    }
    c.connect(s);
    c.set("time_format", "frames");
    c.set("no_meta", 1);
    c.set("no_root", 1);
    // c.set("no_profile", 1);
    c.set("root", "/");
    c.set("store", "wunjo");
    c.run();
    if (ignore) {
        s.set("ignore_points", ignore);
    }
}

TimeRemap::TimeRemap(QObject *parent)
    : QuickPanel(Core::sharedQmlEngine(), parent)
    , m_view(new RemapCurve(this))
{
    refreshFormat();
    setInitialProperties({{"backend", QVariant::fromValue(m_format)}, {"curve", QVariant::fromValue(m_view)}, {"points", QVariantList{}}, {"lastFrame", 1}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("TimeRemapPanel"));
    auto *panel = rootObject();
    connect(panel, SIGNAL(seek(bool,int)), m_view, SLOT(seek(bool,int)));
    connect(panel, SIGNAL(selectPoint(int)), m_view, SLOT(selectPoint(int)));
    connect(panel, SIGNAL(togglePoint()), m_view, SLOT(togglePoint()));
    connect(panel, SIGNAL(stepPoint(bool)), m_view, SLOT(stepPoint(bool)));
    connect(panel, SIGNAL(changeSpeed(bool,double)), m_view, SLOT(changeSpeed(bool,double)));
    connect(panel, SIGNAL(optionsEdited(bool,bool,bool)), this, SLOT(editOptions(bool,bool,bool)));
    connect(panel, SIGNAL(removeEffect()), this, SLOT(removeEffect()));
    connect(panel, SIGNAL(transcode()), this, SLOT(transcode()));
    connect(pCore.get(), &Core::updateProjectTimecode, this, &TimeRemap::refreshFormat);
    connect(m_view, &RemapCurve::changed, this, &TimeRemap::displayCurve);
    connect(m_view, &RemapCurve::initializeMap, this, &TimeRemap::updateKeyframes);
    connect(m_view, &RemapCurve::edited, this, &TimeRemap::updateKeyframesWithUndo);
    connect(m_view, &RemapCurve::cursorChanged, this, [panel](int source, int output) {
        panel->setProperty("sourceCursor", source);
        panel->setProperty("outputCursor", output);
    });
}

void TimeRemap::refreshFormat()
{
    auto *format = new ClipDuration(pCore->timecode(), WunjoSettings::frametimecode());
    format->setParent(this);
    if (rootObject()) {
        rootObject()->setProperty("backend", QVariant::fromValue(format));
    }
    delete m_format;
    m_format = format;
}

void TimeRemap::displayCurve()
{
    QVariantList points;
    int selected = -1;
    int last = 1;
    const auto &map = m_view->m_points;
    const int start = m_view->m_inFrame;
    for (auto it = map.cbegin(); it != map.cend(); ++it) {
        if (it.key() == m_view->m_selected) {
            selected = points.size();
        }
        last = qMax(last, qMax(it.key(), it.value()) - start);
        points.append(QVariantMap{{"source", it.value() - start}, {"output", it.key() - start}});
    }
    auto *panel = rootObject();
    panel->setProperty("lastFrame", last);
    panel->setProperty("sourceLimit", qMax(0, m_view->m_sourceDuration - start - 1));
    panel->setProperty("points", points);
    panel->setProperty("selected", selected);
    panel->setProperty("sourceCursor", m_view->m_source);
    panel->setProperty("outputCursor", m_view->m_output);
    panel->setProperty("canRemove", m_cid >= 0);
}

void TimeRemap::removeEffect()
{
    if (m_cid >= 0) {
        const auto model = pCore->currentDoc()->getTimeline(m_uuid);
        model->requestClipTimeRemap(m_cid, false);
        selectedClip(-1, QUuid());
    }
}

void TimeRemap::transcode()
{
    QMetaObject::invokeMethod(pCore->bin(), "requestTranscoding", Qt::QueuedConnection, Q_ARG(QString, m_binId),
                              Q_ARG(TranscodeSeek::TranscodeInfo, TranscodeSeek::TranscodeInfo()), Q_ARG(bool, false), Q_ARG(QString, QString()),
                              Q_ARG(QString, QString()));
}

void TimeRemap::showOptions(bool pitch, bool blend)
{
    rootObject()->setProperty("pitch", pitch);
    rootObject()->setProperty("blending", blend);
}

void TimeRemap::editOptions(bool pitch, bool blend, bool preserve)
{
    m_view->m_preserve = preserve;
    rootObject()->setProperty("preserve", preserve);
    if (rootObject()->property("pitch").toBool() != pitch || rootObject()->property("blending").toBool() != blend) {
        showOptions(pitch, blend);
        updateKeyframesWithUndo({}, {});
    }
}

const QString &TimeRemap::currentClip() const
{
    return m_binId;
}

void TimeRemap::checkClipUpdate(const QModelIndex &topLeft, const QModelIndex &, const QVector<int> &roles)
{
    if (m_isUpdatingKeyframes || !m_remapLink || m_cid != int(topLeft.internalId()) || !roles.contains(TimelineModel::FinalMoveRole)) {
        return;
    }
    const ObjectId oid(WunjoObjectType::TimelineClip, m_cid, m_uuid);
    m_view->m_startPos = pCore->getItemPosition(oid);
    const auto model = pCore->currentDoc()->getTimeline(m_uuid);
    const auto map = model->getClipPtr(m_cid)->getRemapValues().value(QStringLiteral("time_map"));
    const int start = pCore->getItemIn(oid);
    if (map == m_view->getKeyframesData() && start == m_view->m_inFrame) {
        return;
    }
    m_lastLength = pCore->getItemDuration(oid);
    m_view->m_duration = m_lastLength;
    m_view->m_inFrame = start;
    m_remapLink->set("time_map", map.toUtf8().constData());
    m_view->loadKeyframes(map);
}

static std::shared_ptr<Mlt::Link> remapLink(Mlt::Producer producer)
{
    if (producer.type() != mlt_service_chain_type) {
        return {};
    }
    Mlt::Chain chain(producer);
    for (int i = 0; i < chain.link_count(); ++i) {
        std::shared_ptr<Mlt::Link> link(chain.link(i));
        if (link && link->is_valid() && link->get("mlt_service") == QLatin1String("timeremap")) {
            if (!link->property_exists("time_map") && link->property_exists("map")) {
                link->set("time_map", link->get("map"));
            }
            return link;
        }
    }
    return {};
}

void TimeRemap::selectedClip(int cid, const QUuid uuid)
{
    QObject::disconnect(m_seekConnection1);
    QObject::disconnect(m_seekConnection2);
    QObject::disconnect(m_modelConnection);
    auto *source = pCore->getMonitor(Wunjo::ClipMonitor);
    auto *output = pCore->getMonitor(Wunjo::ProjectMonitor);
    disconnect(source, &Monitor::seekRemap, m_view, &RemapCurve::slotSetPosition);
    disconnect(output, &Monitor::seekPosition, this, &TimeRemap::monitorSeek);
    m_cid = cid;
    m_uuid = uuid;
    m_binId.clear();
    m_splitId = -1;
    m_remapLink.reset();
    m_splitRemap.reset();
    m_view->reset(nullptr, 0, 0, 0);
    rootObject()->setProperty("needsTranscode", false);
    if (cid < 0 || uuid.isNull()) {
        return;
    }
    auto model = pCore->currentDoc()->getTimeline(uuid);
    if (!model || !model->isClip(cid)) {
        return;
    }
    m_binId = model->getClipBinId(cid);
    auto prod = model->getClipProducer(cid);
    if (prod->parent().get_int("meta.media.has_b_frames") > 0) {
        rootObject()->setProperty("needsTranscode", true);
        return;
    }
    m_splitId = model->m_groups->getSplitPartner(cid);
    const ObjectId oid(WunjoObjectType::TimelineClip, cid, uuid);
    m_lastLength = pCore->getItemDuration(oid);
    m_view->m_startPos = pCore->getItemPosition(oid);
    model->requestClipTimeRemap(cid);
    prod = model->getClipProducer(cid);
    m_remapLink = remapLink(prod->parent());
    if (!m_remapLink) {
        return;
    }
    if (m_splitId >= 0) {
        m_splitRemap = remapLink(model->getClipProducer(m_splitId)->parent());
    }
    m_view->reset(prod, prod->get_in(), m_lastLength, prod->parent().get_length());
    const QString map = QString::fromUtf8(m_remapLink->get("time_map"));
    if (map.isEmpty()) {
        m_remapLink->set("image_mode", "nearest");
        if (model->clipIsAudio(cid)) {
            m_remapLink->set("pitch", 1);
        }
    }
    m_view->loadKeyframes(map);
    showOptions(m_remapLink->get_int("pitch") || (m_splitRemap && m_splitRemap->get_int("pitch")),
                m_remapLink->get("image_mode") != QLatin1String("nearest"));
    m_modelConnection = connect(model.get(), &TimelineItemModel::dataChanged, this, &TimeRemap::checkClipUpdate);
    connect(source, &Monitor::seekRemap, m_view, &RemapCurve::slotSetPosition, Qt::UniqueConnection);
    if (!m_binId.isEmpty() && pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId() == m_binId) {
        connect(pCore->getMonitor(Wunjo::ClipMonitor), &Monitor::seekPosition, pCore->getMonitor(Wunjo::ClipMonitor), &Monitor::seekRemap,
                Qt::UniqueConnection);
    }
    m_seekConnection1 = connect(m_view, &RemapCurve::seekToPos, this, [this](int topPos, int bottomPos) {
        if (topPos > -1) {
            if (pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId() != m_binId) {
                int min = pCore->getItemIn(ObjectId(WunjoObjectType::TimelineClip, m_cid, m_uuid));
                int lastLength = pCore->getItemDuration(ObjectId(WunjoObjectType::TimelineClip, m_cid, m_uuid));
                int max = min + lastLength;
                pCore->selectBinClip(m_binId, true, min, {min, max});
            }
            pCore->getMonitor(Wunjo::ClipMonitor)->requestSeekIfVisible(topPos);
        }
        if (bottomPos > -1) {
            pCore->getMonitor(Wunjo::ProjectMonitor)->requestSeek(bottomPos + m_view->m_startPos);
        }
    });
    connect(pCore->getMonitor(Wunjo::ProjectMonitor), &Monitor::seekPosition, this, &TimeRemap::monitorSeek, Qt::UniqueConnection);
}

void TimeRemap::monitorSeek(int pos)
{
    m_view->slotSetBottomPosition(pos - m_view->m_startPos);
}

void TimeRemap::setClip(std::shared_ptr<ProjectClip> clip, int in, int out)
{
    if (m_cid >= 0 && !clip) {
        return;
    }
    selectedClip(-1, {});
    if (!clip || !clip->statusReady() || clip->clipType() != ClipType::Playlist) {
        return;
    }
    const int start = qMax(0, in);
    const int end = out == -1 ? clip->getFramePlaytime() : out;
    std::unique_ptr<Mlt::Service> service(clip->originalProducer()->producer());
    if (!service || service->type() != mlt_service_multitrack_type) {
        return;
    }
    Mlt::Multitrack multi(*service);
    for (int i = 0; i < multi.count() && !m_remapLink; ++i) {
        std::unique_ptr<Mlt::Producer> track(multi.track(i));
        if (track->type() == mlt_service_playlist_type) {
            Mlt::Playlist playlist(*track);
            if (playlist.count() == 1) {
                std::unique_ptr<Mlt::Producer> entry(playlist.get_clip(0));
                m_remapLink = remapLink(entry->parent());
            }
        } else {
            m_remapLink = remapLink(*track);
        }
    }
    if (!m_remapLink) {
        return;
    }
    m_view->setBinClipDuration(clip, start, end - start);
    m_view->m_startPos = 0;
    m_view->loadKeyframes(QString::fromUtf8(m_remapLink->get("time_map")));
    showOptions(m_remapLink->get_int("pitch"), m_remapLink->get("image_mode") != QLatin1String("nearest"));
    auto *source = pCore->getMonitor(Wunjo::ClipMonitor);
    m_seekConnection1 = connect(m_view, &RemapCurve::seekToPos, source, &Monitor::requestSeek);
    m_seekConnection2 = connect(source, &Monitor::seekPosition, m_view, &RemapCurve::slotSetPosition);
}

void TimeRemap::updateKeyframes()
{
    const QByteArray map = m_view->getKeyframesData().toUtf8();
    m_remapLink->set("time_map", map.constData());
    if (m_splitRemap) {
        m_splitRemap->set("time_map", map.constData());
    }
    if (m_cid < 0) {
        m_view->timer.start();
    }
}

void TimeRemap::updateKeyframesWithUndo(const QMap<int, int> &updated, const QMap<int, int> &previous)
{
    if (!m_remapLink) {
        return;
    }
    const bool pitch = rootObject()->property("pitch").toBool();
    const bool blend = rootObject()->property("blending").toBool();
    if (m_cid < 0) {
        m_remapLink->set("pitch", int(pitch));
        m_remapLink->set("image_mode", blend ? "blend" : "nearest");
        updateKeyframes();
        return;
    }
    const auto model = pCore->currentDoc()->getTimeline(m_uuid);
    const bool audio = model->clipIsAudio(m_cid);
    const bool splitAudio = m_splitRemap && model->clipIsAudio(m_splitId);
    Fun undo = [] { return true; };
    Fun redo = [] { return true; };
    QScopedValueRollback<bool> guard(m_isUpdatingKeyframes, true);
    if (!updated.isEmpty()) {
        int length = updated.lastKey() - m_view->m_inFrame + 1;
        if (length != model->getItemPlaytime(m_cid)) {
            if (!model->requestItemResize(m_cid, length, true, true, undo, redo) ||
                (m_splitId >= 0 && !model->requestItemResize(m_splitId, length, true, true, undo, redo))) {
                undo();
                m_view->loadKeyframes(m_view->serialize(previous));
                return;
            }
        }
    }
    const auto apply = [this, link = m_remapLink, split = m_splitRemap, audio, splitAudio, cid = m_cid, uuid = m_uuid](const QString &map, bool mainPitch, bool splitPitch, bool blending) {
        auto write = [&](Mlt::Link &target, bool isAudio, bool compensate) {
            if (!map.isEmpty()) {
                target.set("time_map", map.toUtf8().constData());
            }
            if (isAudio) {
                target.set("pitch", int(compensate));
            }
            target.set("image_mode", blending ? "blend" : "nearest");
        };
        write(*link, audio, mainPitch);
        if (split) {
            write(*split, splitAudio, splitPitch);
        }
        if (m_cid == cid && m_uuid == uuid && m_remapLink) {
            showOptions(mainPitch || splitPitch, blending);
            if (!map.isEmpty()) {
                m_view->loadKeyframes(map);
            }
        }
        return true;
    };
    Fun revert = [apply, map = m_view->serialize(previous), oldPitch = m_remapLink->get_int("pitch"),
                  oldSplitPitch = m_splitRemap && m_splitRemap->get_int("pitch"), oldBlend = m_remapLink->get("image_mode") != QLatin1String("nearest")] {
        return apply(map, oldPitch, oldSplitPitch, oldBlend);
    };
    Fun change = [apply, map = m_view->serialize(updated), pitch, blend] { return apply(map, pitch, pitch, blend); };
    change();
    UPDATE_UNDO_REDO_NOLOCK(change, revert, undo, redo);
    pCore->pushUndo(undo, redo, i18n("Edit Timeremap keyframes"));
}

bool TimeRemap::isInRange() const
{
    return m_cid >= 0 && m_view->isInRange();
}
