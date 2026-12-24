// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "chatwidget.h"
#include "scenementions.h"
#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "mainwindow.h"
#include "motion/motionworkspace.h"
#include "scene3d/sceneworkspace.h"
#include "timeline2/view/timelinewidget.h"
#include "utils/timecode.h"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <QDir>
#include <QJsonDocument>
#include <QProcess>
#include <QQuickItem>
#include <QQuickWindow>
#include <QStandardPaths>
#include <algorithm>

using namespace Qt::StringLiterals;

namespace {
QString rangeLabel(const QString &name, int first, int last)
{
    const auto tc = pCore->timecode();
    const auto compact = [&tc](int frame) {
        auto label = tc.getTimecodeFromFrames(frame);
        if (label.endsWith(u":00") || label.endsWith(u";00")) {
            label.chop(3);
            if (label.startsWith(u"00:")) label.remove(0, 3);
        }
        return label;
    };
    return u"%1 [%2–%3]"_s.arg(name, compact(first), compact(last + 1));
}

QJsonObject binReference(const QString &key)
{
    auto parts = key.split(u'/');
    auto id = parts.first();
    if (id.startsWith(u'A') || id.startsWith(u'V')) id.remove(0, 1);
    if (QString::number(id.toInt()) != id || (parts.size() != 1 && parts.size() != 3)) return {};
    const auto clip = pCore->projectItemModel()->getClipByBinID(id);
    if (!clip) return {};
    QJsonObject ref{{u"kind"_s, u"bin"_s}, {u"bin_id"_s, id}, {u"uuid"_s, clip->getControlUuid()}, {u"name"_s, clip->name()}};
    if (parts.size() == 3) {
        bool inOk = false, outOk = false;
        const int first = parts[1].toInt(&inOk), last = parts[2].toInt(&outOk);
        if (!inOk || !outOk || first < 0 || last < first || last >= clip->frameDuration()) return {};
        ref.insert(u"kind"_s, u"subclip"_s);
        ref.insert(u"in"_s, first);
        ref.insert(u"out"_s, last);
        ref.insert(u"name"_s, rangeLabel(clip->name(), first, last));
    }
    return ref;
}

QJsonObject timelineReference(TimelineWidget *timeline, int id)
{
    const auto model = timeline->model();
    if (!model->isClip(id) || model->getClipTrackId(id) < 0) return {};
    auto ref = binReference(model->getClipBinId(id));
    if (ref.isEmpty()) return {};
    const int first = model->getClipIn(id);
    const int last = first + model->getClipPlaytime(id) - 1;
    ref.insert(u"kind"_s, u"timeline"_s);
    ref.insert(u"sequence_id"_s, model->uuid().toString());
    ref.insert(u"clip_id"_s, id);
    ref.insert(u"track_id"_s, model->getClipTrackId(id));
    ref.insert(u"position"_s, model->getClipPosition(id));
    ref.insert(u"in"_s, first);
    ref.insert(u"out"_s, last);
    ref.insert(u"speed"_s, model->getClipSpeed(id));
    ref.insert(u"remapped"_s, model->makeClipIndexFromID(id).data(TimelineModel::TimeRemapRole).toBool());
    ref.insert(u"name"_s, rangeLabel(ref.value(u"name"_s).toString(), first, last));
    return ref;
}

bool currentMedia(const QJsonObject &ref)
{
    if (!pCore->currentDoc() || ref.value(u"fps"_s).toDouble() != pCore->getCurrentFps()) return false;
    auto *tl = pCore->window()->getCurrentTimeline();
    if (ref.contains(u"sequence_id"_s) && (!tl || !tl->model() || ref.value(u"sequence_id"_s).toString() != tl->model()->uuid().toString())) return false;
    if (ref.value(u"kind"_s).toString() == u"zone") {
        return ref.value(u"out"_s).toInt() < tl->controller()->duration();
    }
    const auto clip = pCore->projectItemModel()->getClipByBinID(ref.value(u"bin_id"_s).toString());
    if (!clip || clip->getControlUuid() != ref.value(u"uuid"_s).toString() || clip->url() != ref.value(u"resource"_s).toString()) return false;
    if (ref.contains(u"clip_id"_s)) {
        const auto now = timelineReference(tl, ref.value(u"clip_id"_s).toInt());
        for (auto key : {u"bin_id"_s, u"track_id"_s, u"position"_s, u"in"_s, u"out"_s, u"speed"_s, u"remapped"_s}) {
            if (now.value(key) != ref.value(key)) return false;
        }
    }
    return true;
}

QJsonObject failure(const QString &message)
{
    return {{u"error"_s, message}};
}
}

void MainWindow::mentionInChat(const QString &kind, const QStringList &ids)
{
    if (m_chatWidget) m_chatWidget->insertReferences(kind, ids);
}

bool MainWindow::overChatComposer(const QPointF &global) const
{
    auto *target = m_chatWidget && m_chatWidget->rootObject() ? m_chatWidget->rootObject()->findChild<QQuickItem *>(u"mentionDropTarget"_s) : nullptr;
    return target && target->isVisible() && target->window() && target->window()->isVisible() && target->contains(target->mapFromGlobal(global));
}

void ChatWidget::insertReferences(const QString &kind, const QStringList &ids)
{
    if (!m_mentions || !pCore->currentDoc()) return;
    QList<QJsonObject> refs;
    auto *tl = pCore->window()->getCurrentTimeline();
    if (kind == u"zone" && tl && tl->model()) {
        const int first = tl->controller()->zoneIn();
        const int last = qMin(tl->controller()->duration(), tl->controller()->zoneOut()) - 1;
        if (first >= 0 && last >= first) {
            refs.append(QJsonObject{{u"kind"_s, kind}, {u"sequence_id"_s, tl->model()->uuid().toString()},
                                    {u"in"_s, first}, {u"out"_s, last}, {u"name"_s, rangeLabel(i18n("Zone"), first, last)}});
        }
    } else if (kind == u"timeline" && tl && tl->model() && !ids.isEmpty()) {
        const auto model = tl->model();
        const int id = ids.first().toInt();
        auto selected = model->getCurrentSelection();
        if (!selected.count(id)) selected = {id};
        for (int cid : selected) {
            if (!model->isClip(cid)) continue;
            // One reference for the paired audio and video of the same cut.
            const int partner = model->getClipSplitPartner(cid);
            if (partner >= 0 && selected.count(partner) && model->isAudioTrack(model->getClipTrackId(cid))
                && model->getClipBinId(partner) == model->getClipBinId(cid)
                && model->getClipInOut(partner) == model->getClipInOut(cid)
                && model->getClipPosition(partner) == model->getClipPosition(cid)) continue;
            refs.append(timelineReference(tl, cid));
        }
        std::sort(refs.begin(), refs.end(), [](const QJsonObject &a, const QJsonObject &b) {
            return std::pair(a.value(u"position"_s).toInt(), a.value(u"clip_id"_s).toInt())
                < std::pair(b.value(u"position"_s).toInt(), b.value(u"clip_id"_s).toInt());
        });
    } else if (kind == u"bin") {
        for (const auto &id : ids) refs.append(binReference(id));
    } else if (kind == u"motion" && MotionWorkspace::current()) {
        for (const auto &id : ids) {
            const auto scene = MotionWorkspace::current()->request({{u"action"_s, u"files"_s}, {u"scene_id"_s, id}});
            if (scene.contains(u"name"_s)) refs.append(QJsonObject{{u"kind"_s, kind}, {u"scene_id"_s, id}, {u"name"_s, scene.value(u"name"_s).toString()}});
        }
    } else if (kind == u"scene3d" && SceneWorkspace::current()) {
        const auto scenes = SceneWorkspace::current()->sources();
        for (const auto &id : ids) {
            for (const auto &item : scenes) {
                const auto scene = item.toMap();
                if (scene.value(u"id"_s) == id) {
                    refs.append(QJsonObject{{u"kind"_s, kind}, {u"scene_id"_s, id}, {u"builtin"_s, scene.value(u"builtin"_s).toBool()},
                                            {u"name"_s, scene.value(u"name"_s).toString()}});
                    break;
                }
            }
        }
    }
    if (refs.isEmpty()) return;
    pCore->window()->activateChatInput();
    QMetaObject::invokeMethod(rootObject(), "prepareMention");
    for (auto ref : refs) {
        auto name = ref.value(u"name"_s).toString().simplified();
        if (name.isEmpty()) continue;
        ref.insert(u"name"_s, name);
        if (ref.contains(u"bin_id"_s) || kind == u"zone") {
            ref.insert(u"ref"_s, u"ref:%1"_s.arg(QUuid::createUuid().toString(QUuid::Id128)));
            ref.insert(u"fps"_s, pCore->getCurrentFps());
            if (ref.contains(u"bin_id"_s)) {
                const auto clip = pCore->projectItemModel()->getClipByBinID(ref.value(u"bin_id"_s).toString());
                if (!clip) continue;
                ref.insert(u"resource"_s, clip->url());
            }
        }
        m_mentions->insert(ref.toVariantMap());
    }
    QMetaObject::invokeMethod(rootObject(), "prepareMention", Qt::QueuedConnection);
}

bool ChatWidget::registerMentions(const QJsonArray &mentions)
{
    QHash<QString, QJsonObject> pending;
    for (const auto &value : mentions) {
        const auto ref = value.toObject();
        if (!ref.contains(u"ref"_s)) continue;
        if (!currentMedia(ref)) {
            externalMessage(2, i18n("The source or cut for %1 has changed. Mention it again.", ref.value(u"name"_s).toString()));
            return false;
        }
        pending.insert(ref.value(u"ref"_s).toString(), ref);
    }
    m_sentMedia.insert(pending);
    return true;
}

QString MainWindow::scriptMentionMedia(const QString &id, const QString &jobId)
{
    const auto result = m_chatWidget ? m_chatWidget->mentionMedia(id, jobId) : failure(i18n("Chat is unavailable."));
    return QString::fromUtf8(QJsonDocument(result).toJson(QJsonDocument::Compact));
}

// A mention is inert until an agent actually needs media. Export ranges to
// separate files so even a plugin that ignores in/out cannot read the rest.
QJsonObject ChatWidget::mentionMedia(const QString &id, const QString &jobId)
{
    const auto ref = m_sentMedia.value(id);
    if (ref.isEmpty() || !currentMedia(ref)) return failure(i18n("This mention is no longer current. Mention the item again."));
    if (!jobId.isEmpty()) {
        const auto job = m_mediaJobs.value(jobId);
        return job.value(u"ref"_s) == id ? job : failure(i18n("Unknown media preparation job."));
    }
    const auto path = ref.value(u"resource"_s).toString();
    const bool zone = ref.value(u"kind"_s).toString() == u"zone";
    const auto binId = ref.value(u"bin_id"_s).toString();
    if (!zone && (!QDir::isAbsolutePath(path) || !QFileInfo(path).isFile())) {
        return failure(i18n("This item has no local media file. Use a timeline zone for a composite."));
    }
    const auto clip = zone ? nullptr : pCore->projectItemModel()->getClipByBinID(binId);
    if (!zone && !clip) return failure(i18n("Source clip not found."));
    if (clip && (!ref.contains(u"in"_s) || clip->clipType() == ClipType::Image)) {
        return {{u"state"_s, u"done"_s}, {u"path"_s, path}, {u"bin_id"_s, binId}, {u"frames"_s, int(clip->frameDuration())}};
    }
    if (ref.value(u"remapped"_s).toBool() || ref.value(u"speed"_s).toDouble(1) != 1) {
        return failure(i18n("This clip has variable or altered speed. Mention its timeline zone to include retiming."));
    }
    const auto first = ref.value(u"in"_s).toInt();
    const auto last = ref.value(u"out"_s).toInt();
    const double fps = ref.value(u"fps"_s).toDouble();
    if (first < 0 || last < first || fps <= 0) return failure(i18n("Invalid media range."));
    // Reuse a running export on retries. Completed composites can change
    // when the user edits other tracks, so a fresh request rebuilds them.
    for (const auto &job : std::as_const(m_mediaJobs)) {
        if (job.value(u"ref"_s) == id && !job.contains(u"error"_s)
            && (job.value(u"state"_s).toString() == u"running" || (!zone && QFileInfo::exists(job.value(u"path"_s).toString())))) {
            return job;
        }
    }
    const auto key = QUuid::createUuid().toString(QUuid::Id128);
    const auto cache = QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
    if (cache.isEmpty()) return failure(i18n("Cannot create the media cache."));
    const QDir folder(cache + u"/chat-media"_s);
    if (!QDir().mkpath(folder.path())) return failure(i18n("Cannot create the media cache."));
    const bool audio = clip && clip->clipType() == ClipType::Audio;
    const auto output = folder.filePath(key + (audio ? u".wav"_s : u".mp4"_s));
    QString program, scene;
    QStringList args;
    if (zone) {
        scene = folder.filePath(key + u".mlt"_s);
        auto *timeline = pCore->window()->getCurrentTimeline();
        if (timeline->model()->sceneList(folder.path(), scene).isEmpty() || QFileInfo(scene).size() <= 0) {
            QFile::remove(scene);
            return failure(i18n("Cannot prepare the timeline for rendering."));
        }
        program = WunjoSettings::meltpath();
        args = {u"-profile"_s, pCore->getCurrentProfilePath(), u"xml:"_s + scene, u"in=%1"_s.arg(first), u"out=%1"_s.arg(last),
                u"-consumer"_s, u"avformat:"_s + output, u"vcodec=libx264"_s, u"pix_fmt=yuv420p"_s, u"crf=18"_s, u"acodec=aac"_s,
                u"real_time=-1"_s, u"terminate_on_pause=1"_s};
    } else {
        program = WunjoSettings::ffmpegpath();
        if (program.isEmpty()) program = u"ffmpeg"_s;
        auto seconds = [fps](int frames) { return QString::number(frames / fps, 'f', 9); };
        args = {u"-nostdin"_s, u"-v"_s, u"error"_s, u"-ss"_s, seconds(first), u"-i"_s, path, u"-t"_s, seconds(last - first + 1)};
        if (audio) args << u"-vn"_s << u"-c:a"_s << u"pcm_s16le"_s;
        else args << u"-map"_s << u"0:v:0"_s << u"-map"_s << u"0:a:0?"_s << u"-c:v"_s << u"libx264"_s << u"-crf"_s << u"18"_s
                  << u"-vf"_s << u"pad=ceil(iw/2)*2:ceil(ih/2)*2"_s << u"-pix_fmt"_s << u"yuv420p"_s << u"-c:a"_s << u"aac"_s;
        args << output;
    }
    QJsonObject job{{u"ref"_s, id}, {u"id"_s, key}, {u"state"_s, u"running"_s}, {u"bin_id"_s, binId}, {u"frames"_s, last - first + 1}};
    m_mediaJobs.insert(key, job);
    auto *process = new QProcess(this);
    process->setStandardOutputFile(QProcess::nullDevice());
    process->setStandardErrorFile(QProcess::nullDevice());
    auto finish = [this, key, output, process](bool ok) {
        process->deleteLater();
        if (!ok || !m_mediaJobs.contains(key) || QFileInfo(output).size() <= 0) {
            QFile::remove(output);
            if (m_mediaJobs.contains(key)) m_mediaJobs[key].insert(u"error"_s, i18n("Could not export this range. Check the source and renderer."));
            return;
        }
        auto &result = m_mediaJobs[key];
        result.insert(u"state"_s, u"done"_s);
        result.insert(u"path"_s, output);
    };
    connect(process, &QObject::destroyed, this, [scene] {
        if (!scene.isEmpty()) QFile::remove(scene);
    });
    connect(process, &QProcess::finished, this, [finish](int code, QProcess::ExitStatus status) {
        finish(code == 0 && status == QProcess::NormalExit);
    });
    connect(process, &QProcess::errorOccurred, this, [finish](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) finish(false);
    });
    process->start(program, args);
    return job;
}
