/*
    SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "markerdialog.h"

#include "bin/model/markerlistmodel.hpp"
#include "bin/projectclip.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "utils/thumbnailcache.hpp"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <QPointer>
#include <QQmlEngine>
#include <QQuickImageProvider>
#include <QUuid>
#include <QtConcurrent/QtConcurrentRun>
#include <limits>
#include <utility>

namespace {

class MarkerPreviewProvider final : public QQuickImageProvider
{
public:
    explicit MarkerPreviewProvider(const QImage &image)
        : QQuickImageProvider(QQuickImageProvider::Image)
        , m_image(image)
    {
    }

    QImage requestImage(const QString &, QSize *size, const QSize &) override
    {
        if (size) {
            *size = m_image.size();
        }
        return m_image;
    }

private:
    const QImage &m_image;
};
} // namespace

MarkerDialog::MarkerDialog(std::shared_ptr<ProjectClip> clip, const CommentedTime &marker, const QString &caption, Mode mode, QWindow *parent)
    : MarkerDialogBase(parent)
    , m_clip(std::move(clip))
    , m_marker(marker)
    , m_caption(caption)
    , m_mode(mode)
    , m_intervalFrames(qMax(1, GenTime(WunjoSettings::multipleguidesinterval()).frames(pCore->getCurrentFps())))
{
    m_previewTimer.setInterval(100);
    m_previewTimer.setSingleShot(true);
    connect(&m_previewTimer, &QTimer::timeout, this, &MarkerDialog::updatePreview);
    connect(&m_watcher, &QFutureWatcher<QImage>::finished, this, [this] {
        if (m_previewFrame == m_requestedFrame) {
            m_thumbnail = m_watcher.result();
            m_loadedFrame = m_previewFrame;
            Q_EMIT previewChanged();
        } else {
            m_previewTimer.start();
        }
    });
}

bool MarkerDialog::edit(MarkerListModel &model, const GenTime &position, QWindow *parent, bool createIfMissing, std::shared_ptr<ProjectClip> clip)
{
    bool exists;
    auto marker = model.getMarker(position, &exists);
    if (!exists) {
        if (!createIfMissing) {
            pCore->displayMessage(i18n("No marker found at current position"), InformationMessage);
            return false;
        }
        marker = CommentedTime(position, {}, WunjoSettings::default_marker_type());
    }
    MarkerDialog dialog(std::move(clip), marker, i18n("Edit Marker"), Mode::Edit, parent);
    if (!dialog.exec()) {
        return false;
    }

    const auto &result = dialog.marker();
    bool saved;
    if (exists) {
        saved = model.editMarker(position, result.time(), result.comment(), result.markerType(), result.duration());
    } else if (result.hasRange()) {
        saved = model.addRangeMarker(result.time(), result.duration(), result.comment(), result.markerType());
    } else {
        saved = model.addMarker(result.time(), result.comment(), result.markerType());
    }
    if (!saved) {
        pCore->displayMessage(i18n("Could not edit the marker. Check whether the destination already contains a marker."), ErrorMessage);
        return false;
    }
    dialog.rememberDefaultCategory();
    dialog.cacheThumbnail();
    return true;
}

bool MarkerDialog::changeCategory(MarkerListModel &model, const QList<GenTime> &positions, QWindow *parent)
{
    if (positions.isEmpty()) {
        return false;
    }
    bool exists;
    const auto marker = model.getMarker(positions.first(), &exists);
    if (!exists) {
        pCore->displayMessage(i18n("No marker found at current position"), InformationMessage);
        return false;
    }
    MarkerDialog dialog(nullptr, marker, i18n("Edit Markers Category"), Mode::Category, parent);
    return dialog.exec() && model.setMarkerCategory(positions, dialog.marker().markerType());
}

bool MarkerDialog::add(MarkerListModel &model, const GenTime &position, QWindow *parent, std::shared_ptr<ProjectClip> clip)
{
    bool exists;
    auto marker = model.getMarker(position, &exists);
    if (!exists) {
        marker = CommentedTime(position, {}, WunjoSettings::default_marker_type());
    }
    MarkerDialog dialog(std::move(clip), marker, i18n("Add Markers"), Mode::Add, parent);
    if (!dialog.exec()) {
        return false;
    }
    if (!model.addRepeatedMarkers(dialog.marker(), dialog.m_occurrences, dialog.m_intervalFrames, dialog.maximumFrame())) {
        pCore->displayMessage(i18n("The markers do not fit at the selected position and interval."), ErrorMessage);
        return false;
    }
    WunjoSettings::setMultipleguidesinterval(GenTime(dialog.m_intervalFrames, pCore->getCurrentFps()).seconds());
    dialog.rememberDefaultCategory();
    dialog.cacheThumbnail();
    return true;
}

MarkerDialog::~MarkerDialog()
{
    m_watcher.waitForFinished();
}

bool MarkerDialog::exec()
{
    const QPointer<WunjoDoc> project(pCore->currentDoc());
    const auto clipType = m_clip ? m_clip->clipType() : ClipType::Unknown;
    const bool showPreview = m_clip && clipType != ClipType::Audio && clipType != ClipType::Unknown && clipType != ClipType::Virtual;
    if (showPreview) {
        m_providerId = QStringLiteral("marker-editor-") + QUuid::createUuid().toString(QUuid::WithoutBraces);
        Core::sharedQmlEngine()->addImageProvider(m_providerId, new MarkerPreviewProvider(m_thumbnail));
    }

    const double fps = pCore->getCurrentFps();
    const int markerEnd = m_marker.endTime().frames(fps);
    const int maximum = maximumFrame();
    const int start = qBound(0, m_marker.time().frames(fps), maximum);
    const int end = qBound(start, markerEnd, maximum);
    int timelineOffset = 0;
    if (!m_clip && project) {
        timelineOffset = pCore->currentTimelineOffset();
    } else if (clipType == ClipType::Timeline) {
        timelineOffset = m_clip->getStartTimecode();
    }
    openWindow(QStringLiteral("MarkerEditor"), {
        {QStringLiteral("title"), m_caption},
        {QStringLiteral("categories"), categories()},
        {QStringLiteral("categoryId"), m_marker.markerType()},
        {QStringLiteral("categoryOnly"), m_mode == Mode::Category},
        {QStringLiteral("multipleAllowed"), m_mode == Mode::Add},
        {QStringLiteral("fixedRange"), m_mode == Mode::Zone},
        {QStringLiteral("showPreview"), showPreview},
        {QStringLiteral("interval"), m_intervalFrames},
        {QStringLiteral("markerStart"), start},
        {QStringLiteral("markerEnd"), end},
        {QStringLiteral("maximumFrame"), maximum},
        {QStringLiteral("timelineOffset"), timelineOffset},
        {QStringLiteral("comment"), m_marker.comment()},
    });
    m_previewTimer.stop();
    if (!m_providerId.isEmpty()) {
        Core::sharedQmlEngine()->removeImageProvider(m_providerId);
        m_providerId.clear();
    }
    return m_accepted && project && project.data() == pCore->currentDoc();
}

void MarkerDialog::requestPreview(int frame)
{
    if (!m_providerId.isEmpty() && m_requestedFrame != frame) {
        m_requestedFrame = frame;
        m_previewTimer.start();
    }
}

void MarkerDialog::updatePreview()
{
    if (!m_watcher.isRunning() && m_previewFrame != m_requestedFrame) {
        m_previewFrame = m_requestedFrame;
        m_watcher.setFuture(QtConcurrent::run([clip = m_clip, frame = m_previewFrame] { return clip->fetchPixmap(frame); }));
    }
}

QUrl MarkerDialog::preview() const
{
    return m_thumbnail.isNull() ? QUrl() : QUrl(QStringLiteral("image://%1/%2").arg(m_providerId).arg(m_loadedFrame));
}

void MarkerDialog::acceptMarker(int frame, int end, const QString &comment, int category, int count, int interval)
{
    const double fps = pCore->getCurrentFps();
    m_marker = CommentedTime(GenTime(frame, fps), comment, category, GenTime(qMax(0, end - frame), fps));
    m_occurrences = count;
    m_intervalFrames = interval;
    m_accepted = true;
}

const CommentedTime &MarkerDialog::marker() const
{
    return m_marker;
}

void MarkerDialog::rememberDefaultCategory() const
{
    WunjoSettings::setDefault_marker_type(m_marker.markerType());
    Q_EMIT pCore->updateDefaultMarkerCategory();
}

int MarkerDialog::maximumFrame() const
{
    if (!m_clip || m_clip->clipType() == ClipType::Timeline) {
        return std::numeric_limits<int>::max();
    }
    return qMax(0, qMax(m_marker.endTime().frames(pCore->getCurrentFps()), m_clip->getFramePlaytime()));
}

void MarkerDialog::cacheThumbnail()
{
    if (m_clip && WunjoSettings::guidesShowThumbs() && !m_thumbnail.isNull() && m_loadedFrame == m_marker.time().frames(pCore->getCurrentFps())) {
        ThumbnailCache::get()->storeThumbnail(m_clip->clipId(), m_loadedFrame, m_thumbnail, true);
    }
}
