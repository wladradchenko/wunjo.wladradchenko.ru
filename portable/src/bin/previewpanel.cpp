/*
SPDX-FileCopyrightText: 2025 Jean-Baptiste Mardelle <jb@kdenlive.org>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "previewpanel.h"
#include "wunjosettings.h"

#include <KConfigGroup>
#include <KIO/PreviewJob>
#include <KLocalizedString>
#include <KSharedConfig>
#include <QAudioOutput>
#include <QIcon>
#include <QMediaMetaData>
#include <QMediaPlayer>
#include <QVideoSink>

PreviewPanel::PreviewPanel(QObject *parent)
    : QObject(parent)
{
}

void PreviewPanel::setFile(const KFileItem &item)
{
    if (m_item.url() == item.url() && m_item.entry() == item.entry()) {
        return;
    }

    reset();
    m_item = item;
    if (!item.isNull()) {
        requestImage();
        const auto mime = item.mimetype();
        if (mime.startsWith(QLatin1String("audio/")) || mime.startsWith(QLatin1String("video/"))) {
            buildPlayer();
            m_player->setSource(item.url());
            if (WunjoSettings::mediaBrowserAutoPlay()) {
                m_player->play();
            }
        }
    }
    Q_EMIT imageChanged();
    Q_EMIT stateChanged();
}

void PreviewPanel::reset()
{
    if (m_job) {
        m_job->kill();
        m_job = nullptr;
    }
    m_item = {};
    m_image = {};
    ++m_imageRevision;
    m_showVideo = false;
    if (m_player && !m_player->source().isEmpty()) {
        m_player->stop();
        m_player->setSource({});
    }
    Q_EMIT imageChanged();
    Q_EMIT stateChanged();
}

QVariantMap PreviewPanel::state() const
{
    const bool media = m_player && !m_player->source().isEmpty();
    const auto metadata = media ? m_player->metaData() : QMediaMetaData();
    const auto dimensions = metadata.value(QMediaMetaData::Resolution).toSize();
    const auto fps = metadata.value(QMediaMetaData::VideoFrameRate);
    QString videoInfo;
    if (dimensions.isValid()) {
        videoInfo = QStringLiteral("%1 × %2").arg(dimensions.width()).arg(dimensions.height());
    }
    if (fps.isValid()) {
        const QString fpsText = i18nc("@label frames per second", "%1 fps", QString::number(fps.toReal(), 'f', 2));
        videoInfo = videoInfo.isEmpty() ? fpsText : videoInfo + QStringLiteral(", ") + fpsText;
    }
    QString duration;
    if (media) {
        const int tracks = m_player->audioTracks().size();
        const auto trackInfo = tracks == 0 ? i18n("No audio") : i18ncp("@label", "1 audio track", "%1 audio tracks", tracks);
        const auto metadataDuration = metadata.stringValue(QMediaMetaData::Duration);
        duration = metadataDuration.isEmpty() ? trackInfo : metadataDuration + QStringLiteral(", ") + trackInfo;
    }
    return {{QStringLiteral("hasFile"), !m_item.isNull()},
            {QStringLiteral("available"), media && m_player->mediaStatus() != QMediaPlayer::InvalidMedia},
            {QStringLiteral("playing"), media && m_player->isPlaying()},
            {QStringLiteral("video"), media && m_showVideo && m_player->hasVideo()},
            {QStringLiteral("audio"), WunjoSettings::mediaBrowserWithAudio()},
            {QStringLiteral("seekable"), media && m_player->isSeekable()},
            {QStringLiteral("duration"), media ? m_player->duration() : 0},
            {QStringLiteral("videoInfo"), videoInfo},
            {QStringLiteral("audioInfo"), duration},
            {QStringLiteral("date"), metadata.stringValue(QMediaMetaData::Date)},
            {QStringLiteral("error"), media ? m_player->errorString() : QString()}};
}

QPixmap PreviewPanel::pixmap(const QSize &requested) const
{
    if (m_item.isNull()) {
        QPixmap blank(1, 1);
        blank.fill(Qt::transparent);
        return blank;
    }
    const QSize size = requested.isValid() ? requested : QSize(320, 240);
    if (!m_image.isNull()) {
        return m_image.scaled(size, Qt::KeepAspectRatio, Qt::SmoothTransformation);
    }
    return QIcon::fromTheme(m_item.iconName()).pixmap(size.boundedTo(QSize(96, 96)));
}

void PreviewPanel::setVideoSink(QVideoSink *sink)
{
    m_sink = sink;
    if (m_player) {
        m_player->setVideoSink(sink);
    }
}

void PreviewPanel::togglePlaying()
{
    if (!m_player || m_player->source().isEmpty()) {
        return;
    }
    if (m_player->isPlaying()) {
        m_player->pause();
    } else {
        m_player->play();
    }
}

void PreviewPanel::toggleAudio()
{
    const bool enabled = !WunjoSettings::mediaBrowserWithAudio();
    WunjoSettings::setMediaBrowserWithAudio(enabled);
    if (m_audio) {
        m_audio->setMuted(!enabled);
    }
    Q_EMIT stateChanged();
}

qint64 PreviewPanel::position() const
{
    return m_player ? m_player->position() : 0;
}

void PreviewPanel::seek(qint64 position)
{
    if (m_player && m_player->isSeekable()) {
        m_showVideo = true;
        m_player->setPosition(position);
        if (m_player->playbackState() == QMediaPlayer::StoppedState) {
            m_player->play();
        }
        Q_EMIT stateChanged();
    }
}

void PreviewPanel::buildPlayer()
{
    if (m_player) {
        return;
    }
    m_player = new QMediaPlayer(this);
    m_audio = new QAudioOutput(this);
    m_audio->setMuted(!WunjoSettings::mediaBrowserWithAudio());
    m_player->setAudioOutput(m_audio);
    m_player->setVideoSink(m_sink);
    connect(m_player, &QMediaPlayer::metaDataChanged, this, &PreviewPanel::stateChanged);
    connect(m_player, &QMediaPlayer::tracksChanged, this, &PreviewPanel::stateChanged);
    connect(m_player, &QMediaPlayer::durationChanged, this, &PreviewPanel::stateChanged);
    connect(m_player, &QMediaPlayer::seekableChanged, this, &PreviewPanel::stateChanged);
    connect(m_player, &QMediaPlayer::errorOccurred, this, &PreviewPanel::stateChanged);
    connect(m_player, &QMediaPlayer::positionChanged, this, &PreviewPanel::positionChanged);
    connect(m_player, &QMediaPlayer::playingChanged, this, [this](bool playing) {
        m_showVideo = m_showVideo || playing;
        Q_EMIT stateChanged();
    });
    connect(m_player, &QMediaPlayer::mediaStatusChanged, this, [this](QMediaPlayer::MediaStatus status) {
        if (status == QMediaPlayer::EndOfMedia) {
            m_player->setPosition(0);
        }
        Q_EMIT stateChanged();
    });
}

void PreviewPanel::requestImage()
{
    const KConfigGroup config(KSharedConfig::openConfig(), QStringLiteral("PreviewSettings"));
    auto plugins = config.readEntry("Plugins", KIO::PreviewJob::defaultPlugins());
    for (const auto &plugin : {QStringLiteral("ffmpegthumbs"), QStringLiteral("mltpreview")}) {
        if (!plugins.contains(plugin)) {
            plugins.append(plugin);
        }
    }

    auto *job = KIO::filePreview({m_item}, QSize(512, 384), &plugins);
    m_job = job;
    job->setIgnoreMaximumSize(m_item.isLocalFile() && !m_item.isSlow());
    connect(job, &KIO::PreviewJob::gotPreview, this, [this, job](const KFileItem &item, const QPixmap &image) {
        if (m_job == job && item.url() == m_item.url()) {
            m_image = image;
            ++m_imageRevision;
            Q_EMIT imageChanged();
        }
    });
}
