/*
SPDX-FileCopyrightText: 2025 Jean-Baptiste Mardelle <jb@kdenlive.org>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <KFileItem>
#include <QObject>
#include <QPixmap>
#include <QPointer>
#include <QVariantMap>

class QAudioOutput;
class QMediaPlayer;
class QVideoSink;

namespace KIO {
class PreviewJob;
}

class PreviewPanel : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap state READ state NOTIFY stateChanged)
    Q_PROPERTY(qint64 position READ position NOTIFY positionChanged)
    Q_PROPERTY(int imageRevision READ imageRevision NOTIFY imageChanged)

public:
    explicit PreviewPanel(QObject *parent = nullptr);
    void setFile(const KFileItem &item);
    void reset();
    QVariantMap state() const;
    qint64 position() const;
    int imageRevision() const { return m_imageRevision; }
    QPixmap pixmap(const QSize &size) const;

    Q_INVOKABLE void setVideoSink(QVideoSink *sink);
    Q_INVOKABLE void togglePlaying();
    Q_INVOKABLE void toggleAudio();
    Q_INVOKABLE void seek(qint64 position);

Q_SIGNALS:
    void stateChanged();
    void positionChanged();
    void imageChanged();

private:
    void buildPlayer();
    void requestImage();
    QMediaPlayer *m_player{nullptr};
    QAudioOutput *m_audio{nullptr};
    QPointer<QVideoSink> m_sink;
    QPointer<KIO::PreviewJob> m_job;
    KFileItem m_item;
    QPixmap m_image;
    int m_imageRevision{0};
    bool m_showVideo{false};
};
