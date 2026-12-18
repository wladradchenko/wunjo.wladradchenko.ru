// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QAbstractListModel>
#include <QPointer>
#include <QUrl>

namespace KIO {
class PreviewJob;
}

struct ImageSequence
{
    QString resource;
    QString folder;
    QStringList files;

    static QString animationToGeometry(const QString &animation, int ttl);

    // A non-empty extension selects the entire folder. Otherwise path is
    // either a first frame or a previously saved MLT sequence resource.
    static ImageSequence scan(const QString &path, const QString &extension);
};

class SequenceImages final : public QAbstractListModel
{
    Q_OBJECT
    Q_PROPERTY(bool busy READ busy NOTIFY changed)
    Q_PROPERTY(QString status READ status NOTIFY changed)
public:
    ~SequenceImages() override;
    int rowCount(const QModelIndex &parent = {}) const override;
    QVariant data(const QModelIndex &index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;
    bool busy() const { return m_busy; }
    QString status() const;
    QString resource() const { return m_sequence.resource; }
    Q_INVOKABLE void load(const QString &path, const QString &extension);
    Q_INVOKABLE void setThumbnails(bool enabled);

Q_SIGNALS:
    void changed();

private:
    void updateThumbnails();
    void stopPreviews();
    ImageSequence m_sequence;
    QPointer<KIO::PreviewJob> m_job;
    QHash<int, QUrl> m_previews;
    quint64 m_request{0};
    bool m_busy{false};
    bool m_thumbnails{false};
};
