// SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "imagesequence.h"

#include <KConfig>
#include <KConfigGroup>
#include <KIO/PreviewJob>
#include <KLocalizedString>
#include <QBuffer>
#include <QDir>
#include <QFutureWatcher>
#include <QImageReader>
#include <QPixmap>
#include <QRegularExpression>
#include <QStandardPaths>
#include <QtConcurrentRun>
#include <limits>

using namespace Qt::StringLiterals;

ImageSequence ImageSequence::scan(const QString &path, const QString &extension)
{
    if (path.isEmpty()) {
        return {};
    }
    if (!extension.isEmpty()) {
        const QDir folder(path);
        return {folder.absoluteFilePath(u".all."_s + extension), folder.absolutePath(), folder.entryList({u"*."_s + extension}, QDir::Files)};
    }

    const QFileInfo file(path);
    const QDir folder = file.absoluteDir();
    // Accept literal first frames and both generations of MLT start offsets.
    static const QRegularExpression pattern(uR"(^(.*?)(?:%0?(\d*)d|(\d+))(\.[^.?]+)(?:\?[^?:=]*[:=](\d+))?$)"_s);
    const auto match = pattern.match(file.fileName());
    if (!match.hasMatch()) {
        return {};
    }
    const QString prefix = match.captured(1);
    const QString suffix = match.captured(4);
    const bool saved = match.hasCaptured(2);
    const int digits = saved ? match.captured(2).toInt() : int(match.capturedLength(3));
    const qint64 first = match.captured(saved ? 5 : 3).toLongLong();
    if (digits > 255 || first > std::numeric_limits<int>::max()) {
        return {};
    }

    QString resource = path;
    if (!saved) {
        resource = folder.absoluteFilePath(prefix + u"%0"_s + QString::number(digits) + u'd' + suffix);
        if (first > 0) {
            resource += u"?begin="_s + QString::number(first);
        }
    }
    // Read the directory once. Match the producer's padding and gap limit
    // even when the sequence crosses a power of ten or contains missing files.
    QMap<int, QString> frames;
    const QStringList names = folder.entryList(QDir::Files, QDir::Unsorted);
    for (const QString &name : names) {
        if (!name.startsWith(prefix) || !name.endsWith(suffix)) {
            continue;
        }
        const auto number = QStringView(name).mid(prefix.size(), name.size() - prefix.size() - suffix.size());
        bool ok = false;
        const int index = number.toInt(&ok);
        if (ok && index >= first && number == QString::number(index).rightJustified(digits, u'0')) {
            frames.insert(index, name);
        }
    }
    ImageSequence result{resource, folder.absolutePath(), {}};
    qint64 next = first;
    for (auto it = frames.cbegin(); it != frames.cend() && it.key() - next < 100; ++it) {
        result.files.append(it.value());
        next = qint64(it.key()) + 1;
    }
    return result;
}

QString ImageSequence::animationToGeometry(const QString &animation, int ttl)
{
    KConfig config(u"slideanimations.rc"_s, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    const KConfigGroup group(&config, "slides");
    QString geometry = group.readEntry(animation, QString());
    // Each slide has a keyframe at its last frame and another at the start of the next slide.
    qsizetype pos = 0;
    for (int i = 0; (pos = geometry.indexOf(u"%d=", pos)) >= 0; ++i) {
        const QString frame = QString::number(qint64(i / 2 + 1) * ttl - (i % 2 == 0 ? 1 : 0));
        geometry.replace(pos, 2, frame);
        pos += frame.size();
    }
    return geometry;
}

SequenceImages::~SequenceImages()
{
    stopPreviews();
}

int SequenceImages::rowCount(const QModelIndex &parent) const
{
    return parent.isValid() ? 0 : int(m_sequence.files.size());
}

QHash<int, QByteArray> SequenceImages::roleNames() const
{
    return {{Qt::DisplayRole, "fileName"}, {Qt::DecorationRole, "thumbnail"}};
}

QVariant SequenceImages::data(const QModelIndex &index, int role) const
{
    if (!index.isValid() || index.row() >= rowCount()) {
        return {};
    }
    if (role == Qt::DisplayRole) {
        return m_sequence.files.at(index.row());
    }
    if (role == Qt::DecorationRole && m_thumbnails) {
        if (m_job || !m_previews.isEmpty()) {
            return m_previews.value(index.row());
        }
        return QUrl::fromLocalFile(QDir(m_sequence.folder).filePath(m_sequence.files.at(index.row())));
    }
    return {};
}

QString SequenceImages::status() const
{
    if (m_busy) {
        return i18n("Looking for images…");
    }
    return rowCount() ? i18np("1 image found", "%1 images found", rowCount()) : i18n("No image found");
}

void SequenceImages::load(const QString &path, const QString &extension)
{
    stopPreviews();
    beginResetModel();
    m_busy = true;
    m_sequence = {};
    endResetModel();
    Q_EMIT changed();

    auto *watcher = new QFutureWatcher<ImageSequence>(this);
    connect(watcher, &QFutureWatcher<ImageSequence>::finished, this, [this, watcher, request = ++m_request]() {
        watcher->deleteLater();
        if (request != m_request) {
            return;
        }
        beginResetModel();
        m_sequence = watcher->result();
        m_busy = false;
        endResetModel();
        updateThumbnails();
        Q_EMIT changed();
    });
    watcher->setFuture(QtConcurrent::run(&ImageSequence::scan, path, extension));
}

void SequenceImages::stopPreviews()
{
    if (m_job) {
        m_job->kill();
        m_job = nullptr;
    }
    m_previews.clear();
}

void SequenceImages::setThumbnails(bool enabled)
{
    if (enabled != m_thumbnails) {
        m_thumbnails = enabled;
        updateThumbnails();
    }
}

void SequenceImages::updateThumbnails()
{
    stopPreviews();
    if (rowCount() == 0) {
        return;
    }
    // Qt Quick loads only visible rows. Keep KIO for formats without a Qt decoder, including camera RAW.
    const auto suffix = QFileInfo(m_sequence.files.first()).suffix().toLower().toLatin1();
    if (m_thumbnails && !QImageReader::supportedImageFormats().contains(suffix)) {
        KFileItemList files;
        QHash<QString, int> rows;
        const QDir folder(m_sequence.folder);
        for (int row = 0; row < rowCount(); ++row) {
            const QString &name = m_sequence.files.at(row);
            rows.insert(name, row);
            files.append(KFileItem(QUrl::fromLocalFile(folder.filePath(name))));
        }
        m_job = KIO::filePreview(files, QSize(80, 50));
        m_job->setScaleType(KIO::PreviewJob::Scaled);
        connect(m_job, &KIO::PreviewJob::gotPreview, this, [this, rows](const KFileItem &file, const QPixmap &pixmap) {
            const int row = rows.value(file.name(), -1);
            QBuffer buffer;
            buffer.open(QIODevice::WriteOnly);
            if (row >= 0 && pixmap.save(&buffer, "PNG")) {
                m_previews.insert(row, QUrl::fromEncoded(QByteArray("data:image/png;base64,").append(buffer.data().toBase64())));
                Q_EMIT dataChanged(index(row), index(row), {Qt::DecorationRole});
            }
        });
    }
    Q_EMIT dataChanged(index(0), index(rowCount() - 1), {Qt::DecorationRole});
}
