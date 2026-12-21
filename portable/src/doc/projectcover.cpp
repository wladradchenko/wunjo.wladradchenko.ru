// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "projectcover.h"

#include <QBuffer>
#include <QDomDocument>
#include <QFile>
#include <QFileInfo>
#include <QImageReader>

namespace {
constexpr int maxLength = 960;
constexpr int maxEncodedBytes = 512 * 1024;
constexpr auto marker = "wunjo-cover-v1:";

bool hasPicture(const QImage &image)
{
    for (int y = 0; y < image.height(); ++y) {
        const auto *row = reinterpret_cast<const QRgb *>(image.constScanLine(y));
        for (int x = 0; x < image.width(); ++x) {
            if (qGray(row[x]) > 8) {
                return true;
            }
        }
    }
    return false;
}
}

void ProjectCover::embed(QDomDocument &scene, const QImage &frame, const QSize &displaySize)
{
    auto root = scene.documentElement();
    // Keep the optional cover outside MLT's elements and properties. Standard
    // Base64 cannot contain "--", so it is safe inside an XML comment.
    const auto first = root.firstChild();
    if (first.isComment() && first.nodeValue().startsWith(QLatin1String(marker))) {
        root.removeChild(first);
    }
    if (frame.isNull() || displaySize.isEmpty()) {
        return;
    }
    const int limit = qMin(maxLength, qMax(frame.width(), frame.height()));
    const QSize size = displaySize.scaled(limit, limit, Qt::KeepAspectRatio);
    const QImage cover = frame.scaled(size, Qt::IgnoreAspectRatio, Qt::SmoothTransformation).convertToFormat(QImage::Format_RGB32);
    if (!hasPicture(cover)) {
        return;
    }
    QBuffer buffer;
    if (!buffer.open(QIODevice::WriteOnly) || !cover.save(&buffer, "WEBP", 78)) {
        return;
    }
    const auto encoded = buffer.data().toBase64();
    if (encoded.size() <= maxEncodedBytes) {
        root.insertBefore(scene.createComment(QLatin1String(marker) + QString::fromLatin1(encoded)), root.firstChild());
    }
}

QImage ProjectCover::read(const QString &path)
{
    QFile file(path);
    if (!QFileInfo(path).isFile() || !file.open(QIODevice::ReadOnly)) {
        return {};
    }
    // Only inspect the header of legacy projects, even for very large timelines.
    const QByteArray prefix = QByteArray("<!--") + marker;
    QByteArray header = file.read(8192);
    const auto start = header.indexOf(prefix);
    if (start < 0) {
        return {};
    }
    header.remove(0, start + prefix.size());
    if (!header.contains("-->")) {
        header += file.readLine(maxEncodedBytes + 4 - header.size());
    }
    const auto end = header.indexOf("-->");
    if (end <= 0 || end > maxEncodedBytes) {
        return {};
    }
    QBuffer buffer;
    buffer.setData(QByteArray::fromBase64(header.left(end), QByteArray::AbortOnBase64DecodingErrors));
    buffer.open(QIODevice::ReadOnly);
    QImageReader reader(&buffer, "WEBP");
    reader.setAutoDetectImageFormat(false);
    const QSize size = reader.size();
    if (size.isEmpty() || size.width() > maxLength || size.height() > maxLength) {
        return {};
    }
    return reader.read();
}
