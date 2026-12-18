// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "planeexport.h"
#include "utils/colortools.h"

#include <KLocalizedString>
#include <QDir>
#include <QFileInfo>
#include <QImageWriter>
#include <QImageReader>
#include <QPainter>
#include <QSaveFile>

QString PlaneExport::defaultPath() const
{
    return QDir::temp().filePath(QStringLiteral("yuv-plane.png"));
}

QUrl PlaneExport::directory(const QString &path) const
{
    return fileUrl(path.isEmpty() ? QDir::homePath() : QFileInfo(path).absolutePath());
}

bool PlaneExport::exists(const QString &path) const
{
    return QFileInfo::exists(path);
}

bool PlaneExport::knownExtension(const QString &path) const
{
    const auto suffix = QFileInfo(path).suffix().toLower();
    return suffix == "png" || suffix == "jpg" || suffix == "jpeg" || suffix == "tif" || suffix == "tiff";
}

void PlaneExport::configure(int mode, int color, int scale, int variant)
{
    m_mode = Mode(qBound(int(Yuv), mode, int(Saturation)));
    m_color = qBound(0, color, m_mode == Vertical ? 179 : 255);
    m_scale = qBound(m_mode == Rgb ? 1 : 0, scale, m_mode == Rgb || m_mode == HueShift ? 255 : 80);
    m_variant = qBound(0, variant, 3);
    m_preview = generate({192, 192});
    update();
}

QImage PlaneExport::generate(QSize size) const
{
    ColorTools tools;
    const float zoom = 1 - m_scale / 100.f;
    switch (m_mode) {
    case Yuv:
    case Chroma:
        return tools.yuvColorWheel(size, m_color, zoom, m_mode == Chroma, false);
    case Vertical:
        return tools.yuvVerticalPlane(size, m_color, zoom);
    case YPbPr:
        return tools.yPbPrColorWheel(size, m_color, zoom, false);
    case Rgb:
        return tools.rgbCurvePlane(size, ColorTools::ColorsRGB(m_variant), m_scale / 255.f);
    case HueShift:
        return tools.hsvHueShiftPlane(size, m_color, m_scale, -180, 180);
    case Saturation:
        return tools.hsvCurvePlane(size, QColor::fromHsv(0, 0, m_color), ColorTools::COM_H, ColorTools::COM_S);
    }
    return {};
}

void PlaneExport::paint(QPainter *painter)
{
    painter->setRenderHint(QPainter::SmoothPixmapTransform);
    painter->drawImage(boundingRect(), m_preview);
}

QString PlaneExport::save(const QString &path, int width, int height, bool overwrite) const
{
    const qint64 limit = qint64(QImageReader::allocationLimit()) * 1024 * 1024;
    if (width < 1 || height < 1 || (limit > 0 && qint64(qMax(2, width)) * qMax(2, height) > limit / 4)) {
        return i18n("Choose a positive resolution within the image memory limit.");
    }
    if (path.trimmed().isEmpty() || (!overwrite && exists(path))) {
        return i18n("Choose a new filename or confirm replacement.");
    }
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly)) {
        return file.errorString();
    }
    const QByteArray format = knownExtension(path) ? QFileInfo(path).suffix().toLower().toLatin1() : QByteArray("png");
    QImageWriter writer(&file, format);
    // The colour functions divide by width - 1 and height - 1.
    const auto image = generate({qMax(2, width), qMax(2, height)});
    if (!writer.write(image.size() == QSize(width, height) ? image : image.copy(0, 0, width, height))) {
        return writer.errorString();
    }
    return file.commit() ? QString() : file.errorString();
}
