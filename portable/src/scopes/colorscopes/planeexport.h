// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QQuickPaintedItem>
#include <QImage>
#include <QUrl>

class PlaneExport final : public QQuickPaintedItem
{
    Q_OBJECT
    Q_PROPERTY(QString defaultPath READ defaultPath CONSTANT)
public:
    enum Mode { Yuv, Vertical, Chroma, YPbPr, Rgb, HueShift, Saturation };
    QString defaultPath() const;
    Q_INVOKABLE QUrl directory(const QString &path) const;
    Q_INVOKABLE QUrl fileUrl(const QString &path) const { return QUrl::fromLocalFile(path); }
    Q_INVOKABLE QString localPath(const QUrl &url) const { return url.toLocalFile(); }
    Q_INVOKABLE bool exists(const QString &path) const;
    Q_INVOKABLE bool knownExtension(const QString &path) const;
    Q_INVOKABLE void configure(int mode, int color, int scale, int variant);
    Q_INVOKABLE QString save(const QString &path, int width, int height, bool overwrite) const;
    void paint(QPainter *painter) override;

private:
    QImage generate(QSize size) const;
    Mode m_mode{Yuv};
    int m_color{128};
    int m_scale{50};
    int m_variant{0};
    QImage m_preview;
};
