/*
    SPDX-FileCopyrightText: 2017 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "effectgeometry.hpp"

#include <QTransform>
#include <QtMath>

namespace {
// Preserve the parity of each axis so scaling an integer rectangle keeps its center.
int scaledLength(double desired, int current)
{
    int size = qRound(desired);
    if (size % 2 != current % 2) {
        size += size > current ? 1 : -1;
    }
    return qMax(current % 2, size);
}
}

double EffectGeometry::opacityScale(const QString &assetId)
{
    return assetId == QLatin1String("composite") || assetId == QLatin1String("region") ? 100. : 1.;
}

QSize EffectGeometry::reference() const
{
    return original ? source : profile;
}

double EffectGeometry::aspect() const
{
    const auto size = reference();
    return double(size.width()) / size.height();
}

double EffectGeometry::scale() const
{
    const auto size = reference();
    return 100.0 * qMin(double(rect.width()) / size.width(), double(rect.height()) / size.height());
}

QString EffectGeometry::value() const
{
    QString result = QStringLiteral("%1 %2 %3 %4").arg(rect.x()).arg(rect.y()).arg(rect.width()).arg(rect.height());
    if (hasOpacity) {
        result += QLatin1Char(' ') + QString::number(opacity * opacityUnit, 'f', 6);
    }
    return result;
}

bool EffectGeometry::read(const QString &value)
{
    const auto parts = value.split(QLatin1Char(' '), Qt::SkipEmptyParts);
    if (parts.size() < 4) {
        return false;
    }
    int coordinates[4];
    for (int i = 0; i < 4; ++i) {
        bool ok = false;
        const double number = parts.at(i).toDouble(&ok);
        if (!ok || !qIsFinite(number)) {
            return false;
        }
        coordinates[i] = qRound(number);
    }
    setRect(QRect(coordinates[0], coordinates[1], coordinates[2], coordinates[3]));
    opacity = parts.size() >= 5 ? qBound(0., parts.at(4).toDouble() / opacityUnit, 1.) : 1.;
    return true;
}

void EffectGeometry::setRect(const QRect &value)
{
    const int x = qBound(minimum.x(), value.x(), maximum.width() - minSize.width());
    const int y = qBound(minimum.y(), value.y(), maximum.height() - minSize.height());
    const int w = qBound(minSize.width(), value.width(), qMin(maximum.width(), maximum.width() - x));
    const int h = qBound(minSize.height(), value.height(), qMin(maximum.height(), maximum.height() - y));
    rect = QRect(x, y, w, h);
}

void EffectGeometry::move(int x, int y)
{
    rect.moveTo(qBound(minimum.x(), x, maximum.width() - rect.width()), qBound(minimum.y(), y, maximum.height() - rect.height()));
}

void EffectGeometry::resize(int dimension, int value)
{
    QSize size = rect.size();
    if (dimension == 2) {
        size.setWidth(value);
        if (locked) {
            size.setHeight(qRound(value / aspect()));
        }
    } else {
        size.setHeight(value);
        if (locked) {
            size.setWidth(qRound(value * aspect()));
        }
    }
    if (locked) {
        const auto limit = maximum.boundedTo(QSize(maximum.width() - rect.x(), maximum.height() - rect.y()));
        if (size.width() > limit.width() || size.height() > limit.height()) {
            size.scale(limit, Qt::KeepAspectRatio);
        }
    }
    setRect(QRect(rect.topLeft(), size));
}

void EffectGeometry::setScale(double percent)
{
    const auto size = reference();
    const int width = scaledLength(size.width() * percent / 100., rect.width());
    const int height = scaledLength(size.height() * percent / 100., rect.height());
    setRect(QRect(rect.x() + (rect.width() - width) / 2, rect.y() + (rect.height() - height) / 2, width, height));
}

QRectF EffectGeometry::bounds() const
{
    const QPointF pivot(rect.x() + anchor.x() * rect.width(), rect.y() + anchor.y() * rect.height());
    QTransform transform;
    transform.translate(pivot.x(), pivot.y()).rotate(angle).translate(-pivot.x(), -pivot.y());
    return transform.mapRect(QRectF(rect));
}

void EffectGeometry::align(Qt::Alignment alignment)
{
    const auto box = bounds();
    double dx = 0;
    double dy = 0;
    if (alignment & Qt::AlignLeft) {
        dx = -box.left();
    } else if (alignment & Qt::AlignRight) {
        dx = profile.width() - box.right();
    } else if (alignment & Qt::AlignHCenter) {
        dx = profile.width() / 2. - box.center().x();
    }
    if (alignment & Qt::AlignTop) {
        dy = -box.top();
    } else if (alignment & Qt::AlignBottom) {
        dy = profile.height() - box.bottom();
    } else if (alignment & Qt::AlignVCenter) {
        dy = profile.height() / 2. - box.center().y();
    }
    move(rect.x() + qRound(dx), rect.y() + qRound(dy));
}

void EffectGeometry::fit(Fit mode)
{
    const double radians = qDegreesToRadians(angle);
    const double c = qAbs(qCos(radians));
    const double s = qAbs(qSin(radians));
    const double byWidth = profile.width() / (source.width() * c + source.height() * s);
    const double byHeight = profile.height() / (source.width() * s + source.height() * c);
    const double factor = mode == Fit::Width ? byWidth : mode == Fit::Height ? byHeight : qMin(byWidth, byHeight);
    const QSize size = source * factor;
    if (mode == Fit::Frame) {
        setRect(QRect(minimum, size));
        align(Qt::AlignCenter);
    } else {
        setRect(QRect(rect.topLeft(), size));
    }
}
