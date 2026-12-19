// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QHash>
#include <QImage>
#include <QJsonObject>
#include <QVariantList>

class MotionSelection
{
public:
    // Coordinates are fractions of the painted frame, independent of preview resolution.
    QVariantList load(const QImage &image, const QJsonObject &colors);
    QString pick(double x, double y) const;

private:
    QImage m_image;
    QHash<QRgb, QString> m_elements;
};
