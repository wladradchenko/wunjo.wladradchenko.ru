/*
    SPDX-FileCopyrightText: 2017 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QRect>
#include <QString>

// Coordinates are project pixels. Opacity and the rotation anchor are fractions.
struct EffectGeometry
{
    enum class Fit { Frame, Width, Height };
    QSize profile;
    QSize source;
    QRect rect;
    double opacity{1.0};
    double opacityUnit{1.0};
    bool hasOpacity{false};
    bool locked{false};
    bool original{false};
    double angle{0};
    QPointF anchor{0.5, 0.5};
    QPoint minimum{-99000, -99000};
    QSize maximum{99000, 99000};
    QSize minSize{0, 0};

    static double opacityScale(const QString &assetId);
    QSize reference() const;
    double aspect() const;
    double scale() const;
    QString value() const;
    bool read(const QString &value);
    void setRect(const QRect &value);
    void move(int x, int y);
    void resize(int dimension, int value);
    void setScale(double percent);
    QRectF bounds() const;
    void align(Qt::Alignment alignment);
    void fit(Fit mode);
};
