/*
    SPDX-FileCopyrightText: 2005 Casper Boemann <cbr@boemann.dk>
    SPDX-FileCopyrightText: 2009 Dmitry Kazakov <dimula73@gmail.com>

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "../curveitem.h"
#include "kis_cubic_curve.h"

class KisCurveItem : public CurveItem<KisCubicCurve>
{
    Q_OBJECT

public:
    using Point_t = QPointF;

    /**
     * Create a new curve widget with a default curve, that is a straight
     * line from bottom-left to top-right.
     */
    explicit KisCurveItem(QObject *parent = nullptr);

    ~KisCurveItem() override;

protected:
    void paint(QPainter *painter) override;
    void mousePressEvent(QMouseEvent *e) override;
    void pointerMove(QSinglePointEvent *e) override;

public:
    /** @brief Set the color used to draw the curve line. An invalid/default-constructed QColor means "use palette text". */
    void setCurveColor(const QColor &color)
    {
        m_curveColor = color;
        update();
    }

    /** @brief Set ghost curves (other channels) to draw faintly behind the active curve. */
    void setGhostCurves(const QList<QPair<KisCubicCurve, QColor>> &curves)
    {
        m_ghostCurves = curves;
        update();
    }

private:
    bool jumpOverExistingPoints(QPointF &pt);
    int nearestPointInRange(QPointF pt, int wWidth, int wHeight) const;

    /* Dragging variables */
    double m_grabOffsetX;
    double m_grabOffsetY;
    QPointF m_draggedAwayPoint;
    int m_draggedAwayPointIndex;

    QColor m_curveColor;
    QList<QPair<KisCubicCurve, QColor>> m_ghostCurves;
};
