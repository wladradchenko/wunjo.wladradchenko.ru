/*
    SPDX-FileCopyrightText: 2005 C. Boemann <cbo@boemann.dk>
    SPDX-FileCopyrightText: 2009 Dmitry Kazakov <dimula73@gmail.com>

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "kis_curve_item.h"
#include "wunjosettings.h"

#include <cmath>

namespace {
constexpr int MOUSE_AWAY_THRES = 15;
constexpr double POINT_AREA = 1E-4;
}

KisCurveItem::KisCurveItem(QObject *parent)
    : CurveItem(parent)
    , m_grabOffsetX(0)
    , m_grabOffsetY(0)
    , m_draggedAwayPointIndex(0)

{
    setObjectName(QStringLiteral("KisCurveItem"));

    m_maxPoints = 0;
    m_curve = KisCubicCurve();
    update();
}

KisCurveItem::~KisCurveItem() = default;

void KisCurveItem::paint(QPainter *painter)
{
    QPainter &p = *painter;
    paintBackground(&p);

    // Draw ghost curves (other channels) at reduced opacity before the active curve.
    for (const auto &ghost : std::as_const(m_ghostCurves)) {
        QColor ghostColor = ghost.second.isValid() ? ghost.second : colors().text().color();
        ghostColor.setAlphaF(0.33);
        p.setPen(QPen(ghostColor, 1, Qt::SolidLine));
        QPolygonF ghostPoly;
        ghostPoly.reserve(m_wWidth);
        int gx;
        for (gx = 0; gx < m_wWidth; ++gx) {
            double nx = double(gx) / m_wWidth;
            ghostPoly.append(QPointF(gx, m_wHeight - ghost.first.value(nx) * m_wHeight));
        }
        ghostPoly.append(QPointF(gx, m_wHeight - ghost.first.value(1.0) * m_wHeight));
        p.drawPolyline(ghostPoly);
    }

    // Draw curve.
    int x;
    QPolygonF poly;

    p.setPen(QPen(m_curveColor.isValid() ? m_curveColor : colors().text().color(), 1, Qt::SolidLine));
    poly.reserve(m_wWidth);
    for (x = 0; x < m_wWidth; ++x) {
        double normalizedX = double(x) / m_wWidth;
        double curY = m_wHeight - m_curve.value(normalizedX) * m_wHeight;
        poly.append(QPointF(x, curY));
    }
    poly.append(QPointF(x, m_wHeight - m_curve.value(1.0) * m_wHeight));
    p.drawPolyline(poly);

    // Drawing curve handles.
    const auto points = m_curve.points();
    for (int i = 0; i < points.size(); ++i) {
        double curveX = points.at(i).x();
        double curveY = points.at(i).y();

        if (i == m_currentPointIndex) {
            p.setPen(QPen(Qt::red, 3, Qt::SolidLine));
            p.drawEllipse(QRectF(curveX * m_wWidth - 2, m_wHeight - 2 - curveY * m_wHeight, 4, 4));
        } else {
            p.setPen(QPen(Qt::red, 1, Qt::SolidLine));
            p.drawEllipse(QRectF(curveX * m_wWidth - 3, m_wHeight - 3 - curveY * m_wHeight, 6, 6));
        }
    }
}

void KisCurveItem::mousePressEvent(QMouseEvent *e)
{
    int wWidth = width() - 1;
    int wHeight = height() - 1;
    int offsetX = int(1 / 8. * m_zoomLevel * wWidth);
    int offsetY = int(1 / 8. * m_zoomLevel * wHeight);
    wWidth -= 2 * offsetX;
    wHeight -= 2 * offsetY;
    double x = (e->position().x() - offsetX) / double(wWidth);
    double y = 1.0 - (e->position().y() - offsetY) / double(wHeight);

    int closest_point_index = nearestPointInRange(QPointF(x, y), wWidth, wHeight);

    forceActiveFocus(Qt::MouseFocusReason);
    if (e->button() == Qt::RightButton && closest_point_index > 0 && closest_point_index < m_curve.points().count() - 1) {
        m_currentPointIndex = closest_point_index;
        slotDeleteCurrentPoint();
        return;
    } else if (e->button() != Qt::LeftButton) {
        return;
    }

    if (closest_point_index < 0) {
        if (m_maxPoints > 0 && m_curve.points().count() >= m_maxPoints) {
            return;
        }
        QPointF newPoint(x, y);
        if (!jumpOverExistingPoints(newPoint)) {
            return;
        }
        m_currentPointIndex = m_curve.addPoint(newPoint);
    } else {
        m_currentPointIndex = closest_point_index;
    }

    m_grabOffsetX = m_curve.points().at(m_currentPointIndex).x() - x;
    m_grabOffsetY = m_curve.points().at(m_currentPointIndex).y() - y;
    QPointF point(x + m_grabOffsetX, y + m_grabOffsetY);
    m_curve.setPoint(m_currentPointIndex, point);

    m_draggedAwayPointIndex = -1;
    m_state = State_t::DRAG;

    update();
    Q_EMIT currentPoint(point, isCurrentPointExtremal());
}

void KisCurveItem::pointerMove(QSinglePointEvent *e)
{
    int wWidth = width() - 1;
    int wHeight = height() - 1;
    int offsetX = int(1 / 8. * m_zoomLevel * wWidth);
    int offsetY = int(1 / 8. * m_zoomLevel * wHeight);
    wWidth -= 2 * offsetX;
    wHeight -= 2 * offsetY;
    double x = (e->position().x() - offsetX) / double(wWidth);
    double y = 1.0 - (e->position().y() - offsetY) / double(wHeight);

    if (m_state == State_t::NORMAL) { // If no point is selected set the cursor shape if on top
        int nearestPointIndex = nearestPointInRange(QPointF(x, y), wWidth, wHeight);

        if (nearestPointIndex < 0) {
            setCursor(Qt::ArrowCursor);
        } else {
            setCursor(Qt::CrossCursor);
        }
    } else { // Else, drag the selected point
        bool crossedHoriz = e->position().x() - width() > MOUSE_AWAY_THRES || e->position().x() < -MOUSE_AWAY_THRES;
        bool crossedVert = e->position().y() - height() > MOUSE_AWAY_THRES || e->position().y() < -MOUSE_AWAY_THRES;

        bool removePoint = (crossedHoriz || crossedVert);

        if (!removePoint && m_draggedAwayPointIndex >= 0) {
            // point is no longer dragged away so reinsert it
            QPointF newPoint(m_draggedAwayPoint);
            m_currentPointIndex = m_curve.addPoint(newPoint);
            m_draggedAwayPointIndex = -1;
        }

        if (removePoint && (m_draggedAwayPointIndex >= 0)) {
            return;
        }

        setCursor(Qt::CrossCursor);

        x += m_grabOffsetX;
        y += m_grabOffsetY;

        double leftX;
        double rightX;
        if (m_currentPointIndex == 0) {
            leftX = 0.0;
            rightX = 0.0;
        } else if (m_currentPointIndex == m_curve.points().count() - 1) {
            leftX = m_curve.points().at(m_currentPointIndex - 1).x() + POINT_AREA;
            rightX = 1.0;
        } else {
            Q_ASSERT(m_currentPointIndex > 0 && m_currentPointIndex < m_curve.points().count() - 1);

            // the 1E-4 addition so we can grab the dot later.
            leftX = m_curve.points().at(m_currentPointIndex - 1).x() + POINT_AREA;
            rightX = m_curve.points().at(m_currentPointIndex + 1).x() - POINT_AREA;
        }

        x = qBound(leftX, x, rightX);
        y = qBound(0., y, 1.);
        QPointF point(x, y);

        m_curve.setPoint(m_currentPointIndex, point);

        if (removePoint && !isCurrentPointExtremal()) {
            m_draggedAwayPoint = m_curve.points().at(m_currentPointIndex);
            m_draggedAwayPointIndex = m_currentPointIndex;
            m_curve.removePoint(m_currentPointIndex);
            m_currentPointIndex = qMin(m_currentPointIndex, m_curve.count() - 1);
        }

        update();
        Q_EMIT currentPoint(point, isCurrentPointExtremal());
        if (WunjoSettings::dragvalue_directupdate()) {
            Q_EMIT modified();
        }
    }
}

bool KisCurveItem::jumpOverExistingPoints(QPointF &pt)
{
    const auto points = m_curve.points();
    for (const auto &point : points) {
        if (qAbs(point.x() - pt.x()) < POINT_AREA) {
            pt.rx() = point.x() + (pt.x() >= point.x() ? POINT_AREA : -POINT_AREA);
        }
    }
    return pt.x() >= 0 && pt.x() <= 1.;
}

int KisCurveItem::nearestPointInRange(QPointF pt, int wWidth, int wHeight) const
{
    double nearest = m_grabRadius * m_grabRadius;
    int index = -1;
    const auto points = m_curve.points();
    for (int i = 0; i < points.size(); ++i) {
        const double dx = (pt.x() - points.at(i).x()) * wWidth;
        const double dy = (pt.y() - points.at(i).y()) * wHeight;
        const double distance = dx * dx + dy * dy;
        if (distance <= nearest) {
            nearest = distance;
            index = i;
        }
    }
    return index;
}
