/*
 *   SPDX-FileCopyrightText: 2016 Nicolas Carion
 *   SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
 */

#include <QKeyEvent>
#include <QMouseEvent>

template <typename Curve_t>
CurveItem<Curve_t>::CurveItem(QObject *parent)
    : CurveItemBase(parent)
{
}

template <typename Curve_t> void CurveItem<Curve_t>::paintBackground(QPainter *p)
{
    /*
     * Zoom
     */
    m_wWidth = width() - 1;
    m_wHeight = height() - 1;
    int offsetX = int(1 / 8. * m_zoomLevel * m_wWidth);
    int offsetY = int(1 / 8. * m_zoomLevel * m_wHeight);
    m_wWidth -= 2 * offsetX;
    m_wHeight -= 2 * offsetY;

    p->translate(offsetX, offsetY);

    /*
     * Background
     */
    p->fillRect(boundingRect().translated(-offsetX, -offsetY), colors().window());
    if (!m_background.isNull()) {
        p->drawImage(QRect(0, 0, m_wWidth + 1, m_wHeight + 1), m_background);
        p->setPen(QPen(colors().mid().color(), 1, Qt::SolidLine));
    } else {
        int h, s, l, a;
        auto bg = colors().color(QPalette::Window);
        bg.getHsl(&h, &s, &l, &a);
        l = (l > 128) ? l - 30 : l + 30;
        bg.setHsl(h, s, l, a);
        p->setPen(QPen(bg, 1, Qt::SolidLine));
    }

    /*
     * Borders
     */
    p->drawRect(0, 0, m_wWidth, m_wHeight);

    /*
     * Grid
     */
    if (m_gridLines != 0) {
        double stepH = m_wWidth / double(m_gridLines + 1);
        double stepV = m_wHeight / double(m_gridLines + 1);
        for (int i = 1; i <= m_gridLines; ++i) {
            p->drawLine(QLineF(i * stepH, 0, i * stepH, m_wHeight));
            p->drawLine(QLineF(0, i * stepV, m_wWidth, i * stepV));
        }
    }

    p->setRenderHint(QPainter::Antialiasing);

    /*
     * Standard line
     */
    p->drawLine(QLineF(0, m_wHeight, m_wWidth, 0));
}

template <typename Curve_t> void CurveItem<Curve_t>::setMaxPoints(int max)
{
    Q_ASSERT(max >= 2);
    m_maxPoints = max;
}

template <typename Curve_t> void CurveItem<Curve_t>::setBackground(const QImage &image)
{
    m_background = image;
    update();
}

template <typename Curve_t> int CurveItem<Curve_t>::gridLines() const
{
    return m_gridLines;
}

template <typename Curve_t> void CurveItem<Curve_t>::setGridLines(int lines)
{
    m_gridLines = qBound(0, lines, 8);
    update();
}

template <typename Curve_t> void CurveItem<Curve_t>::slotZoomIn()
{
    m_zoomLevel = qMax(m_zoomLevel - 1, 0);
    update();
}

template <typename Curve_t> void CurveItem<Curve_t>::slotZoomOut()
{
    m_zoomLevel = qMin(m_zoomLevel + 1, 3);
    update();
}

template <typename Curve_t> void CurveItem<Curve_t>::setFromString(const QString &str)
{
    m_curve.fromString(str);
    m_currentPointIndex = -1;
    Q_EMIT currentPoint(Point_t(), true);
    update();
}

template <typename Curve_t> void CurveItem<Curve_t>::reset()
{
    setFromString(Curve_t().toString());
    Q_EMIT modified();
}

template <typename Curve_t> QString CurveItem<Curve_t>::toString()
{
    return m_curve.toString();
}

template <typename Curve_t> void CurveItem<Curve_t>::updateCurrentPoint(const Point_t &p, bool final)
{
    if (m_currentPointIndex >= 0) {
        m_curve.setPoint(m_currentPointIndex, p);
        // during validation the point might have changed
        Q_EMIT currentPoint(m_curve.getPoint(m_currentPointIndex), isCurrentPointExtremal());
        if (final) {
            Q_EMIT modified();
        }
        update();
    }
}

template <typename Curve_t> typename CurveItem<Curve_t>::Point_t CurveItem<Curve_t>::getCurrentPoint()
{
    if (m_currentPointIndex >= 0) {
        return m_curve.getPoint(m_currentPointIndex);
    } else {
        return Point_t();
    }
}

template <typename Curve_t> bool CurveItem<Curve_t>::isCurrentPointExtremal()
{
    return m_currentPointIndex == 0 || m_currentPointIndex == m_curve.points().size() - 1;
}

template <typename Curve_t> void CurveItem<Curve_t>::slotDeleteCurrentPoint()
{
    if (m_currentPointIndex > 0 && m_currentPointIndex < m_curve.points().size() - 1) {
        m_curve.removePoint(m_currentPointIndex);
        m_currentPointIndex--;
        Q_EMIT currentPoint(m_curve.getPoint(m_currentPointIndex), isCurrentPointExtremal());
        update();
        Q_EMIT modified();
        setCursor(Qt::ArrowCursor);
        m_state = State_t::NORMAL;
    }
}

template <typename Curve_t> void CurveItem<Curve_t>::mouseReleaseEvent(QMouseEvent *event)
{
    if (event->button() != Qt::LeftButton || m_state != State_t::DRAG) {
        return;
    }

    setCursor(Qt::ArrowCursor);
    m_state = State_t::NORMAL;

    Q_EMIT modified();
}

template <typename Curve_t> void CurveItem<Curve_t>::keyPressEvent(QKeyEvent *e)
{
    if (e->key() == Qt::Key_Delete || e->key() == Qt::Key_Backspace) {
        e->accept();
        slotDeleteCurrentPoint();
    } else {
        QQuickPaintedItem::keyPressEvent(e);
    }
}
