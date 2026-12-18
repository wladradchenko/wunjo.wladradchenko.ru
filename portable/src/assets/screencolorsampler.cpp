// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL

#include "screencolorsampler.hpp"

#include <QGuiApplication>
#include <QMouseEvent>
#include <QScreen>
#include <QTimer>

namespace {
QColor sample(const QRect &selection)
{
    qint64 red = 0, green = 0, blue = 0, count = 0;
    for (QScreen *screen : QGuiApplication::screens()) {
        const auto bounds = screen->geometry();
        const QRect area = bounds.intersected(selection).translated(-bounds.topLeft());
        if (area.isEmpty()) {
            continue;
        }
        const auto image = screen->grabWindow(0, area.x(), area.y(), area.width(), area.height()).toImage().convertToFormat(QImage::Format_RGB32);
        for (int y = 0; y < image.height(); ++y) {
            const auto *pixels = reinterpret_cast<const QRgb *>(image.constScanLine(y));
            for (int x = 0; x < image.width(); ++x) {
                red += qRed(pixels[x]);
                green += qGreen(pixels[x]);
                blue += qBlue(pixels[x]);
            }
        }
        count += qint64(image.width()) * image.height();
    }
    return count ? QColor(red / count, green / count, blue / count) : QColor();
}

QRect selectionRect(QPoint a, QPoint b)
{
    return QRect(QPoint(qMin(a.x(), b.x()), qMin(a.y(), b.y())), QPoint(qMax(a.x(), b.x()), qMax(a.y(), b.y())));
}
}

ScreenColorSampler::ScreenColorSampler(QObject *parent)
    : QObject(parent)
{
}

ScreenColorSampler::~ScreenColorSampler()
{
    stop();
}

bool ScreenColorSampler::available(QScreen *screen)
{
    return screen && !screen->grabWindow(0, 0, 0, 1, 1).isNull();
}

void ScreenColorSampler::start(QWindow *window)
{
    if (m_window) {
        return;
    }
    if (!window || !window->setMouseGrabEnabled(true)) {
        Q_EMIT picked({});
        return;
    }
    m_window = window;
    window->setKeyboardGrabEnabled(true);
    QGuiApplication::setOverrideCursor(Qt::CrossCursor);
    qGuiApp->installEventFilter(this);
    Q_EMIT activeChanged(true);
}

void ScreenColorSampler::releaseInput()
{
    qGuiApp->removeEventFilter(this);
    QGuiApplication::restoreOverrideCursor();
    if (m_window) {
        m_window->setMouseGrabEnabled(false);
        m_window->setKeyboardGrabEnabled(false);
    }
    m_dragging = false;
    Q_EMIT areaChanged({});
}

void ScreenColorSampler::stop()
{
    if (m_window) {
        releaseInput();
        m_window.clear();
        Q_EMIT activeChanged(false);
    }
}

bool ScreenColorSampler::eventFilter(QObject *object, QEvent *event)
{
    if (event->type() == QEvent::KeyPress || (object == m_window && event->type() == QEvent::Hide)) {
        stop();
        return event->type() == QEvent::KeyPress;
    }
    if (event->type() == QEvent::ShortcutOverride) {
        event->accept();
        return true;
    }
    if (event->type() != QEvent::MouseButtonPress && event->type() != QEvent::MouseMove && event->type() != QEvent::MouseButtonRelease) {
        return false;
    }
    auto *mouse = static_cast<QMouseEvent *>(event);
    const QPoint point = mouse->globalPosition().toPoint();
    if (event->type() == QEvent::MouseButtonPress) {
        if (mouse->button() != Qt::LeftButton) {
            stop();
            return true;
        }
        m_origin = point;
        m_dragging = true;
    } else if (event->type() == QEvent::MouseMove) {
        if (m_dragging) {
            Q_EMIT areaChanged(selectionRect(m_origin, point));
        } else {
            Q_EMIT previewChanged(sample(QRect(point, QSize(1, 1))));
        }
    } else if (m_dragging) {
        const auto area = selectionRect(m_origin, point);
        // Wait for the selection outline to disappear before reading the pixels.
        Q_EMIT areaChanged({});
        m_dragging = false;
        QTimer::singleShot(area.size() == QSize(1, 1) ? 0 : 150, this, [this, area]() {
            if (m_window) {
                const auto color = sample(area);
                stop();
                Q_EMIT picked(color);
            }
        });
    }
    return true;
}
