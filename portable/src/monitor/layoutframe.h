// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "videowidget.h"
#include <QPainter>
#include <QQuickPaintedItem>
#include <QtQml/qqmlregistration.h>

// Keep the last picture behind the native WindowContainer during a dock
// restore. The live window covers it as soon as its first frame is ready.
class LayoutFrame : public QQuickPaintedItem
{
    Q_OBJECT
    QML_ELEMENT

public:
    LayoutFrame()
    {
        setVisible(false);
        m_expiry.setSingleShot(true);
        connect(&m_expiry, &QTimer::timeout, this, [this] {
            setVisible(false);
            m_picture = {};
        });
    }

    Q_INVOKABLE void capture(QQuickWindow *window)
    {
        auto *video = qobject_cast<VideoWidget *>(window);
        if (!video) {
            return;
        }
        m_picture = video->image();
        m_displaySize = video->displayRect().size();
        if (m_displaySize.isEmpty()) {
            m_displaySize = m_picture.size();
        }
        setVisible(!m_picture.isNull());
        update();
        // The native child covers this item on its first swap. Also release
        // the buffer if the window is minimized or its dock disappears.
        m_expiry.start(500);
    }

    void paint(QPainter *painter) override
    {
        QRectF target(QPointF(), m_displaySize.scaled(size().toSize(), Qt::KeepAspectRatio));
        target.moveCenter(boundingRect().center());
        painter->setRenderHint(QPainter::SmoothPixmapTransform);
        painter->drawImage(target, m_picture);
    }

private:
    QImage m_picture;
    QSize m_displaySize;
    QTimer m_expiry;
};
