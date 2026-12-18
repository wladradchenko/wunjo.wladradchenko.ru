// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QEvent>
#include <QPointer>
#include <QQuickItem>
#include <QQuickWindow>
#include <functional>
#include <utility>

// Child MouseAreas can consume a press before the panel root sees it.
// Follow the viewport across dock windows and use the window's scene coordinates.
class PanelPointerFilter final : public QObject
{
public:
    using Handler = std::function<bool(QEvent *)>;

    PanelPointerFilter(QQuickItem *viewport, Handler handler)
        : QObject(viewport)
        , m_viewport(viewport)
        , m_handle(std::move(handler))
    {
        connect(viewport, &QQuickItem::windowChanged, this, &PanelPointerFilter::watch);
        watch(viewport->window());
    }

private:
    void watch(QQuickWindow *window)
    {
        if (m_window) {
            m_window->removeEventFilter(this);
        }
        m_window = window;
        if (window) {
            window->installEventFilter(this);
        }
    }

    bool eventFilter(QObject *watched, QEvent *event) override
    {
        if (watched != m_window || !m_viewport || !m_viewport->isVisible() || !m_viewport->isEnabled()) {
            return false;
        }
        QPointF position;
        switch (event->type()) {
        case QEvent::MouseButtonPress:
        case QEvent::MouseButtonDblClick:
        case QEvent::MouseButtonRelease:
        case QEvent::MouseMove:
        case QEvent::Wheel:
            position = m_viewport->mapFromScene(static_cast<QSinglePointEvent *>(event)->scenePosition());
            break;
        case QEvent::ContextMenu:
            position = m_viewport->mapFromGlobal(static_cast<QContextMenuEvent *>(event)->globalPos());
            break;
        default:
            return false;
        }
        if (m_viewport->contains(position)) {
            return m_handle(event);
        }
        return false;
    }

    QPointer<QQuickItem> m_viewport;
    QPointer<QQuickWindow> m_window;
    const Handler m_handle;
};
