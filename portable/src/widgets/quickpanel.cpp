// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "quickpanel.h"
#include <QQmlComponent>
#include <QQuickItem>
#include <QQuickWindow>

QuickPanel::QuickPanel(QQmlEngine *engine, QObject *parent)
    : QObject(parent)
    , m_engine(engine)
    , m_surface(qobject_cast<QQuickItem *>(parent))
{
    Q_ASSERT(m_surface);
}

void QuickPanel::setInitialProperties(const QVariantMap &properties)
{
    m_properties = properties;
}

void QuickPanel::loadFromModule(const QString &uri, const QString &name)
{
    if (auto *slot = m_surface.data()) {
        unload();
        QQmlComponent component(m_engine);
        component.loadFromModule(uri, name);
        auto *object = component.createWithInitialProperties(m_properties);
        m_root = qobject_cast<QQuickItem *>(object);
        if (!m_root) {
            delete object;
            qWarning().noquote() << component.errorString();
            return;
        }
        m_root->setParent(this);
        m_root->setParentItem(slot);
        m_root->installEventFilter(this);
        connect(m_root, &QQuickItem::visibleChanged, this, &QuickPanel::updateVisibility);
        connect(m_root, &QQuickItem::windowChanged, this, &QuickPanel::watchWindow);
        connect(slot, &QObject::destroyed, m_root, &QObject::deleteLater);
        auto fit = [slot, item = m_root.data()] {
            // A temporarily embedded panel follows its visual host, not its parked dock.
            if (item->parentItem() == slot) {
                item->setSize(slot->size());
            }
        };
        connect(slot, &QQuickItem::widthChanged, m_root, fit);
        connect(slot, &QQuickItem::heightChanged, m_root, fit);
        fit();
        watchWindow(m_root->window());
    }
    m_properties.clear();
}

void QuickPanel::unload()
{
    delete m_root.data();
    watchWindow(nullptr);
}

QQuickItem *QuickPanel::rootObject() const
{
    return m_root.data();
}

bool QuickPanel::isVisible() const
{
    return m_root && m_root->isVisible();
}

void QuickPanel::watchWindow(QWindow *window)
{
    disconnect(m_windowVisibility);
    if (window) {
        m_windowVisibility = connect(window, &QWindow::visibleChanged, this, &QuickPanel::updateVisibility);
    }
    updateVisibility();
}

void QuickPanel::updateVisibility()
{
    const bool visible = isVisible() && m_root->window() && m_root->window()->isVisible();
    if (m_panelVisible != visible) {
        m_panelVisible = visible;
        Q_EMIT panelVisibilityChanged(visible);
    }
}

QObject *QuickPanel::dragSource() const
{
    return m_root.data();
}

QWindow *QuickPanel::ownerWindow() const
{
    return m_root ? m_root->window() : nullptr;
}

void QuickPanel::focusPanel(Qt::FocusReason reason)
{
    if (m_root) {
        m_root->forceActiveFocus(reason);
    }
}

bool QuickPanel::eventFilter(QObject *object, QEvent *event)
{
    if (object == m_root) {
        return handlePanelEvent(event);
    }
    return QObject::eventFilter(object, event);
}

bool QuickPanel::handlePanelEvent(QEvent *)
{
    return false;
}
