// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>
#include <QPointer>
#include <QVariantMap>

class QQmlEngine;
class QQuickItem;
class QWindow;

// Each panel mounts its content in a Qt Quick item that follows the dock.
class QuickPanel : public QObject
{
    Q_OBJECT
public:
    explicit QuickPanel(QQmlEngine *engine, QObject *parent);
    QQuickItem *rootObject() const;
    QObject *dragSource() const;
    QWindow *ownerWindow() const;
    bool isVisible() const;
    void setInitialProperties(const QVariantMap &properties);
    void loadFromModule(const QString &uri, const QString &name);

    void unload();
    void focusPanel(Qt::FocusReason reason = Qt::OtherFocusReason);

Q_SIGNALS:
    void panelVisibilityChanged(bool visible);

protected:
    QQmlEngine *engine() const { return m_engine; }
    virtual bool handlePanelEvent(QEvent *event);

    bool eventFilter(QObject *object, QEvent *event) override;

private:
    void updateVisibility();
    void watchWindow(QWindow *window);
    QMetaObject::Connection m_windowVisibility;
    bool m_panelVisible{false};
    QQmlEngine *const m_engine;
    // A panel may be owned by its controller after mounting in a visual slot.
    QPointer<QQuickItem> m_surface;
    QPointer<QQuickItem> m_root;
    QVariantMap m_properties;
};
