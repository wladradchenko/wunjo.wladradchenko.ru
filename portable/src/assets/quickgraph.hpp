// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QGuiApplication>
#include <QCursor>
#include <QHoverEvent>
#include <QPalette>
#include <QQuickPaintedItem>

// The model adapter owns the item. GraphViewport provides its visual parent and size.
class QuickGraph : public QQuickPaintedItem
{
    Q_OBJECT
    Q_PROPERTY(QString hint READ hint NOTIFY hintChanged)


public:
    explicit QuickGraph(QObject *owner)
    {
        setParent(owner);
        setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton);
        setAcceptHoverEvents(true);
        setFocusPolicy(Qt::StrongFocus);
    }
    QString hint() const { return m_hint; }

Q_SIGNALS:
    void hintChanged();

protected:
    QPalette colors() const { return QGuiApplication::palette(); }
    void setHint(const QString &text)
    {
        if (m_hint != text) {
            m_hint = text;
            Q_EMIT hintChanged();
        }
    }
    virtual void pointerMove(QSinglePointEvent *event) = 0;
    void hoverMoveEvent(QHoverEvent *event) override { pointerMove(event); }
    void mouseMoveEvent(QMouseEvent *event) override { pointerMove(event); }
    void hoverLeaveEvent(QHoverEvent *) override { setHint({}); }

private:
    QString m_hint;
};
