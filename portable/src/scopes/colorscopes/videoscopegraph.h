// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <KConfigGroup>
#include <QFutureWatcher>
#include <QImage>
#include <QQuickPaintedItem>

class VideoScopeGraph final : public QQuickPaintedItem
{
    Q_OBJECT
    Q_PROPERTY(QString name READ name CONSTANT)
    Q_PROPERTY(QVariantMap options READ options NOTIFY optionsChanged)
public:
    enum Kind { Histogram, Parade, Waveform, Vector };
    explicit VideoScopeGraph(Kind kind, KConfig *config = nullptr);
    QString name() const;
    QVariantMap options() const { return m_options; }
    Q_INVOKABLE void setOption(const QString &key, const QVariant &value);
    void setFrame(const QImage &frame);
    void invalidate();
    void paint(QPainter *painter) override;

Q_SIGNALS:
    void optionsChanged();
    void frameRendered();

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;

private:
    struct Result {
        QImage plot;
        int sourceWidth;
        int stride;
        int elapsed;
    };
    void schedule();
    void drawScale(QPainter &painter, QSize area) const;
    void drawVectorCursor(QPainter &painter, QRect area) const;

    const Kind m_kind;
    KConfigGroup m_group;
    QVariantMap m_options;
    QFutureWatcher<Result> m_worker;
    bool m_busy{false};
    bool m_pending{false};
    int m_stride{1};
    QImage m_frame;
    QImage m_graticule;
    Result m_result{};
    QPoint m_cursor{-1, -1};
};
