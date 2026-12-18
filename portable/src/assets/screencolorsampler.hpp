// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL

#pragma once

#include <QColor>
#include <QObject>
#include <QPointer>
#include <QWindow>

class ScreenColorSampler final : public QObject
{
    Q_OBJECT
public:
    explicit ScreenColorSampler(QObject *parent);
    ~ScreenColorSampler() override;
    static bool available(QScreen *screen);
    void start(QWindow *window);

Q_SIGNALS:
    void activeChanged(bool active);
    void areaChanged(const QRect &area);
    void previewChanged(const QColor &color);
    void picked(const QColor &color);

private:
    bool eventFilter(QObject *object, QEvent *event) override;
    void stop();
    void releaseInput();

    QPointer<QWindow> m_window;
    QPoint m_origin;
    bool m_dragging = false;
};
