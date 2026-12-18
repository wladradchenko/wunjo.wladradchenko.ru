// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include <QElapsedTimer>
#include <QObject>
#include <memory>

class QWindow;

class TaskProgress final : public QObject
{
public:
    TaskProgress(QObject *parent, QWindow *owner, const QString &title);
    ~TaskProgress() override;
    void start(const QString &label = {}, int maximum = 0);
    void setValue(int value);
    void advance();
    void finish();

private:
    std::unique_ptr<QWindow> m_window;
    int m_value{0};
    QElapsedTimer m_refresh;
};
