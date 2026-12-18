// SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "sharedframe.h"
#include <QFutureWatcher>
#include "widgets/quickpanel.h"
#include <memory>

namespace Mlt {
class Filter;
}
class MonitorManager;

class AudioGraphSpectrum final : public QuickPanel
{
    Q_OBJECT
public:
    explicit AudioGraphSpectrum(MonitorManager *manager, QObject *parent = nullptr);
    ~AudioGraphSpectrum() override;
    void dockVisible(bool visible);

private Q_SLOTS:
    void activate(bool enable);

private:
    void enqueue(const SharedFrame &frame);
    void processNext();
    QVector<float> processSpectrum(const SharedFrame &frame);
    MonitorManager *m_manager;
    std::unique_ptr<Mlt::Filter> m_filter;
    QFutureWatcher<QVector<float>> m_worker;
    QList<SharedFrame> m_pending;
    bool m_busy{false};
    bool m_visible{false};
};
