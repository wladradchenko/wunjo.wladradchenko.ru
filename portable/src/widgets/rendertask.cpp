// SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "rendertask.h"

#include <KLocalizedString>
#include <QIcon>

RenderTask::RenderTask(QObject *parent, int maximum)
    : QObject(parent)
    , m_maximum(qMax(1, maximum))
    , m_value(m_maximum)
{
}

void RenderTask::configure(QAction *command, QAction *duringTask, const QList<QAction *> &options)
{
    m_command = command;
    m_duringTask = duringTask;
    m_options.clear();
    for (auto *action : options) {
        // A separator is an empty entry, never a null QObject in the delegate model.
        QVariantMap entry;
        if (action) {
            entry.insert(QStringLiteral("action"), QVariant::fromValue(action));
        }
        m_options.append(entry);
    }
    Q_EMIT configured();
    Q_EMIT progressChanged();
}

QString RenderTask::symbol(QAction *action) const
{
    return action ? action->icon().name() : QString();
}

QString RenderTask::estimate(int value) const
{
    const qint64 seconds = m_elapsed.elapsed() * (m_maximum - value) / value / 1000;
    if (seconds < 60) {
        return i18nc("s as seconds", "%1s", seconds);
    }
    if (seconds < 3600) {
        return i18nc("m as minutes", "%1m", seconds / 60);
    }
    return i18nc("h as hours", "%1h", qMin<qint64>(99, seconds / 3600));
}

void RenderTask::setProgress(int value)
{
    m_value = qBound(-1, value, m_maximum);
    m_remaining.clear();
    if (m_value < 0 || m_value == m_maximum) {
        m_elapsed.invalidate();
    } else if (!busy() || m_value == 0) {
        m_elapsed.start();
    } else {
        m_remaining = estimate(m_value);
    }
    Q_EMIT progressChanged();
}

QString RenderTask::shortcut(QAction *action) const
{
    return action ? action->shortcut().toString(QKeySequence::NativeText) : QString();
}
