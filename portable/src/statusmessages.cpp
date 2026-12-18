// SPDX-FileCopyrightText: 2006 Peter Penz <peter.penz@gmx.at>
// SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-FileCopyrightText: 2012 Simon A. Eugster <simon.eu@gmail.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "statusmessages.h"

#include <QUrl>

StatusMessages::StatusMessages(QObject *parent)
    : QObject(parent)
{
    m_timer.setSingleShot(true);
    connect(&m_timer, &QTimer::timeout, this, &StatusMessages::advance);
}

void StatusMessages::setKeyMap(const QString &text)
{
    m_keys = text;
    m_temporaryKeys.clear();
    Q_EMIT keysChanged();
}

void StatusMessages::setTmpKeyMap(const QString &text)
{
    m_temporaryKeys = text;
    Q_EMIT keysChanged();
}

void StatusMessages::setSelectionMessage(const QString &text)
{
    m_selection = text;
    Q_EMIT selectionChanged();
}

void StatusMessages::updateProgress(int value, bool interruptible)
{
    m_progress = qBound(0, value, 100);
    m_interruptible = interruptible && m_progress < 100;
    Q_EMIT progressChanged();
}

void StatusMessages::setProgressMessage(const QString &text, MessageType type, int progress, bool allowInterrupt)
{
    if (type == ProcessingJobMessage) {
        updateProgress(progress, allowInterrupt);
        if (progress >= 100) {
            setMessage({}, OperationCompletedMessage);
            return;
        }
    }
    setMessage(text, type);
}

void StatusMessages::setMessage(const QString &text, MessageType type, int timeoutMS)
{
    if (type == TooltipMessage) {
        m_tooltip = text;
        if (m_current.type == DefaultMessage) {
            Q_EMIT messageChanged();
        }
        return;
    }

    const Message message{text, type, qMax(4000, timeoutMS)};
    const bool job = type == ProcessingJobMessage || type == OperationCompletedMessage;
    if (job) {
        if (processing() && message == m_current) {
            return;
        }
        if (type == OperationCompletedMessage) {
            updateProgress(100, false);
        }
        // A job supersedes stale hints, but never a pending error.
        m_pending.removeIf([](const Message &item) { return item.type != MltError && item.type != ErrorMessage; });
    }
    if (message == m_current || m_pending.contains(message)) {
        return;
    }

    if (type == MltError || type == ErrorMessage) {
        // Retain unacknowledged errors and the current job across transient notifications.
        m_pending.removeIf([](const Message &item) { return item.type != MltError && item.type != ProcessingJobMessage; });
        if (processing() && m_progress < 100 && m_pending.isEmpty()) {
            m_pending.append(m_current);
        }
        m_pending.prepend(message);
        if (type == MltError) {
            Q_EMIT errorReported(text);
        }
    } else {
        m_pending.append(message);
        if (!job && (m_timer.isActive() || processing())) {
            return;
        }
    }
    if (persistent()) {
        return;
    }
    const int delay = error() ? 800 : 0;
    if (!m_timer.isActive() || m_timer.remainingTime() > delay) {
        m_timer.start(delay);
    }
}

void StatusMessages::advance()
{
    m_current = m_pending.isEmpty() ? Message{} : m_pending.takeFirst();
    if (completed() && m_current.text.isEmpty()) {
        m_current = m_pending.isEmpty() ? Message{} : m_pending.takeFirst();
    }
    if (!persistent() && !processing() && (m_current.type != DefaultMessage || !m_pending.isEmpty())) {
        m_timer.start(m_current.timeout);
    }
    Q_EMIT messageChanged();
    Q_EMIT progressChanged();
}

void StatusMessages::dismiss()
{
    if (persistent()) {
        advance();
    }
}

void StatusMessages::stop()
{
    if (canStop()) {
        updateProgress(m_progress, false);
        Q_EMIT stopRequested();
    }
}

void StatusMessages::activateLink(const QString &link)
{
    if (link == QLatin1String("#projectmonitor") || link == QLatin1String("#clipmonitor")) {
        Q_EMIT monitorRequested(link == QLatin1String("#clipmonitor"));
    } else {
        Q_EMIT logRequested(QUrl::fromPercentEncoding(link.toUtf8()));
    }
}
