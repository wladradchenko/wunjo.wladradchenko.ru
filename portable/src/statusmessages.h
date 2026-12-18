// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "definitions.h"

#include <QList>
#include <QObject>
#include <QTimer>

class StatusMessages final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QString text READ text NOTIFY messageChanged)
    Q_PROPERTY(QString selection MEMBER m_selection NOTIFY selectionChanged)
    Q_PROPERTY(QString keys READ keys NOTIFY keysChanged)
    Q_PROPERTY(bool processing READ processing NOTIFY messageChanged)
    Q_PROPERTY(bool persistent READ persistent NOTIFY messageChanged)
    Q_PROPERTY(bool error READ error NOTIFY messageChanged)
    Q_PROPERTY(bool completed READ completed NOTIFY messageChanged)
    Q_PROPERTY(bool information READ information NOTIFY messageChanged)
    Q_PROPERTY(int progress READ progress NOTIFY progressChanged)
    Q_PROPERTY(bool canStop READ canStop NOTIFY progressChanged)

public:
    explicit StatusMessages(QObject *parent = nullptr);
    QString text() const { return m_current.type == DefaultMessage ? m_tooltip : m_current.text; }
    QString keys() const { return m_temporaryKeys.isEmpty() ? m_keys : m_temporaryKeys; }
    bool processing() const { return m_current.type == ProcessingJobMessage; }
    bool persistent() const { return m_current.type == MltError; }
    bool error() const { return m_current.type == ErrorMessage; }
    bool completed() const { return m_current.type == OperationCompletedMessage; }
    bool information() const { return m_current.type == InformationMessage; }
    int progress() const { return m_progress; }
    bool canStop() const { return processing() && m_interruptible; }

    void setMessage(const QString &text, MessageType type = DefaultMessage, int timeoutMS = 0);
    void setProgressMessage(const QString &text, MessageType type, int progress, bool allowInterrupt);
    void setSelectionMessage(const QString &text);
    void setKeyMap(const QString &text);
    void setTmpKeyMap(const QString &text);
    Q_INVOKABLE void dismiss();
    Q_INVOKABLE void stop();
    Q_INVOKABLE void activateLink(const QString &link);

Q_SIGNALS:
    void keysChanged();
    void selectionChanged();
    void messageChanged();
    void progressChanged();
    void errorReported(const QString &text);
    void monitorRequested(bool clip);
    void logRequested(const QString &details);
    void stopRequested();

private:
    struct Message
    {
        QString text;
        MessageType type{DefaultMessage};
        int timeout{0};
        bool operator==(const Message &other) const { return type == other.type && text == other.text; }
    };
    void advance();
    void updateProgress(int value, bool interruptible);

    Message m_current;
    QList<Message> m_pending;
    QTimer m_timer;
    QString m_tooltip;
    QString m_selection;
    QString m_keys;
    QString m_temporaryKeys;
    int m_progress{100};
    bool m_interruptible{false};
};
