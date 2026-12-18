// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QAction>
#include <QElapsedTimer>
#include <QPointer>
#include <QVariantList>

class RenderTask final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QAction *command READ command NOTIFY configured)
    Q_PROPERTY(QAction *activeCommand READ activeCommand NOTIFY progressChanged)
    Q_PROPERTY(QVariantList options READ options NOTIFY configured)
    Q_PROPERTY(double progress READ progress NOTIFY progressChanged)
    Q_PROPERTY(QString remaining READ remaining NOTIFY progressChanged)
    Q_PROPERTY(bool busy READ busy NOTIFY progressChanged)

public:
    RenderTask(QObject *parent, int maximum);
    void configure(QAction *command, QAction *duringTask, const QList<QAction *> &options);
    void setProgress(int value);
    QAction *command() const { return m_command; }
    QAction *activeCommand() const { return busy() ? m_duringTask : m_command; }
    QVariantList options() const { return m_options; }
    double progress() const { return double(m_value) / m_maximum; }
    QString remaining() const { return m_remaining; }
    bool busy() const { return m_elapsed.isValid(); }
    Q_INVOKABLE QString symbol(QAction *action) const;
    Q_INVOKABLE QString shortcut(QAction *action) const;

Q_SIGNALS:
    void configured();
    void progressChanged();

private:
    QString estimate(int value) const;
    QPointer<QAction> m_command;
    QPointer<QAction> m_duringTask;
    QVariantList m_options;
    QElapsedTimer m_elapsed;
    QString m_remaining;
    const int m_maximum;
    int m_value;
};
