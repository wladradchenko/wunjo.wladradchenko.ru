/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#pragma once

#include "pythoninterfaces/abstractpythoninterface.h"

#include <QElapsedTimer>
#include <QFutureWatcher>
#include <QTimer>
#include <QVariantMap>
#include <memory>

class PluginEnvironmentSettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap state READ state NOTIFY changed)
    Q_PROPERTY(QString log READ log NOTIFY logChanged)

public:
    PluginEnvironmentSettings(std::unique_ptr<AbstractPythonInterface> pythonInterface, bool hasDependencies, QObject *parent = nullptr);
    ~PluginEnvironmentSettings() override;
    QVariantMap state() const;
    QString log() const;
    void activate();
    bool busy() const;
    AbstractPythonInterface *pythonInterface() const { return m_interface.get(); }
    void installRequirements(const QString &absolutePath);

    Q_INVOKABLE void check();
    Q_INVOKABLE void install();
    Q_INVOKABLE void cancel();
    Q_INVOKABLE void uninstall();

Q_SIGNALS:
    void changed();
    void logChanged();
    void ready();

private:
    enum class Operation { Idle, Checking, Installing };
    void beginInstall(const QString &message);
    void finish(const QString &message, bool warning = false);
    void progress();
    void appendLog(const QString &message);
    bool hasEnvironment() const;

    std::unique_ptr<AbstractPythonInterface> m_interface;
    const bool m_hasDependencies;
    const QString m_path;
    QFutureWatcher<bool> m_check;
    QFutureWatcher<bool> m_setup;
    QTimer m_timer;
    QElapsedTimer m_elapsed;
    QString m_size;
    QString m_message;
    QString m_lastLine;
    QStringList m_log;
    Operation m_operation{Operation::Idle};
    bool m_activated{false};
    bool m_canInstall{false};
    bool m_canUpdate{false};
    bool m_ready{false};
    bool m_warning{false};
    bool m_cancelling{false};
};
