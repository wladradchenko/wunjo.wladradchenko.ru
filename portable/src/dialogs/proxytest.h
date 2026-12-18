// SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QElapsedTimer>
#include <QProcess>
#include <QTemporaryDir>
#include <QVariantMap>
#include <memory>

class ProxyTest : public QObject
{
    Q_OBJECT
    Q_PROPERTY(int proxyWidth MEMBER m_width CONSTANT)
    Q_PROPERTY(bool running READ running NOTIFY changed)
    Q_PROPERTY(QString message MEMBER m_message NOTIFY changed)
    Q_PROPERTY(bool warning MEMBER m_warning NOTIFY changed)
    Q_PROPERTY(int total MEMBER m_total NOTIFY changed)
    Q_PROPERTY(QVariantList results MEMBER m_results NOTIFY changed)

public:
    explicit ProxyTest(int width, QObject *parent);
    ~ProxyTest() override;
    bool running() const;
    Q_INVOKABLE void start();
    Q_INVOKABLE void cancel();

Q_SIGNALS:
    void changed();

private:
    enum class Stage { Idle, Source, Profile, Stopping };
    void startNextProfile();
    void processFinished(int code, QProcess::ExitStatus status);
    void recordResult(qint64 bytes, const QString &error);
    void finish(const QString &message, bool warning = false);

    const int m_width;
    Stage m_stage{Stage::Idle};
    int m_total{0};
    int m_failed{0};
    bool m_warning{false};
    QString m_message;
    QVariantList m_results;
    QMap<QString, QString> m_pending;
    QString m_name;
    QString m_params;
    QString m_output;
    std::unique_ptr<QTemporaryDir> m_directory;
    QElapsedTimer m_timer;
    QProcess m_process;
};
