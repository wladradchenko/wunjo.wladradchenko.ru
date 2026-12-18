// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "clipjobdialog.h"
#include <QProcess>
#include <memory>

class ClipJobOutput;

class TranscodeSession final : public ClipJobDialog
{
    Q_OBJECT
    Q_PROPERTY(bool addToProject MEMBER m_addToProject NOTIFY addToProjectChanged)
    Q_PROPERTY(bool busy MEMBER m_busy NOTIFY changed)
    Q_PROPERTY(int current MEMBER m_current NOTIFY changed)
    Q_PROPERTY(int progress MEMBER m_progress NOTIFY changed)
    Q_PROPERTY(QString log MEMBER m_log NOTIFY changed)
    Q_PROPERTY(QString message MEMBER m_message NOTIFY changed)
    Q_PROPERTY(bool failed MEMBER m_failed NOTIFY changed)

public:
    explicit TranscodeSession(const QStringList &files, const QString &params = {}, const QString &description = {}, bool automatic = false,
                              const QStringList &postParams = {});
    ~TranscodeSession() override;
    Q_INVOKABLE QString suggestedPath(const QString &input, const QString &params) const;
    Q_INVOKABLE void start(const QString &source, const QString &destination, const QString &params);
    Q_INVOKABLE void overwrite(bool confirmed);
    Q_INVOKABLE void abort();

Q_SIGNALS:
    void changed();
    void addToProjectChanged();
    void confirmOverwrite(const QString &path);
    void converted(const QUrl &source, const QUrl &destination);
    void completed();

private:
    void next();
    void launch(bool overwrite);
    void readProgress();
    void finished(int code, QProcess::ExitStatus status);
    void fail(const QString &message);

    std::unique_ptr<ClipJobOutput> m_pendingOutput;
    QProcess m_process;
    QStringList m_files;
    const QStringList m_postParams;
    QString m_destination;
    QString m_output;
    QStringList m_arguments;
    QString m_message;
    QString m_log;
    double m_duration{0};
    int m_progress{0};
    int m_current{-1};
    bool m_addToProject{false};
    bool m_busy{false};
    bool m_waiting{false};
    bool m_failed{false};
};
