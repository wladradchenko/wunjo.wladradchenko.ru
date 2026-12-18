// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "abstracttask.h"
#include <QProcess>
#include <functional>

// Keep the process and log reader on the worker thread. A queued read could outlive the process.
inline bool runClipJobProcess(AbstractTask &task, const QString &program, const QStringList &arguments,
                              const std::function<void(const QString &)> &readLog)
{
    QProcess process;
    process.setStandardOutputFile(QProcess::nullDevice());
    QObject::connect(&task, &AbstractTask::jobCanceled, &process, &QProcess::kill, Qt::DirectConnection);
    QObject::connect(&process, &QProcess::readyReadStandardError, &process, [&]() {
        readLog(QString::fromUtf8(process.readAllStandardError()));
    });
    process.start(program, arguments, QIODevice::ReadOnly);
    if (!process.waitForStarted()) {
        readLog(process.errorString());
        return false;
    }
    AbstractTask::setPreferredPriority(process.processId());
    return process.waitForFinished(-1) && process.exitStatus() == QProcess::NormalExit && process.exitCode() == 0;
}
