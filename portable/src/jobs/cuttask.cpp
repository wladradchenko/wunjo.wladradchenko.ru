/*
    SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "cuttask.h"
#include "clipjoboutput.h"
#include "bin/bin.h"
#include "bin/projectclip.h"
#include "bin/projectfolder.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "wunjosettings.h"
#include "mainwindow.h"
#include "project/dialogs/clipjobdialog.h"
#include "project/dialogs/projectdialog.h"
#include "utils/qstringutils.h"

#include <KLocalizedString>
#include <KMessageWidget>
#include <QObject>
#include <QPointer>
#include <QProcess>
#include <QThread>

CutTask::CutTask(const ObjectId &owner, const QString &destination, const QStringList &encodingParams, int in, int out, bool addToProject, QObject *object)
    : AbstractTask(owner, AbstractTask::CUTJOB, object)
    , m_inPoint(GenTime(in, pCore->getCurrentFps()))
    , m_outPoint(GenTime(out, pCore->getCurrentFps()))
    , m_destination(destination)
    , m_encodingParams(encodingParams)
    , m_addToProject(addToProject)
{
    m_description = i18n("Extracting zone");
}

void CutTask::start(const ObjectId &owner, int in, int out, QObject *object, bool force)
{
    auto binClip = pCore->projectItemModel()->getClipByBinID(QString::number(owner.itemId));
    if (!binClip) {
        return;
    }
    const auto type = binClip->clipType();
    if (type != ClipType::AV && type != ClipType::Audio && type != ClipType::Video) {
        return;
    }
    const QString source = binClip->url();
    QString videoCodec = binClip->codec(false);
    QString audioCodec = binClip->codec(true);
    // Check if the audio/video codecs are supported for encoding (required for the codec copy feature)
    QProcess checkProcess;
    QStringList params = {QStringLiteral("-codecs")};
    checkProcess.start(WunjoSettings::ffmpegpath(), params);
    checkProcess.waitForFinished(); // sets current thread to sleep and waits for pingProcess end
    QString output(checkProcess.readAllStandardOutput());
    QString line;
    QTextStream stream(&output);
    bool videoOk = videoCodec.isEmpty();
    bool audioOk = audioCodec.isEmpty();
    while (stream.readLineInto(&line)) {
        if (!videoOk && line.contains(videoCodec)) {
            if (line.simplified().section(QLatin1Char(' '), 0, 0).contains(QLatin1Char('E'))) {
                videoOk = true;
            }
        } else if (!audioOk && line.contains(audioCodec)) {
            if (line.simplified().section(QLatin1Char(' '), 0, 0).contains(QLatin1Char('E'))) {
                audioOk = true;
            }
        }
        if (audioOk && videoOk) {
            break;
        }
    }
    QFileInfo finfo(source);
    QDir dir = finfo.absoluteDir();
    QString inString = QString::number(int(GenTime(in, pCore->getCurrentFps()).seconds()));
    QString outString = QString::number(int(GenTime(out, pCore->getCurrentFps()).seconds()));
    QString fileName = QStringUtils::appendToFilename(finfo.fileName(), QStringLiteral("-%1-%2").arg(inString, outString));
    const QString info = i18n("Extracting %1 out of %2", Timecode::getStringTimecode(out - in, pCore->getCurrentFps(), true), binClip->getStringDuration());
    CutClipDialog dialog(dir.absoluteFilePath(fileName), info, videoCodec, audioCodec, videoOk, audioOk, source);
    ProjectDialog::exec(Core::sharedQmlEngine(), pCore->window()->editorWindow(), QStringLiteral("CutClipWindow"), &dialog);
    if (!dialog.result()) {
        return;
    }
    const auto &values = *dialog.result();
    const auto path = values.value(QStringLiteral("path")).toString();
    const bool add = values.value(QStringLiteral("add")).toBool();
    const QStringList encodingParams = QProcess::splitCommand(values.value(QStringLiteral("parameters")).toString());
    WunjoSettings::setAdd_new_clip(add);
    auto *task = new CutTask(owner, path, encodingParams, in, out, add, object);
    task->m_overwrite = values.value(QStringLiteral("overwrite")).toBool();
    // Otherwise, start a filter thread.
    task->m_isForce = force;
    pCore->taskManager.startTask(owner.itemId, task);
}

void CutTask::run()
{
    AbstractTaskDone whenFinished(m_owner.itemId, this);
    if (m_isCanceled || pCore->taskManager.isBlocked()) {
        return;
    }
    QMutexLocker lock(&m_runMutex);
    m_running = true;
    qDebug() << " + + + + + + + + STARTING STAB TASK";

    QString url;
    auto binClip = pCore->projectItemModel()->getClipByBinID(QString::number(m_owner.itemId));
    if (binClip) {
        // Filter applied on a timeline or bin clip
        url = binClip->url();
        QString folder = QStringLiteral("-1");
        auto containingFolder = std::static_pointer_cast<ProjectFolder>(binClip->parent());
        if (containingFolder) {
            folder = containingFolder->clipId();
        }
        if (url.isEmpty()) {
            QMetaObject::invokeMethod(pCore.get(), "displayBinMessage", Qt::QueuedConnection, Q_ARG(QString, i18n("No producer for this clip.")),
                                      Q_ARG(int, int(KMessageWidget::Warning)));
            return;
        }
        if (QFileInfo(m_destination) == QFileInfo(url)) {
            QMetaObject::invokeMethod(pCore.get(), "displayBinMessage", Qt::QueuedConnection, Q_ARG(QString, i18n("You cannot overwrite original clip.")),
                                      Q_ARG(int, int(KMessageWidget::Warning)));
            return;
        }
        ClipJobOutput output(m_destination, m_overwrite);
        if (output.path().isEmpty()) {
            QMetaObject::invokeMethod(pCore.get(), "displayBinMessage", Qt::QueuedConnection,
                                      Q_ARG(QString, i18n("Cannot write to file %1.", m_destination)), Q_ARG(int, int(KMessageWidget::Warning)));
            return;
        }
        const double duration = (m_outPoint - m_inPoint).seconds();
        const double durationUs = duration * 1'000'000.0;
        QStringList params = {QStringLiteral("-n"),
                              QStringLiteral("-nostats"),
                              QStringLiteral("-progress"),
                              QStringLiteral("pipe:1"),
                              QStringLiteral("-v"),
                              QStringLiteral("error"),
                              QStringLiteral("-noaccurate_seek"),
                              QStringLiteral("-ss"),
                              QString::number(m_inPoint.seconds()),
                              QStringLiteral("-i"),
                              url,
                              QStringLiteral("-t"),
                              QString::number(duration),
                              QStringLiteral("-avoid_negative_ts"),
                              QStringLiteral("make_zero"),
                              QStringLiteral("-sn"),
                              QStringLiteral("-dn"),
                              QStringLiteral("-map"),
                              QStringLiteral("0")};
        params << m_encodingParams << output.path();
        const auto reportProgress = [this, clip = QPointer<ProjectClip>(binClip.get())](int percent) {
            QMetaObject::invokeMethod(this, [this, clip, percent] {
                m_progress = percent;
                if (clip) {
                    clip->updateJobProgress();
                }
            }, Qt::QueuedConnection);
        };
        reportProgress(0);

        int lastProgress = 0;
        QProcess process;
        connect(&process, &QProcess::readyReadStandardError, &process, [&]() {
            m_logDetails.append(QString::fromUtf8(process.readAllStandardError()));
        });
        // FFmpeg reports output timestamps in microseconds on the progress pipe.
        connect(&process, &QProcess::readyReadStandardOutput, &process, [&]() {
            constexpr QByteArrayView timestampKey("out_time_us=");
            while (process.canReadLine()) {
                const QByteArray line = process.readLine();
                if (!line.startsWith(timestampKey) || durationUs <= 0) {
                    continue;
                }
                bool ok;
                const qint64 elapsed = line.sliced(timestampKey.size()).trimmed().toLongLong(&ok);
                if (!ok || elapsed <= 0) {
                    continue;
                }
                const int percent = int(qMin(99.0, 100.0 * elapsed / durationUs));
                if (percent > lastProgress) {
                    lastProgress = percent;
                    reportProgress(percent);
                }
            }
        });
        connect(this, &CutTask::jobCanceled, &process, &QProcess::kill, Qt::DirectConnection);
        qDebug() << "=== STARTING CUT JOB: " << params;
        process.start(WunjoSettings::ffmpegpath(), params, QIODevice::ReadOnly);
        const bool finished = process.waitForFinished(-1) && process.exitStatus() == QProcess::NormalExit && process.exitCode() == 0;
        if (m_isCanceled) {
            return;
        }
        if (!finished || !output.commit()) {
            QMetaObject::invokeMethod(pCore.get(), "displayBinLogMessage", Qt::QueuedConnection, Q_ARG(QString, i18n("Cut job failed.")),
                                      Q_ARG(int, int(KMessageWidget::Warning)), Q_ARG(QString, m_logDetails));
            return;
        }
        reportProgress(100);
        if (m_addToProject) {
            QMetaObject::invokeMethod(pCore->window(), "addProjectClip", Qt::QueuedConnection, Q_ARG(QString, m_destination), Q_ARG(QString, folder));
        }
    }
}
