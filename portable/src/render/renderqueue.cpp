// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL

#include "renderqueue.h"
#include "bin/bin.h"
#include "core.h"
#include "wunjosettings.h"
#include <KIO/OpenUrlJob>
#include <KLocalizedString>
#include <KNotification>
#include <KShell>
#include <QMimeDatabase>
#include <QProcess>
#include <QTemporaryFile>

namespace {
QString duration(qint64 seconds)
{
    const int days = int(seconds / 86400);
    const QString prefix = days ? i18np("%1 day ", "%1 days ", days) : QString();
    return prefix + QTime(0, 0).addSecs(int(seconds % 86400)).toString(QStringLiteral("hh:mm:ss"));
}

void playFile(const QUrl &url)
{
    auto *job = new KIO::OpenUrlJob(url);
    job->start();
}
}

RenderQueue::RenderQueue(QObject *parent)
    : QAbstractListModel(parent)
{
}

QHash<int, QByteArray> RenderQueue::roleNames() const
{
    return {{Qt::UserRole, "job"}};
}

int RenderQueue::rowCount(const QModelIndex &parent) const
{
    return parent.isValid() ? 0 : m_jobs.size();
}

QVariant RenderQueue::data(const QModelIndex &index, int role) const
{
    if (!checkIndex(index, CheckIndexOption::IndexIsValid) || role != Qt::UserRole) {
        return {};
    }
    const auto &job = m_jobs.at(index.row());
    const auto &request = job.request;
    QString status = job.detail;
    if (job.status == Waiting) {
        status = i18n("Waiting…");
    } else if (job.cancelRequested && job.active()) {
        status = i18n("Aborting…");
    } else if (job.status == Starting) {
        status = i18n("Starting…");
    } else if (job.status == Aborted) {
        status = i18n("Rendering aborted");
    } else if (job.status == Failed) {
        status = i18n("Rendering crashed");
    }
    if (job.active() && job.firstPass()) {
        status.prepend(i18n("First pass") + QStringLiteral("  "));
    }
    const bool done = !job.active() && job.status != Waiting;
    return QVariantMap{{"path", request.outputFile}, {"detail", status}, {"progress", job.percent}, {"extra", job.options.description},
                       {"active", job.active()}, {"waiting", job.status == Waiting}, {"finished", job.status == Finished},
                       {"failed", job.status == Failed}, {"cancelRequested", job.cancelRequested},
                       {"log", done && QFile::exists(request.outputFile + QStringLiteral(".log"))},
                       {"playlist", done && QFile::exists(request.playlistPath)}};
}

int RenderQueue::find(const QString &path) const
{
    for (int row = 0; row < m_jobs.size(); ++row) {
        const auto &job = m_jobs.at(row);
        if (job.active() && (job.request.outputPath == path || job.request.outputFile == path || (path.isEmpty() && job.status == Starting))) {
            return row;
        }
    }
    return -1;
}

bool RenderQueue::pending(const QString &file) const
{
    return std::any_of(m_jobs.cbegin(), m_jobs.cend(), [&](const Job &j) { return j.request.outputFile == file && (j.active() || j.status == Waiting); });
}

int RenderQueue::waitingCount() const
{
    return std::count_if(m_jobs.cbegin(), m_jobs.cend(), [](const Job &j) { return j.status == Waiting; });
}

int RenderQueue::runningCount() const
{
    return std::count_if(m_jobs.cbegin(), m_jobs.cend(), [](const Job &j) { return j.active(); });
}

bool RenderQueue::canClean() const
{
    return std::any_of(m_jobs.cbegin(), m_jobs.cend(), [](const Job &j) { return j.status == Finished || j.status == Aborted; });
}

void RenderQueue::changed(int row)
{
    Q_EMIT dataChanged(index(row), index(row));
    Q_EMIT statusChanged();
}

void RenderQueue::remove(int row)
{
    beginRemoveRows({}, row, row);
    m_jobs.removeAt(row);
    endRemoveRows();
}

QStringList RenderQueue::enqueue(const std::vector<RenderRequest::RenderJob> &requests, const Options &options, QString &error)
{
    QList<Job> batch;
    QSet<QString> targets;
    QStringList files;
    for (auto it = requests.cbegin(); it != requests.cend(); ++it) {
        const auto &path = it->outputFile;
        if (targets.contains(path) || pending(path)) {
            error = i18n("There is already a job writing file %1", path);
            return {};
        }
        Job item;
        item.request = *it;
        item.options = options;
        // RenderRequest emits both passes consecutively for each output.
        if (it->outputPath != path) {
            ++it;
            if (it == requests.cend() || it->outputFile != path || it->outputPath != path) {
                error = i18n("Missing second pass for %1", path);
                return {};
            }
            item.secondPass = *it;
        }
        targets.insert(path);
        files << path;
        batch.append(std::move(item));
    }
    if (batch.isEmpty()) {
        return {};
    }
    for (int row = rowCount() - 1; row >= 0; --row) {
        if (targets.contains(m_jobs.at(row).request.outputFile)) {
            remove(row);
        }
    }
    const int first = rowCount();
    beginInsertRows({}, first, first + batch.size() - 1);
    m_jobs.append(std::move(batch));
    endInsertRows();
    Q_EMIT select(first);
    next(false);
    if (m_jobs.at(first).status == Failed) {
        error = i18n("The render job could not be queued or started.");
    }
    return files;
}

void RenderQueue::next(bool successful)
{
    if (m_detached || runningCount()) {
        return;
    }
    for (int row = 0; row < m_jobs.size(); ++row) {
        if (m_jobs.at(row).status == Waiting) {
            start(row);
            if (m_jobs.at(row).active()) {
                return;
            }
            successful = false;
        }
    }
    if (successful) {
        Q_EMIT drained();
    }
}

void RenderQueue::start(int row)
{
    if (row < 0 || row >= rowCount() || m_jobs.at(row).status != Waiting || m_detached) {
        return;
    }
    Job &job = m_jobs[row];
    // First-pass callbacks use the null device as their identifier.
    if (job.firstPass() && find(job.request.outputPath) >= 0) {
        return;
    }
    QStringList args = RenderRequest::argsByJob(job.request);
    if (WunjoSettings::keepRenderLogFiles()) {
        args << QStringLiteral("--debug");
    }
    QProcess process;
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    if (!WunjoSettings::hwDecoding().isEmpty()) {
        env.insert(QStringLiteral("MLT_AVFORMAT_HWACCEL"), WunjoSettings::hwDecoding());
    }
    process.setProcessEnvironment(env);
    process.setProgram(WunjoSettings::wunjorendererpath());
    process.setArguments(args);
    if (!process.startDetached()) {
        fail(job, process.errorString());
    } else {
        job.status = Starting;
        job.timer.start();
        KNotification::event(QStringLiteral("RenderStarted"), i18n("Rendering %1 started", job.request.outputFile), QPixmap());
    }
    changed(row);
}

void RenderQueue::progress(const QString &file, int percent, int frame)
{
    const int row = find(file);
    if (row < 0) {
        return;
    }
    Job &job = m_jobs[row];
    if (job.cancelRequested) {
        Q_EMIT abortProcess(file);
    }
    const bool starting = job.status == Starting;
    job.status = Running;
    job.percent = qBound(0, percent, 100);
    const qint64 elapsed = job.timer.elapsed() / 1000;
    const auto dt = elapsed - job.lastUpdate;
    if (dt > 0 && job.percent > 0) {
        job.detail = i18n("Remaining time %1", duration(elapsed * (100 - job.percent) / job.percent));
        if (frame > job.lastFrame) {
            job.detail += i18n(" (frame %1 @ %2 fps)", frame, (frame - job.lastFrame) / dt);
        }
        job.lastUpdate = elapsed;
        job.lastFrame = frame;
    } else if (starting) {
        job.detail = i18n("Rendering");
    }
    Q_EMIT dataChanged(index(row), index(row));
}

void RenderQueue::fail(Job &job, const QString &reason)
{
    job.status = Failed;
    m_errors.append(i18n("Rendering of %1 crashed", job.request.outputFile) + QLatin1Char('\n') + reason + QLatin1Char('\n'));
    Q_EMIT errorsChanged();
}

void RenderQueue::clearErrors()
{
    m_errors.clear();
    Q_EMIT errorsChanged();
}

void RenderQueue::complete(const Job &job)
{
    const auto url = QUrl::fromLocalFile(job.request.outputFile);
    auto *notification = new KNotification(QStringLiteral("RenderFinished"));
    notification->setText(i18n("Rendering of %1 finished in %2", job.request.outputFile, duration(job.timer.elapsed() / 1000)));
    notification->setUrls({url});
    notification->sendEvent();
    if (!QFile::exists(job.request.outputFile)) {
        return;
    }
    if (job.options.openFolder) {
        pCore->highlightFileInExplorer({url});
    }
    if (job.options.play) {
        playFile(url);
    }
    if (job.options.addToBin) {
        pCore->activeBin()->slotAddClipToProject(url);
    }
}

void RenderQueue::finish(const QString &file, int status, const QString &error)
{
    const int row = find(file);
    if (row < 0) {
        return;
    }
    Job &job = m_jobs[row];
    if (status == -3 || (job.cancelRequested && job.firstPass())) {
        job.status = Aborted;
    } else if (status == -1 && job.firstPass()) {
        job.request = std::move(*job.secondPass);
        job.secondPass.reset();
        job.status = Waiting;
        job.percent = 0;
        job.lastUpdate = 0;
        job.lastFrame = 0;
        start(row);
        if (job.active()) {
            return;
        }
    } else if (status == -1) {
        job.status = Finished;
        job.percent = 100;
        job.detail = i18n("Rendering finished in %1", duration(job.timer.elapsed() / 1000));
        complete(job);
    } else {
        fail(job, error);
    }
    changed(row);
    next(job.status == Finished);
}

void RenderQueue::abort(int row)
{
    if (row < 0 || row >= rowCount()) {
        return;
    }
    Job &job = m_jobs[row];
    if (job.active()) {
        job.cancelRequested = true;
        Q_EMIT abortProcess(job.request.outputPath);
        changed(row);
    } else {
        remove(row);
        Q_EMIT statusChanged();
        next(false);
    }
}

void RenderQueue::clean()
{
    for (int row = rowCount() - 1; row >= 0; --row) {
        if (m_jobs.at(row).status == Finished || m_jobs.at(row).status == Aborted) {
            remove(row);
        }
    }
    Q_EMIT statusChanged();
}

QVariantMap RenderQueue::shareData(int row) const
{
    if (row < 0 || row >= rowCount() || m_jobs.at(row).status != Finished) {
        return {};
    }
    const auto &path = m_jobs.at(row).request.outputFile;
    return {{"mimeType", QMimeDatabase().mimeTypeForFile(path).name()}, {"urls", QStringList{QUrl::fromLocalFile(path).toString()}}};
}

void RenderQueue::open(int row, const QString &action)
{
    if (row < 0 || row >= rowCount()) {
        return;
    }
    const auto &job = m_jobs.at(row);
    const QUrl url = QUrl::fromLocalFile(job.request.outputFile);
    if (action == "log") {
        playFile(QUrl::fromLocalFile(job.request.outputFile + QStringLiteral(".log")));
    } else if (action == "playlist") {
        playFile(QUrl::fromLocalFile(job.request.playlistPath));
    } else if (job.status == Finished) {
        if (action == "bin") {
            pCore->activeBin()->slotAddClipToProject(url);
        } else if (action == "folder") {
            pCore->highlightFileInExplorer({url});
        } else if (action == "play") {
            playFile(url);
        }
    }
}

bool RenderQueue::startWaitingOnExit()
{
#ifdef Q_OS_WIN
    QTemporaryFile file(QDir::temp().filePath(QStringLiteral("wunjo-XXXXXX.bat")));
#else
    QTemporaryFile file(QDir::temp().filePath(QStringLiteral("wunjo-XXXXXX.sh")));
#endif
    if (!file.open()) {
        return false;
    }
    QTextStream out(&file);
#ifndef Q_OS_WIN
    out << "#!/bin/sh\n";
#endif
    for (const auto &job : std::as_const(m_jobs)) {
        if (job.status == Waiting) {
            const auto command = [](const RenderRequest::RenderJob &request) {
                return KShell::joinArgs(QStringList{WunjoSettings::wunjorendererpath()} + RenderRequest::argsByJob(request, false));
            };
            out << command(job.request);
            if (job.firstPass()) {
                out << " && " << command(*job.secondPass);
            }
            out << '\n';
        }
    }
#ifdef Q_OS_WIN
    out << "del \"%~f0\"\n";
#else
    out << "rm -- \"$0\"\n";
#endif
    out.flush();
    if (file.error() != QFile::NoError || !file.setPermissions(QFile::ReadOwner | QFile::WriteOwner | QFile::ExeOwner)) {
        return false;
    }
    file.close();
#ifdef Q_OS_WIN
    m_detached = QProcess::startDetached(QStringLiteral("cmd.exe"), {QStringLiteral("/c"), file.fileName()});
#else
    m_detached = QProcess::startDetached(QStringLiteral("/bin/sh"), {file.fileName()});
#endif
    file.setAutoRemove(!m_detached);
    return m_detached;
}
