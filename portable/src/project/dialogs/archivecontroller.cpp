// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "archivecontroller.h"

#include <KIO/Global>
#include <KLocalizedString>
#include <QDir>
#include <QDomDocument>
#include <QStorageInfo>
#include <QtConcurrent/QtConcurrentRun>

using namespace Qt::StringLiterals;
using namespace ProjectArchive;

ArchiveController::ArchiveController(Plan plan, QObject *parent)
    : QObject(parent)
    , m_plan(std::move(plan))
{
    m_job.source = m_plan.sourceProject;
    m_job.xml = m_plan.xml;
    m_job.folder = QDir::homePath();
    QDomDocument doc;
    if (!doc.setContent(m_plan.xml) || doc.elementsByTagName(u"track"_s).isEmpty() || !m_plan.xml.contains(u"wunjo:docproperties.version")) {
        m_problem = i18n("There was an error processing project file");
    } else if (m_plan.modified || !QFileInfo(m_job.source).isFile()) {
        m_problem = i18n("Please save your project before archiving");
    }
    select(false, false);
}

ArchiveController::ArchiveController(const QUrl &archive, QObject *parent)
    : QObject(parent)
    , m_extracting(true)
    , m_opening(true)
{
    m_job.source = archive.toLocalFile();
    m_job.folder = QDir::homePath();
    auto *reader = new QFutureWatcher<Contents>(this);
    connect(reader, &QFutureWatcherBase::finished, this, [this, reader] {
        m_job.contents = reader->result();
        reader->deleteLater();
        m_problem = m_job.contents.error;
        m_opening = false;
        checkSpace();
    });
    reader->setFuture(QtConcurrent::run(Job::inspect, m_job.source));
}

ArchiveController::~ArchiveController()
{
    if (m_busy) {
        m_worker.cancel();
        m_worker.waitForFinished();
    }
}

QString ArchiveController::message() const
{
    if (!m_problem.isEmpty()) {
        return m_problem;
    }
    if (!m_result.isEmpty()) {
        return m_result;
    }
    if (m_job.selection.missing) {
        return i18np("You have %1 missing clip in your project.", "You have %1 missing clips in your project.", m_job.selection.missing);
    }
    return {};
}

QString ArchiveController::summary() const
{
    const auto &selection = m_job.selection;
    return i18np("%1 file to archive, requires %2", "%1 files to archive, requires %2", selection.files.size(), KIO::convertSize(selection.bytes));
}

QUrl ArchiveController::folderUrl() const
{
    return QUrl::fromLocalFile(m_job.folder);
}

void ArchiveController::chooseFolder(const QUrl &url)
{
    if (url.isLocalFile()) {
        setFolder(url.toLocalFile());
    }
}

void ArchiveController::setFolder(const QString &path)
{
    if (!m_busy && m_job.folder != path) {
        m_job.folder = path;
        checkSpace();
    }
}

void ArchiveController::select(bool proxyOnly, bool timelineOnly)
{
    if (m_busy || m_extracting) {
        return;
    }
    m_job.selection = m_plan.select(proxyOnly, timelineOnly);
    Q_EMIT selectionChanged();
    checkSpace();
}

void ArchiveController::checkSpace()
{
    m_success = false;
    m_result.clear();
    m_job.overwrite.clear();
    const QFileInfo dir(m_job.folder);
    const qint64 free = dir.isAbsolute() && dir.isDir() && dir.isWritable() ? QStorageInfo(dir.absoluteFilePath()).bytesAvailable() : -1;
    m_enoughSpace = free > (m_extracting ? m_job.contents.bytes : m_job.selection.bytes);
    if (free < 0) {
        m_space = i18n("Choose a writable local folder.");
    } else {
        m_space = m_enoughSpace ? i18n("Available space on drive: %1", KIO::convertSize(free))
                                : i18n("Not enough space on drive, free space: %1", KIO::convertSize(free));
    }
    Q_EMIT changed();
    Q_EMIT progressChanged();
}

void ArchiveController::start(bool compressed, bool zip)
{
    if (m_busy || m_opening) {
        return;
    }
    checkSpace();
    if (!ready()) {
        return;
    }
    m_job.format = !compressed ? Format::Folder : zip ? Format::Zip : Format::TarGz;
    const QDir destination(folder());
    const auto paths = m_job.outputs();
    for (const auto &path : paths) {
        if (destination.exists(path)) {
            m_job.overwrite.insert(path);
        }
    }
    if (!m_job.overwrite.isEmpty()) {
        Q_EMIT overwriteRequested(i18n("The following files already exist. Do you want to overwrite them?") + u"\n\n"_s + m_job.overwrite.values().join(u'\n'));
        return;
    }
    launch();
}

void ArchiveController::confirmOverwrite()
{
    if (ready() && !m_job.overwrite.isEmpty()) {
        launch();
    }
}

void ArchiveController::launch()
{
    m_busy = true;
    connect(&m_worker, &QFutureWatcherBase::progressValueChanged, this, &ArchiveController::progressChanged, Qt::UniqueConnection);
    connect(&m_worker, &QFutureWatcherBase::progressTextChanged, this, &ArchiveController::progressChanged, Qt::UniqueConnection);
    connect(&m_worker, &QFutureWatcherBase::finished, this, &ArchiveController::finished, Qt::UniqueConnection);
    m_worker.setFuture(QtConcurrent::run([job = m_job](QPromise<QString> &promise) {
        promise.addResult(job.run(promise));
    }));
    Q_EMIT changed();
    Q_EMIT progressChanged();
}

void ArchiveController::cancel()
{
    if (m_busy && m_worker.isRunning()) {
        m_worker.cancel();
    }
}

void ArchiveController::finished()
{
    m_busy = false;
    checkSpace();
    if (m_worker.isCanceled()) {
        m_result = m_extracting ? i18n("Extraction canceled.") : i18n("Archiving cancelled.");
    } else {
        m_result = m_worker.result();
        m_success = m_result.isEmpty();
        if (m_success) {
            m_result = m_extracting ? i18n("Ready") : i18n("Project was successfully archived.\n%1", QDir(folder()).filePath(m_job.target()));
        }
    }
    Q_EMIT changed();
    Q_EMIT progressChanged();
    if (m_extracting && m_success) {
        Q_EMIT extracted(QDir(folder()).filePath(m_job.target()));
    }
}
