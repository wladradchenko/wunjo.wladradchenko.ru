// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include "archivejob.h"

#include <QFutureWatcher>
#include <QUrl>

class ArchiveController : public QObject
{
    Q_OBJECT
    Q_PROPERTY(bool extracting READ extracting CONSTANT)
    Q_PROPERTY(bool busy READ busy NOTIFY changed)
    Q_PROPERTY(bool opening READ opening NOTIFY changed)
    Q_PROPERTY(bool ready READ ready NOTIFY changed)
    Q_PROPERTY(QString folder READ folder WRITE setFolder NOTIFY changed)
    Q_PROPERTY(QString message READ message NOTIFY changed)
    Q_PROPERTY(bool success READ success NOTIFY changed)
    Q_PROPERTY(QString space READ space NOTIFY changed)
    Q_PROPERTY(QString summary READ summary NOTIFY selectionChanged)
    Q_PROPERTY(QVariantList groups READ groups NOTIFY selectionChanged)
    Q_PROPERTY(int progress READ progress NOTIFY progressChanged)
    Q_PROPERTY(QString currentFile READ currentFile NOTIFY progressChanged)

public:
    explicit ArchiveController(ProjectArchive::Plan plan, QObject *parent = nullptr);
    explicit ArchiveController(const QUrl &archive, QObject *parent = nullptr);
    ~ArchiveController() override;

    bool extracting() const { return m_extracting; }
    bool busy() const { return m_busy; }
    bool opening() const { return m_opening; }
    bool ready() const { return !m_busy && !m_opening && m_problem.isEmpty() && m_enoughSpace; }
    QString folder() const { return m_job.folder; }
    void setFolder(const QString &path);
    QString message() const;
    bool success() const { return m_success; }
    QString space() const { return m_space; }
    QString summary() const;
    QVariantList groups() const { return m_job.selection.groups; }
    int progress() const { return m_success ? 100 : m_busy ? m_worker.progressValue() : 0; }
    QString currentFile() const { return m_busy ? m_worker.progressText() : QString(); }
    Q_INVOKABLE QUrl folderUrl() const;
    Q_INVOKABLE void chooseFolder(const QUrl &url);
    Q_INVOKABLE void select(bool proxyOnly, bool timelineOnly);
    Q_INVOKABLE void start(bool compressed, bool zip);
    Q_INVOKABLE void confirmOverwrite();
    Q_INVOKABLE void cancel();

Q_SIGNALS:
    void changed();
    void selectionChanged();
    void progressChanged();
    void overwriteRequested(const QString &message);
    void extracted(const QString &project);

private:
    void checkSpace();
    void launch();
    void finished();

    ProjectArchive::Plan m_plan;
    ProjectArchive::Job m_job;
    QFutureWatcher<QString> m_worker;
    bool m_extracting = false;
    bool m_busy = false;
    bool m_opening = false;
    bool m_success = false;
    bool m_enoughSpace = false;
    QString m_problem;
    QString m_result;
    QString m_space;
};
