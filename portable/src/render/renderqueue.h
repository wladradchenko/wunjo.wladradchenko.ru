// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "renderrequest.h"
#include <QAbstractListModel>
#include <QElapsedTimer>
#include <optional>

// A row represents one output, including both passes of a two-pass encode.
class RenderQueue final : public QAbstractListModel
{
    Q_OBJECT
    Q_PROPERTY(bool canClean READ canClean NOTIFY statusChanged)
    Q_PROPERTY(QString errors READ errors NOTIFY errorsChanged)
public:
    explicit RenderQueue(QObject *parent);
    struct Options {
        bool openFolder{false};
        bool play{false};
        bool addToBin{false};
        QString description;
    };
    QHash<int, QByteArray> roleNames() const override;
    int rowCount(const QModelIndex &parent = {}) const override;
    QVariant data(const QModelIndex &index, int role) const override;
    bool pending(const QString &file) const;
    int waitingCount() const;
    int runningCount() const;
    bool canClean() const;
    QString errors() const { return m_errors; }
    QStringList enqueue(const std::vector<RenderRequest::RenderJob> &jobs, const Options &options, QString &error);
    void progress(const QString &file, int percent, int frame);
    void finish(const QString &file, int status, const QString &error);
    bool startWaitingOnExit();
    Q_INVOKABLE void start(int row);
    Q_INVOKABLE void abort(int row);
    Q_INVOKABLE void clean();
    Q_INVOKABLE void open(int row, const QString &action);
    Q_INVOKABLE QVariantMap shareData(int row) const;
    Q_INVOKABLE void clearErrors();

Q_SIGNALS:
    void statusChanged();
    void errorsChanged();
    void abortProcess(const QString &path);
    void drained();
    void select(int row);

private:
    enum Status { Waiting, Starting, Running, Finished, Failed, Aborted };
    struct Job {
        RenderRequest::RenderJob request;
        std::optional<RenderRequest::RenderJob> secondPass;
        Options options;
        Status status{Waiting};
        QString detail;
        int percent{0};
        int lastFrame{0};
        qint64 lastUpdate{0};
        QElapsedTimer timer;
        bool cancelRequested{false};
        bool active() const { return status == Starting || status == Running; }
        bool firstPass() const { return secondPass.has_value(); }
    };
    QList<Job> m_jobs;
    QString m_errors;
    bool m_detached{false};
    int find(const QString &path) const;
    void changed(int row);
    void remove(int row);
    void next(bool successful);
    void fail(Job &job, const QString &reason);
    void complete(const Job &job);
};
