// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "missingclipsmodel.h"

#include <QElapsedTimer>
#include <QFutureWatcher>
#include <QItemSelectionModel>
#include <QSet>
#include <QSortFilterProxyModel>

class MissingClipsController : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QItemSelectionModel *selection READ selection CONSTANT)
    Q_PROPERTY(QUrl folder READ folder CONSTANT)
    Q_PROPERTY(bool canEdit READ canEdit NOTIFY selectionChanged)
    Q_PROPERTY(bool canRemove READ canRemove NOTIFY selectionChanged)
    Q_PROPERTY(bool canAccept READ canAccept NOTIFY stateChanged)
    Q_PROPERTY(bool canSearch READ canSearch NOTIFY stateChanged)
    Q_PROPERTY(bool hasProxies READ hasProxies NOTIFY stateChanged)
    Q_PROPERTY(bool canRecreate READ canRecreate NOTIFY stateChanged)
    Q_PROPERTY(bool hasRemote READ hasRemote NOTIFY stateChanged)
    Q_PROPERTY(QString summary READ summary NOTIFY stateChanged)
    Q_PROPERTY(bool busy READ busy NOTIFY stateChanged)
    Q_PROPERTY(int progress READ progress NOTIFY progressChanged)

public:
    MissingClipsController(const std::vector<DocumentChecker::DocumentResource> &items, const QUrl &project);
    ~MissingClipsController() override;

    QItemSelectionModel *selection() { return &m_selection; }
    QUrl folder() const { return m_folder; }
    bool canEdit() const;
    bool canRemove() const;
    bool canAccept() const { return !m_missing && !m_busy; }
    bool canSearch() const { return m_missing || m_withProxy; }
    bool hasProxies() const { return m_proxies > 0; }
    bool canRecreate() const { return m_recoverable > 0; }
    bool hasRemote() const { return m_remote; }
    QString summary() const;
    bool busy() const { return m_busy; }
    int progress() const { return m_search.progressValue(); }

    Q_INVOKABLE void sort(int column, bool descending);
    Q_INVOKABLE void selectRows(int first, int last, bool toggle);
    Q_INVOKABLE void removeSelected();
    Q_INVOKABLE void usePlaceholders();
    Q_INVOKABLE QVariantMap editor() const;
    Q_INVOKABLE void replace(const QString &value);
    Q_INVOKABLE QString localPath(const QUrl &url) const { return url.toLocalFile(); }
    Q_INVOKABLE void search(const QUrl &folder, bool proxies);
    Q_INVOKABLE bool accept(bool recreate);

    bool accepted() const { return m_accepted; }
    QList<DocumentChecker::DocumentResource> items() const;

Q_SIGNALS:
    void stateChanged();
    void selectionChanged();
    void progressChanged();
    void searchFinished(const QString &message);

private:
    QModelIndex currentSource() const;
    void refresh();
    void finishSearch();

    const QUrl m_folder;
    MissingClipsModel m_model;
    QSortFilterProxyModel m_sorted;
    QItemSelectionModel m_selection;
    QElapsedTimer m_timer;
    QFutureWatcher<QMap<int, QString>> m_search;
    QSet<QString> m_unavailable;
    int m_missing = 0;
    int m_withProxy = 0;
    int m_proxies = 0;
    int m_recoverable = 0;
    int m_removed = 0;
    int m_placeholders = 0;
    bool m_remote = false;
    bool m_busy = false;
    bool m_accepted = false;
    bool m_recreate = false;
};
