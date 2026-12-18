// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QDateTime>
#include <QItemSelectionModel>
#include <QStandardItemModel>
#include <QVariantMap>

class ProjectCache;
class WunjoDoc;

class CacheManager : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QItemSelectionModel *selection READ selection CONSTANT)
    Q_PROPERTY(QVariantMap report READ report NOTIFY changed)
    Q_PROPERTY(quint64 selectedBytes READ selectedBytes NOTIFY selectionChanged)
    Q_PROPERTY(int months READ months WRITE setMonths NOTIFY monthsChanged)
    Q_PROPERTY(bool scanning READ scanning NOTIFY changed)

public:
    CacheManager(WunjoDoc *doc, ProjectCache *project, QObject *parent = nullptr);
    QItemSelectionModel *selection() { return &m_selection; }
    QVariantMap report() const { return m_report; }
    quint64 selectedBytes() const;
    int months() const;
    void setMonths(int value);
    bool scanning() const { return m_scanning; }

    Q_INVOKABLE void refresh();
    Q_INVOKABLE void selectAll();
    Q_INVOKABLE void selectRows(int anchor, int row, bool toggle);
    Q_INVOKABLE void sort(int column, bool descending);
    Q_INVOKABLE void openFolder(int row) const;
    Q_INVOKABLE void openStorage(const QString &category) const;
    Q_INVOKABLE QString formatSize(quint64 bytes) const;
    Q_INVOKABLE QVariantMap prepareFolders(bool selectedOnly);
    Q_INVOKABLE QVariantMap prepareFiles(const QString &category, bool oldOnly);
    Q_INVOKABLE QString removeConfirmed();
    Q_INVOKABLE void cancel() { m_pending = {}; }

Q_SIGNALS:
    void changed();
    void selectionChanged();
    void monthsChanged();

private:
    struct Removal {
        QString path;
        struct Entry {
            QString name;
            QDateTime modified;
            bool directory;
        };
        QList<Entry> entries;
        bool folders = false;
    };
    ProjectCache *m_project;
    QStandardItemModel m_folders;
    QItemSelectionModel m_selection{&m_folders};
    QString m_root;
    QString m_backup;
    QString m_proxy;
    QVariantMap m_report;
    Removal m_pending;
    int m_column = 0;
    bool m_descending = true;
    bool m_scanning = false;
};
