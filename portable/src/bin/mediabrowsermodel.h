/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */

#pragma once

#include <KFileItem>
#include <QAbstractListModel>
#include <QSet>

class KDirModel;
class KDirSortFilterProxyModel;

class MediaBrowserModel : public QAbstractListModel
{
    Q_OBJECT

public:
    explicit MediaBrowserModel(QObject *parent = nullptr);
    int rowCount(const QModelIndex &parent = {}) const override;
    QVariant data(const QModelIndex &index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;

    KDirModel *directory() const { return m_directory; }
    KDirSortFilterProxyModel *sorting() const { return m_sort; }
    KFileItem item(int row) const;
    KFileItem item(const QUrl &url) const;
    KFileItemList selectedItems() const;
    QUrl currentUrl() const { return m_current; }
    static QByteArray imageKey(const QUrl &url);

    void updateIcon(const QUrl &url);
    void refreshIcons();
    void clear();
    void setTreeMode(bool treeMode);
    void toggleExpanded(int row);
    void select(int row, Qt::KeyboardModifiers modifiers = Qt::NoModifier, bool preserveSelection = false);
    void select(const QUrl &url);
    void selectAll();
    void reveal(const QUrl &url);

Q_SIGNALS:
    void selectionChanged();
    void currentRowChanged(int row);

private:
    enum Role { Name = Qt::UserRole + 1, Url, Directory, Size, Modified, Type, Depth, Expanded, Selected, ImageKey, Revision, Timestamp };
    struct Row {
        QPersistentModelIndex index;
        int depth;
    };

    void scheduleRefresh();
    void refresh();
    void appendRows(const QModelIndex &parent, int depth);
    int rowForUrl(const QUrl &url) const;
    void setSelection(const QSet<QUrl> &selection, const QUrl &current);

    KDirModel *const m_directory;
    KDirSortFilterProxyModel *const m_sort;
    QList<Row> m_rows;
    QHash<QPersistentModelIndex, int> m_rowNumbers;
    QSet<QUrl> m_selected;
    QSet<QUrl> m_expanded;
    QUrl m_current;
    QUrl m_anchor;
    QUrl m_revealUrl;
    QHash<QUrl, int> m_iconRevisions;
    int m_revision{0};
    bool m_treeMode{false};
    bool m_refreshScheduled{false};
};
