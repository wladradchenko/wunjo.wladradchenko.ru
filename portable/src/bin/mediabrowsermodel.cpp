/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */

#include "mediabrowsermodel.h"

#include <KDirLister>
#include <KDirModel>
#include <KDirSortFilterProxyModel>
#include <QTimer>

MediaBrowserModel::MediaBrowserModel(QObject *parent)
    : QAbstractListModel(parent)
    , m_directory(new KDirModel(this))
    , m_sort(new KDirSortFilterProxyModel(this))
{
    m_sort->setSourceModel(m_directory);
    connect(m_sort, &QAbstractItemModel::rowsInserted, this, &MediaBrowserModel::scheduleRefresh);
    connect(m_sort, &QAbstractItemModel::rowsRemoved, this, &MediaBrowserModel::scheduleRefresh);
    connect(m_sort, &QAbstractItemModel::modelReset, this, &MediaBrowserModel::scheduleRefresh);
    connect(m_sort, &QAbstractItemModel::layoutChanged, this, &MediaBrowserModel::scheduleRefresh);
    connect(m_sort, &QAbstractItemModel::dataChanged, this, [this](const QModelIndex &first, const QModelIndex &last) {
        for (int row = first.row(); row <= last.row(); ++row) {
            const auto viewRow = m_rowNumbers.value(first.sibling(row, 0), -1);
            if (viewRow >= 0) {
                Q_EMIT dataChanged(index(viewRow), index(viewRow));
            }
        }
    });
}

int MediaBrowserModel::rowCount(const QModelIndex &parent) const
{
    return parent.isValid() ? 0 : m_rows.size();
}

QHash<int, QByteArray> MediaBrowserModel::roleNames() const
{
    return {{Name, "entryName"}, {Url, "entryUrl"}, {Directory, "folder"}, {Size, "entrySize"}, {Modified, "entryDate"},
            {Type, "entryType"}, {Depth, "depth"}, {Expanded, "expanded"}, {Selected, "selected"}, {ImageKey, "imageKey"}, {Revision, "revision"},
            {Timestamp, "entryTimestamp"}};
}

QVariant MediaBrowserModel::data(const QModelIndex &index, int role) const
{
    const auto file = item(index.row());
    if (file.isNull()) {
        return {};
    }
    const auto url = file.url();
    const auto &row = m_rows.at(index.row());
    switch (role) {
    case Name: return file.text();
    case Url: return url;
    case Directory: return file.isDir();
    case Size: return QModelIndex(row.index).siblingAtColumn(KDirModel::Size).data();
    case Modified: return QModelIndex(row.index).siblingAtColumn(KDirModel::ModifiedTime).data();
    case Type: return QModelIndex(row.index).siblingAtColumn(KDirModel::Type).data();
    case Depth: return row.depth;
    case Expanded: return m_expanded.contains(url);
    case Selected: return m_selected.contains(url);
    case ImageKey: return QString::fromLatin1(imageKey(url));
    case Revision: return m_revision + m_iconRevisions.value(url);
    case Timestamp: return file.timeString();
    }
    return {};
}

KFileItem MediaBrowserModel::item(int row) const
{
    return row >= 0 && row < m_rows.size() ? m_directory->itemForIndex(m_sort->mapToSource(m_rows.at(row).index)) : KFileItem();
}

KFileItem MediaBrowserModel::item(const QUrl &url) const
{
    const auto index = m_directory->indexForUrl(url);
    return index.isValid() ? m_directory->itemForIndex(index) : KFileItem();
}

KFileItemList MediaBrowserModel::selectedItems() const
{
    KFileItemList result;
    if (m_selected.contains(m_current)) {
        const auto current = item(m_current);
        if (!current.isNull()) {
            result.append(current);
        }
    }
    for (const auto &row : m_rows) {
        const auto file = m_directory->itemForIndex(m_sort->mapToSource(row.index));
        if (file.url() != m_current && m_selected.contains(file.url())) {
            result.append(file);
        }
    }
    return result;
}

QByteArray MediaBrowserModel::imageKey(const QUrl &url)
{
    return url.toEncoded().toBase64(QByteArray::Base64UrlEncoding | QByteArray::OmitTrailingEquals);
}

void MediaBrowserModel::updateIcon(const QUrl &url)
{
    ++m_iconRevisions[url];
    const int row = rowForUrl(url);
    if (row >= 0) {
        Q_EMIT dataChanged(index(row), index(row), {Revision});
    }
}

void MediaBrowserModel::refreshIcons()
{
    ++m_revision;
    if (!m_rows.isEmpty()) {
        Q_EMIT dataChanged(index(0), index(m_rows.size() - 1), {Revision});
    }
}

void MediaBrowserModel::clear()
{
    m_expanded.clear();
    m_iconRevisions.clear();
    m_anchor = QUrl();
    m_revealUrl = QUrl();
    setSelection({}, {});
}

void MediaBrowserModel::setTreeMode(bool treeMode)
{
    if (m_treeMode != treeMode) {
        m_treeMode = treeMode;
        refresh();
    }
}

void MediaBrowserModel::toggleExpanded(int row)
{
    const auto file = item(row);
    if (!m_treeMode || !file.isDir()) {
        return;
    }
    if (!m_expanded.remove(file.url())) {
        m_expanded.insert(file.url());
        const QModelIndex parent = m_rows.at(row).index;
        if (m_sort->canFetchMore(parent)) {
            m_sort->fetchMore(parent);
        }
    }
    refresh();
}

void MediaBrowserModel::select(int row, Qt::KeyboardModifiers modifiers, bool preserveSelection)
{
    const auto url = item(row).url();
    if (url.isEmpty()) {
        setSelection({}, {});
        return;
    }
    auto selection = m_selected;
    if (!preserveSelection || !selection.contains(url)) {
        if (modifiers & Qt::ShiftModifier) {
            const int anchor = rowForUrl(m_anchor);
            if (!(modifiers & Qt::ControlModifier)) {
                selection.clear();
            }
            const int start = anchor < 0 ? row : anchor;
            for (int i = qMin(start, row); i <= qMax(start, row); ++i) {
                selection.insert(item(i).url());
            }
        } else {
            m_anchor = url;
            if (modifiers & Qt::ControlModifier) {
                if (!selection.remove(url)) {
                    selection.insert(url);
                }
            } else {
                selection = {url};
            }
        }
    }
    setSelection(selection, url);
}

void MediaBrowserModel::select(const QUrl &url)
{
    select(rowForUrl(url));
}

void MediaBrowserModel::reveal(const QUrl &url)
{
    m_revealUrl = url;
    if (!m_directory->indexForUrl(url).isValid()) {
        m_directory->expandToUrl(url);
        auto *lister = m_directory->dirLister();
        const auto parent = url.adjusted(QUrl::RemoveFilename);
        for (const auto &directory : lister->directories()) {
            if (directory.matches(parent, QUrl::StripTrailingSlash)) {
                lister->updateDirectory(directory);
                break;
            }
        }
    }
    scheduleRefresh();
}

void MediaBrowserModel::selectAll()
{
    QSet<QUrl> selected;
    for (int i = 0; i < m_rows.size(); ++i) {
        selected.insert(item(i).url());
    }
    setSelection(selected, m_current.isEmpty() ? item(0).url() : m_current);
}

void MediaBrowserModel::scheduleRefresh()
{
    if (!m_refreshScheduled) {
        m_refreshScheduled = true;
        QTimer::singleShot(0, this, &MediaBrowserModel::refresh);
    }
}

void MediaBrowserModel::refresh()
{
    m_refreshScheduled = false;
    if (!m_revealUrl.isEmpty()) {
        for (auto parent = m_directory->indexForUrl(m_revealUrl).parent(); parent.isValid(); parent = parent.parent()) {
            m_expanded.insert(m_directory->itemForIndex(parent).url());
        }
    }
    beginResetModel();
    m_rows.clear();
    m_rowNumbers.clear();
    appendRows({}, 0);
    endResetModel();

    const int revealedRow = rowForUrl(m_revealUrl);
    if (revealedRow >= 0) {
        m_revealUrl = QUrl();
        select(revealedRow);
        return;
    }
    const int current = rowForUrl(m_current);
    QSet<QUrl> visibleSelection;
    for (const auto &url : std::as_const(m_selected)) {
        if (rowForUrl(url) >= 0) {
            visibleSelection.insert(url);
        }
    }
    setSelection(visibleSelection, current < 0 ? QUrl() : m_current);
}

void MediaBrowserModel::appendRows(const QModelIndex &parent, int depth)
{
    for (int i = 0; i < m_sort->rowCount(parent); ++i) {
        const auto index = m_sort->index(i, 0, parent);
        m_rowNumbers.insert(index, m_rows.size());
        m_rows.append({index, depth});
        if (m_treeMode && m_expanded.contains(m_directory->itemForIndex(m_sort->mapToSource(index)).url())) {
            appendRows(index, depth + 1);
        }
    }
}

int MediaBrowserModel::rowForUrl(const QUrl &url) const
{
    return url.isEmpty() ? -1 : m_rowNumbers.value(m_sort->mapFromSource(m_directory->indexForUrl(url)), -1);
}

void MediaBrowserModel::setSelection(const QSet<QUrl> &selection, const QUrl &current)
{
    const auto previous = m_selected;
    const bool changed = previous != selection || m_current != current;
    m_selected = selection;
    m_current = current;
    if (changed) {
        for (const auto &url : previous + selection) {
            if (previous.contains(url) != selection.contains(url)) {
                const int row = rowForUrl(url);
                if (row >= 0) {
                    Q_EMIT dataChanged(index(row), index(row), {Selected});
                }
            }
        }
        Q_EMIT selectionChanged();
    }
    Q_EMIT currentRowChanged(rowForUrl(m_current));
}
