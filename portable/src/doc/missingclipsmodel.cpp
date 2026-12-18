// SPDX-FileCopyrightText: 2023 Julius Künzel <julius.kuenzel@kde.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "missingclipsmodel.h"

using D = DocumentChecker;

namespace
{
enum ResourceRole { RemovedRole = Qt::UserRole + 1, MissingRole, RemoteRole };

QString statusIcon(D::MissingStatus status)
{
    switch (status) {
    case D::Missing:
        return QStringLiteral("dialog-close");
    case D::Fixed:
        return QStringLiteral("dialog-ok");
    case D::Placeholder:
        return QStringLiteral("view-preview");
    case D::Reload:
        return QStringLiteral("dialog-information");
    case D::Remove:
        return QStringLiteral("entry-delete");
    default:
        return {};
    }
}
}

MissingClipsModel::MissingClipsModel(const std::vector<Resource> &items)
    : m_items(items.begin(), items.end())
{
}

int MissingClipsModel::rowCount(const QModelIndex &parent) const
{
    return parent.isValid() ? 0 : int(m_items.size());
}

int MissingClipsModel::columnCount(const QModelIndex &parent) const
{
    return parent.isValid() ? 0 : 4;
}

QHash<int, QByteArray> MissingClipsModel::roleNames() const
{
    auto roles = QAbstractTableModel::roleNames();
    roles.insert(RemovedRole, "removed");
    roles.insert(MissingRole, "missing");
    roles.insert(RemoteRole, "remote");
    return roles;
}

QVariant MissingClipsModel::data(const QModelIndex &index, int role) const
{
    if (!index.isValid() || index.row() >= rowCount()) {
        return {};
    }
    const auto &item = resource(index);
    switch (role) {
    case RemovedRole:
        return item.status == D::Remove;
    case MissingRole:
        return item.status == D::Missing;
    case RemoteRole:
        return item.status == D::Remote;
    case Qt::DecorationRole:
        return index.column() == 1 ? statusIcon(item.status) : QString();
    case Qt::DisplayRole:
        switch (index.column()) {
        case 0:
            return D::readableNameForMissingType(item.type);
        case 1:
            return D::readableNameForMissingStatus(item.status);
        case 2:
            return item.originalFilePath;
        case 3:
            return item.newFilePath;
        }
    }
    return {};
}

void MissingClipsModel::removeItem(const QModelIndex &ix)
{
    m_items[ix.row()].status = D::Remove;
    Q_EMIT dataChanged(index(ix.row(), 0), index(ix.row(), columnCount() - 1));
}

void MissingClipsModel::replace(int row, const QString &path, D::MissingStatus status, bool resetHash)
{
    auto &item = m_items[row];
    if (resetHash) {
        item.hash.clear();
    }
    item.newFilePath = path;
    item.status = status;
    Q_EMIT dataChanged(index(row, 0), index(row, columnCount() - 1));
}

void MissingClipsModel::usePlaceholdersForMissing()
{
    for (auto &item : m_items) {
        if (item.type != D::TitleFont && item.type != D::Proxy && (item.status == D::Missing || item.status == D::MissingButProxy)) {
            item.status = D::Placeholder;
        }
    }
    Q_EMIT dataChanged(index(0, 0), index(rowCount() - 1, columnCount() - 1));
}

QString MissingClipsModel::locate(const QDir &folder, const DocumentChecker::DocumentResource &item, bool proxies)
{
    if ((item.type == D::Proxy) != proxies || (item.status != D::Missing && item.status != D::MissingButProxy)) {
        return {};
    }
    const QString &path = item.originalFilePath;
    const QString name = QFileInfo(path).fileName();
    switch (item.type) {
    case D::Clip: {
        const bool slides = item.clipType == ClipType::SlideShow;
        if (!item.hash.isEmpty() && (slides || !item.fileSize.isEmpty())) {
            const QString match = slides ? D::searchDirRecursively(folder, item.hash, path)
                                         : D::searchFileRecursively(folder, item.fileSize, item.hash, path);
            if (!match.isEmpty()) {
                return match;
            }
        }
        // A folder slideshow needs its parent name, while a numbered sequence needs just the pattern.
        return D::searchPathRecursively(folder, slides && !name.contains(QLatin1Char('%')) ? path : name, item.clipType);
    }
    case D::Luma:
        return D::searchLuma(folder, path);
    case D::AssetFile:
    case D::TitleImage:
    case D::Proxy:
        return D::searchPathRecursively(folder, name);
    default:
        return {};
    }
}
