// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "documentchecker.h"

#include <QAbstractTableModel>

class MissingClipsModel : public QAbstractTableModel
{
public:
    using Resource = DocumentChecker::DocumentResource;
    explicit MissingClipsModel(const std::vector<Resource> &items);

    int rowCount(const QModelIndex &parent = {}) const override;
    int columnCount(const QModelIndex &parent = {}) const override;
    QHash<int, QByteArray> roleNames() const override;
    QVariant data(const QModelIndex &index, int role) const override;

    const QList<Resource> &resources() const { return m_items; }
    const Resource &resource(const QModelIndex &index) const { return m_items.at(index.row()); }
    void removeItem(const QModelIndex &index);
    void usePlaceholdersForMissing();
    void replace(int row, const QString &path, DocumentChecker::MissingStatus status, bool resetHash = false);
    static QString locate(const QDir &folder, const Resource &item, bool proxies);

private:
    QList<Resource> m_items;
};
