/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QSortFilterProxyModel>
#include <memory>

/** @brief This class is used as a proxy model to filter an asset list based on given criterion (name, ...)
 */
class TreeItem;
class AssetFilter : public QSortFilterProxyModel
{
    Q_OBJECT

public:
    AssetFilter(QObject *parent = nullptr);

    /** @brief Manage the name filter
       @param enabled whether to enable this filter
       @param pattern to match against effects' names
    */
    void setFilterName(bool enabled, const QString &pattern);

    /** @brief If we are in favorite view, invalidate filter to refresh. Call this after a favorite has changed
     */
    virtual void reloadFilterOnFavorite() = 0;

    /** @brief IncludeList setting changed, refresh repositories
     */
    void updateIncludeList(bool enabled);

protected:
    bool filterAcceptsRow(int sourceRow, const QModelIndex &sourceParent) const override;
    bool lessThan(const QModelIndex &left, const QModelIndex &right) const override;
    /** @brief Given a TreeItem, check if the ID and Name (first and second)
     * columns contain the filtered name as a substring.
     * @return true if either ID or Name contains the filtered name as a
     * substring, false otherwise
     */
    bool filterName(const std::shared_ptr<TreeItem> &item) const;
    /** @brief Returns a copy of the input string with any characters that are
     * not letters, numbers, or spaces removed. */
    static QString normalizeText(const QString &text);
    /** @brief Apply all filter and returns true if the object should be kept after filtering */
    virtual bool applyAll(std::shared_ptr<TreeItem> item) const;

    bool m_name_enabled{false};
    bool m_includeListEnabled{false};
    QString m_name_value;
};
