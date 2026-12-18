/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "assetfilter.hpp"

#include "abstractmodel/abstracttreemodel.hpp"
#include "abstractmodel/treeitem.hpp"
#include "assettreemodel.hpp"
#include "wunjosettings.h"
#include <KLocalizedString>

AssetFilter::AssetFilter(QObject *parent)
    : QSortFilterProxyModel(parent)
{
    m_includeListEnabled = WunjoSettings::enableAssetsIncludeList();
    setFilterRole(Qt::DisplayRole);
    setSortRole(Qt::DisplayRole);
    setDynamicSortFilter(false);
}

void AssetFilter::setFilterName(bool enabled, const QString &pattern)
{
    beginFilterChange();
    m_name_enabled = enabled;
    m_name_value = normalizeText(pattern);
    endFilterChange(QSortFilterProxyModel::Direction::Rows);
    if (rowCount() > 1) {
        sort(0);
    }
}

void AssetFilter::updateIncludeList(bool enabled)
{
    beginFilterChange();
    m_includeListEnabled = enabled && WunjoSettings::enableAssetsIncludeList();
    endFilterChange(QSortFilterProxyModel::Direction::Rows);
}

bool AssetFilter::lessThan(const QModelIndex &left, const QModelIndex &right) const
{
    QString leftData = sourceModel()->data(left).toString();
    QString rightData = sourceModel()->data(right).toString();
    return QString::localeAwareCompare(leftData, rightData) < 0;
}

bool AssetFilter::filterName(const std::shared_ptr<TreeItem> &item) const
{
    if (!m_name_enabled) {
        return true;
    }
    const QString id = item->dataColumn(AssetTreeModel::IdCol).toString();
    if (normalizeText(id).contains(m_name_value, Qt::CaseInsensitive)) {
        return true;
    }
    const auto name = item->dataColumn(AssetTreeModel::NameCol).toString().toUtf8();
    return normalizeText(i18n(name.constData())).contains(m_name_value, Qt::CaseInsensitive);
}

QString AssetFilter::normalizeText(const QString &text)
{
    // NormalizationForm_D decomposes letters with diacritics, and then the
    // diacritics are removed by checking isLetterOrNumber().
    const QString normalized = text.normalized(QString::NormalizationForm_D);
    QString newString;
    std::copy_if(normalized.begin(), normalized.end(), std::back_inserter(newString),
        [](QChar c){
            return c.isLetterOrNumber() || c.isSpace();
        });
    return newString;
}

bool AssetFilter::filterAcceptsRow(int sourceRow, const QModelIndex &sourceParent) const
{
    const auto *model = static_cast<AbstractTreeModel *>(sourceModel());
    const auto index = model->index(sourceRow, 0, sourceParent);
    if (!index.isValid()) {
        return false;
    }
    const auto item = model->getItemById(int(index.internalId()));
    if (item->dataColumn(AssetTreeModel::IdCol) != QStringLiteral("root")) {
        return (!m_includeListEnabled || item->dataColumn(AssetTreeModel::IncludeListCol).toBool()) && applyAll(item);
    }

    // Keep a category only if at least one child passes the active filters.
    const int count = model->rowCount(index);
    for (int row = 0; row < count; ++row) {
        if (filterAcceptsRow(row, index)) {
            return true;
        }
    }
    return false;
}

bool AssetFilter::applyAll(std::shared_ptr<TreeItem> item) const
{
    return filterName(item);
}
