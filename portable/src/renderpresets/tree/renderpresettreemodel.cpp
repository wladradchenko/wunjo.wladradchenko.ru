/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-FileCopyrightText: 2022 Julius Künzel <julius.kuenzel@kde.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "renderpresettreemodel.hpp"
#include "../renderpresetmodel.hpp"
#include "../renderpresetrepository.hpp"
#include "abstractmodel/treeitem.hpp"

#include <KLocalizedString>
#include <vector>

RenderPresetTreeModel::RenderPresetTreeModel(QObject *parent)
    : AbstractTreeModel(parent)
{
}

std::shared_ptr<RenderPresetTreeModel> RenderPresetTreeModel::construct(QObject *parent)
{
    std::shared_ptr<RenderPresetTreeModel> self(new RenderPresetTreeModel(parent));
    QList<QVariant> rootData;
    rootData << "Name";
    self->rootItem = TreeItem::construct(rootData, self, true);
    // First create categories
    QMap<QString, QString> categories = RenderPresetRepository::get()->getAllCategories();
    std::vector<std::shared_ptr<TreeItem>> cats{};
    std::shared_ptr<TreeItem> customCategory = nullptr;
    for (auto i = categories.cbegin(), end = categories.cend(); i != end; ++i) {
        const auto cat = self->rootItem->appendChild(QList<QVariant>{i.value(), i.key()});
        if (i.key() == QLatin1String("custom")) {
            customCategory = cat;
        }
        cats.push_back(cat);
    }
    QVector<QString> presets = RenderPresetRepository::get()->getAllPresets();

    for (const auto &preset : std::as_const(presets)) {
        bool foundMatch = false;
        // we get a pointer to the presetemodel
        std::unique_ptr<RenderPresetModel> &ptr = RenderPresetRepository::get()->getPreset(preset);
        // we create the data list corresponding to this preset
        QList<QVariant> data;
        data << preset;
        for (const auto &cat : cats) {
            if (cat->dataColumn(1) == ptr->groupId()) {
                cat->appendChild(data);
                foundMatch = true;
                break;
            }
        }
        if (!foundMatch) {
            // category not found, add to custom
            customCategory->appendChild(data);
        }
    }
    return self;
}

QHash<int, QByteArray> RenderPresetTreeModel::roleNames() const
{
    return {{Qt::DisplayRole, "display"}, {Qt::ToolTipRole, "note"}, {Qt::UserRole, "symbol"}};
}

QVariant RenderPresetTreeModel::data(const QModelIndex &index, int role) const
{
    if (!index.isValid()) {
        return {};
    }
    if (role == Qt::DisplayRole) {
        return getItemById(int(index.internalId()))->dataColumn(index.column());
    }
    if (role != Qt::UserRole && role != Qt::ToolTipRole) {
        return {};
    }
    const QString name = getPreset(index);
    if (name.isEmpty()) {
        return role == Qt::UserRole ? QStringLiteral("folder") : QString();
    }
    const auto &repo = RenderPresetRepository::get();
    if (!repo->presetExists(name)) {
        return QString();
    }
    const auto &preset = repo->getPreset(name);
    if (role == Qt::ToolTipRole) {
        return preset->note();
    }
    if (!preset->error().isEmpty()) {
        return QStringLiteral("dialog-close");
    }
    if (!preset->warning().isEmpty()) {
        return QStringLiteral("dialog-warning");
    }
    switch (preset->installType()) {
    case RenderPresetModel::Custom:
        return QStringLiteral("favorite");
    case RenderPresetModel::Download:
        return QStringLiteral("internet-services");
    default:
        return QString();
    }
}

QString RenderPresetTreeModel::getPreset(const QModelIndex &index) const
{
    if (index.isValid()) {
        auto item = getItemById(int(index.internalId()));
        if (item->depth() == 2) {
            return item->dataColumn(0).toString();
        }
    }
    return QString();
}

QModelIndex RenderPresetTreeModel::findPreset(const QString &presetName)
{
    if (presetName.isEmpty()) {
        return {};
    }
    // we iterate over categories
    for (int i = 0; i < rootItem->childCount(); ++i) {
        // we iterate over preset's of the category
        std::shared_ptr<TreeItem> category = rootItem->child(i);
        for (int j = 0; j < category->childCount(); ++j) {
            // we retrieve preset name
            std::shared_ptr<TreeItem> child = category->child(j);
            QString name = child->dataColumn(0).toString();
            if (name == presetName) {
                return createIndex(j, 0, quintptr(child->getId()));
            }
        }
    }
    return {};
}
