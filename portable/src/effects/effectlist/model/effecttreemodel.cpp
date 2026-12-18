/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "effecttreemodel.hpp"
#include "abstractmodel/treeitem.hpp"
#include "effects/effectsrepository.hpp"
#include "plugins/pluginmanager.h"
#include "wunjosettings.h"

#include <QDomDocument>
#include <QFile>
#include <QSaveFile>
#include "utils/qstringutils.h"

#include <KLocalizedString>
#include <QDebug>
#include <QMimeData>

EffectTreeModel::EffectTreeModel(QObject *parent)
    : AssetTreeModel(parent)
    , m_customCategory(nullptr)
    , m_pluginCategory(nullptr)
    , m_templateCategory(nullptr)
{
    m_assetIconProvider = new AssetIconProvider(true, this);
}

std::shared_ptr<EffectTreeModel> EffectTreeModel::construct(const QString &categoryFile, QObject *parent)
{
    std::shared_ptr<EffectTreeModel> self(new EffectTreeModel(parent));
    QList<QVariant> rootData{"Name", "ID", "Type", "isFav", "Includelist", "SupportsTenBit"};
    self->rootItem = TreeItem::construct(rootData, self, true);

    QHash<QString, std::shared_ptr<TreeItem>> effectCategory; // category in which each effect should land.

    std::shared_ptr<TreeItem> miscCategory = nullptr;
    std::shared_ptr<TreeItem> audioCategory = nullptr;
    // We parse category file
    QDomDocument doc;
    if (!categoryFile.isEmpty() && Xml::docContentFromFile(doc, categoryFile, false)) {
        QDomNodeList groups = doc.documentElement().elementsByTagName(QStringLiteral("group"));
        auto groupLegacy = self->rootItem->appendChild(QList<QVariant>{i18n("Legacy"), QStringLiteral("root")});

        for (int i = 0; i < groups.count(); i++) {
            QString groupName = i18n(groups.at(i).firstChild().firstChild().nodeValue().toUtf8().constData());
            if (!WunjoSettings::gpu_accel() && groupName == i18n("GPU effects")) {
                continue;
            }
            QStringList list = groups.at(i).toElement().attribute(QStringLiteral("list")).split(QLatin1Char(','), Qt::SkipEmptyParts);
            auto groupItem = self->rootItem->appendChild(QList<QVariant>{groupName, QStringLiteral("root")});
            for (const QString &effect : std::as_const(list)) {
                effectCategory[effect] = groupItem;
            }
            if (groups.at(i).toElement().attribute(QStringLiteral("category")) == QLatin1String("master")) {
                self->m_masterOnlyEffects = list;
            }
        }
        // We also create "Misc", "Audio", "Plugins" and "Custom" categories
        miscCategory = self->rootItem->appendChild(QList<QVariant>{i18n("Misc"), QStringLiteral("root")});
        audioCategory = self->rootItem->appendChild(QList<QVariant>{i18n("Audio"), QStringLiteral("root")});
        self->m_pluginCategory = self->rootItem->appendChild(QList<QVariant>{i18n("Plugins"), QStringLiteral("root")});
        self->m_customCategory = self->rootItem->appendChild(QList<QVariant>{i18n("Custom"), QStringLiteral("root")});
        self->m_templateCategory = self->rootItem->appendChild(QList<QVariant>{i18n("Templates"), QStringLiteral("root")});
    } else {
        // Flat view
        miscCategory = self->rootItem;
        audioCategory = self->rootItem;
        self->m_pluginCategory = self->rootItem;
        self->m_customCategory = self->rootItem;
        self->m_templateCategory = self->rootItem;
    }

    // We parse effects
    auto allEffects = EffectsRepository::get()->getNames();
    QString favCategory = QStringLiteral("wunjo:favorites");
    for (const auto &effect : std::as_const(allEffects)) {
        auto targetCategory = miscCategory;
        AssetListType::AssetType type = EffectsRepository::get()->getType(effect.first);
        if (effectCategory.contains(effect.first)) {
            targetCategory = effectCategory[effect.first];
        } else if (type == AssetListType::AssetType::Audio) {
            targetCategory = audioCategory;
        }

        if (type == AssetListType::AssetType::Custom || type == AssetListType::AssetType::CustomAudio) {
            targetCategory = self->m_customCategory;
        } else if (type == AssetListType::AssetType::Template || type == AssetListType::AssetType::TemplateAudio ||
                   type == AssetListType::AssetType::TemplateCustom || type == AssetListType::AssetType::TemplateCustomAudio) {
            targetCategory = self->m_templateCategory;
        }
        // An effect a plugin brought with it lands in its own group, whatever
        // type it declares — it is neither built in nor made by the user.
        if (PluginManager::instance().ownsEffect(effect.first)) {
            targetCategory = self->m_pluginCategory;
        }

        // we create the data list corresponding to this profile
        bool isFav = WunjoSettings::favorite_effects().contains(effect.first);
        bool supportsTenBit = false;
        bool isPreferred = false;
        bool includeListed = false;
        EffectsRepository::get()->getAttributes(effect.first, &isPreferred, &includeListed, &supportsTenBit);
        QList<QVariant> data;
        if (targetCategory->dataColumn(0).toString() == i18n("Deprecated")) {
            QString updatedName = effect.second + i18n(" - deprecated");
            data = {updatedName, effect.first, QVariant::fromValue(type), isFav, targetCategory->row(), isPreferred, includeListed, supportsTenBit};
        } else {
            data = {effect.second, effect.first, QVariant::fromValue(type), isFav, targetCategory->row(), isPreferred, includeListed, supportsTenBit};
        }
        if (WunjoSettings::favorite_effects().contains(effect.first) && effectCategory.contains(favCategory)) {
            targetCategory = effectCategory[favCategory];
        }
        targetCategory->appendChild(data);
    }
    return self;
}

bool EffectTreeModel::isMasterOnly(const QString &assetId) const
{
    return m_masterOnlyEffects.contains(assetId);
}

void EffectTreeModel::reloadEffectFromIndex(const QModelIndex &index)
{
    if (!index.isValid()) {
        return;
    }
    std::shared_ptr<TreeItem> item = getItemById(int(index.internalId()));
    const QString path = EffectsRepository::get()->getCustomPath(item->dataColumn(IdCol).toString());
    reloadEffect(path);
}

void EffectTreeModel::reloadEffect(const QString &path)
{
    QPair<QString, QString> asset = EffectsRepository::get()->reloadCustom(path);
    if (asset.first.isEmpty()) {
        // Broken effect
        return;
    }
    AssetListType::AssetType type = EffectsRepository::get()->getType(asset.first);
    std::shared_ptr<TreeItem> targetCategory = nullptr;
    if (PluginManager::instance().ownsEffect(asset.first)) {
        targetCategory = m_pluginCategory;
    } else if (type == AssetListType::AssetType::Custom || type == AssetListType::AssetType::CustomAudio) {
        targetCategory = m_customCategory;
    } else if (type == AssetListType::AssetType::Template || type == AssetListType::AssetType::TemplateAudio ||
               type == AssetListType::AssetType::TemplateCustom || type == AssetListType::AssetType::TemplateCustomAudio) {
        targetCategory = m_templateCategory;
    }
    if (targetCategory == nullptr) {
        return;
    }
    // Check if item already existed, and remove
    for (int i = 0; i < targetCategory->childCount(); i++) {
        std::shared_ptr<TreeItem> item = targetCategory->child(i);
        if (item->dataColumn(IdCol).toString() == asset.first) {
            targetCategory->removeChild(item);
            break;
        }
    }
    bool isFav = WunjoSettings::favorite_effects().contains(asset.first);
    QString effectName = EffectsRepository::get()->getName(asset.first);
    // Same columns as construct() fills, or the effect would be filtered out of
    // the list until the next start ("Only show reviewed items" reads column 6).
    bool supportsTenBit = false;
    bool isPreferred = false;
    bool includeListed = false;
    EffectsRepository::get()->getAttributes(asset.first, &isPreferred, &includeListed, &supportsTenBit);
    QList<QVariant> data{effectName, asset.first,  QVariant::fromValue(type), isFav, targetCategory->row(),
                         isPreferred, includeListed, supportsTenBit};
    targetCategory->appendChild(data);
}

void EffectTreeModel::removeEffect(const QString &id)
{
    if (!m_pluginCategory) {
        return;
    }
    for (int i = 0; i < m_pluginCategory->childCount(); i++) {
        std::shared_ptr<TreeItem> item = m_pluginCategory->child(i);
        if (item->dataColumn(IdCol).toString() == id) {
            m_pluginCategory->removeChild(item);
            break;
        }
    }
    // the file was already deleted with the plugin, only the asset is left
    EffectsRepository::get()->unregisterEffect(id);
}

void EffectTreeModel::deleteEffect(const QModelIndex &index)
{
    if (!index.isValid()) {
        return;
    }
    std::shared_ptr<TreeItem> item = getItemById(int(index.internalId()));
    const QString id = item->dataColumn(IdCol).toString();
    if (item->hasAncestor(m_customCategory->getId())) {
        m_customCategory->removeChild(item);
    } else if (item->hasAncestor(m_templateCategory->getId())) {
        m_templateCategory->removeChild(item);
    } else {
        // ERROR
        return;
    }
    EffectsRepository::get()->deleteEffect(id);
}

void EffectTreeModel::reloadTemplates()
{
    if (!m_templateCategory) {
        return;
    }
    // The flat view shares its root with all other effects.
    const auto &repo = EffectsRepository::get();
    for (int i = m_templateCategory->childCount() - 1; i >= 0; --i) {
        const auto item = m_templateCategory->child(i);
        const auto id = item->dataColumn(IdCol).toString();
        const QFileInfo source(repo->getCustomPath(id));
        if (source.dir().dirName() != QLatin1String("effect-templates")) {
            continue;
        }
        if (!source.exists()) {
            repo->unregisterEffect(id);
        }
        m_templateCategory->removeChild(item);
    }
    QStringList asset_dirs = QStandardPaths::locateAll(QStandardPaths::AppDataLocation, QStringLiteral("effect-templates"), QStandardPaths::LocateDirectory);
#ifdef Q_OS_WIN
    // On Windows, also search the old local data directory
    asset_dirs << QStandardPaths::locateAll(QStandardPaths::AppLocalDataLocation, QStringLiteral("effect-templates"), QStandardPaths::LocateDirectory);
#endif
    QListIterator<QString> dirs_it(asset_dirs);
    for (dirs_it.toBack(); dirs_it.hasPrevious();) {
        auto dir = dirs_it.previous();
        QDir current_dir(dir);
        QStringList filter{QStringLiteral("*.xml")};
        QStringList fileList = current_dir.entryList(filter, QDir::Files);
        for (const auto &file : std::as_const(fileList)) {
            QString path = current_dir.absoluteFilePath(file);
            reloadEffect(path);
        }
    }
}

void EffectTreeModel::setFavorite(const QModelIndex &index, bool favorite, bool isEffect)
{
    if (!index.isValid()) {
        return;
    }
    std::shared_ptr<TreeItem> item = getItemById(int(index.internalId()));
    if (isEffect && item->depth() == 1) {
        return;
    }
    item->setData(AssetTreeModel::FavCol, favorite);
    auto id = item->dataColumn(AssetTreeModel::IdCol).toString();
    if (!EffectsRepository::get()->exists(id)) {
        qDebug() << "Trying to reparent unknown asset: " << id;
        return;
    }
    QStringList favs = WunjoSettings::favorite_effects();
    if (!favorite) {
        favs.removeAll(id);
    } else {
        favs << id;
    }
    WunjoSettings::setFavorite_effects(favs);
}

QString EffectTreeModel::editCustomAsset(const QString &newName, const QString &newDescription, const QModelIndex &index)
{
    const QString id = index.data(IdRole).toString();
    const QString name = newName.trimmed();
    const bool rename = !name.isEmpty() && name != index.data(NameRole).toString();
    QDir dir(QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + QStringLiteral("/effects/"));
    const QString path = rename ? dir.filePath(QStringUtils::getCleanFileName(name) + QStringLiteral(".xml")) : EffectsRepository::get()->getCustomPath(id);
    if (rename && (QFileInfo::exists(path) || EffectsRepository::get()->exists(name))) {
        return i18n("Effect name %1 already exists. Try another name?", name);
    }

    QDomDocument doc;
    QDomElement root = doc.importNode(EffectsRepository::get()->getXml(id), true).toElement();
    if (root.isNull()) {
        return i18n("Cannot read effect %1", id);
    }
    doc.appendChild(root);
    auto setText = [&doc, &root](const QString &tag, const QString &value) {
        const auto previous = root.firstChildElement(tag);
        auto element = doc.createElement(tag);
        element.appendChild(doc.createTextNode(value));
        if (previous.isNull()) {
            root.appendChild(element);
        } else {
            root.replaceChild(element, previous);
        }
    };
    if (!newDescription.trimmed().isEmpty()) {
        setText(QStringLiteral("description"), newDescription);
    }
    if (rename) {
        setText(QStringLiteral("name"), name);
        root.setAttribute(QStringLiteral("id"), name);
    }

    QSaveFile file(path);
    const auto data = doc.toByteArray();
    if (!dir.mkpath(QStringLiteral(".")) || !file.open(QIODevice::WriteOnly) || file.write(data) != data.size() || !file.commit()) {
        return i18n("Cannot write to file %1", path);
    }
    if (rename) {
        deleteEffect(index);
    }
    reloadEffect(path);
    return {};
}

QMimeData *EffectTreeModel::mimeData(const QModelIndexList &indexes) const
{
    QMimeData *mimeData = new QMimeData;
    std::shared_ptr<TreeItem> item = getItemById(int(indexes.first().internalId()));
    if (item) {
        const QString assetId = item->dataColumn(AssetTreeModel::IdCol).toString();
        mimeData->setData(QStringLiteral("wunjo/effect"), assetId.toUtf8());
        if (EffectsRepository::get()->isAudioEffect(assetId)) {
            qDebug() << "::::: ASSET IS AUDIO!!!";
            mimeData->setData(QStringLiteral("type"), QByteArray("audio"));
        }
    }
    return mimeData;
}
