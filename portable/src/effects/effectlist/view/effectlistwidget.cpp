/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "effectlistwidget.hpp"
#include "../model/effectfilter.hpp"
#include "../model/effecttreemodel.hpp"
#include "effects/effectsrepository.hpp"
#include "effects/effectstack/view/stackdialog.hpp"
#include <QDir>
#include <QUrl>

#include <QSaveFile>
#include <KRecentDirs>
#include "dialogs/localresources.h"
#include <QStandardPaths>

EffectListWidget::EffectListWidget(QAction *includeList, QAction *tenBit, QObject *parent)
    : AssetListWidget(true, parent)
{
    const QString categories = QStandardPaths::locate(QStandardPaths::AppDataLocation, QStringLiteral("effectscategory.rc"));
    m_model = EffectTreeModel::construct(categories, this);
    m_proxyModel = std::make_unique<EffectFilter>(this);
    auto *libraryAction = LocalResources::action(ResourceKind::Effects, this, [this] {
        static_cast<EffectTreeModel *>(m_model.get())->reloadTemplates();
        m_proxyModel->invalidate();
    });
    initializeBrowser(includeList, tenBit, libraryAction);
}

void EffectListWidget::setFilterType(const QString &type)
{
    if (type == QLatin1String("video")) {
        static_cast<EffectFilter *>(m_proxyModel.get())->setFilterType(true, AssetListType::AssetType::Video);
    } else if (type == QLatin1String("audio")) {
        static_cast<EffectFilter *>(m_proxyModel.get())->setFilterType(true, AssetListType::AssetType::Audio);
    } else if (type == QLatin1String("custom")) {
        static_cast<EffectFilter *>(m_proxyModel.get())->setFilterType(true, AssetListType::AssetType::Custom);
    } else if (type == QLatin1String("favorites")) {
        static_cast<EffectFilter *>(m_proxyModel.get())->setFilterType(true, AssetListType::AssetType::Favorites);
    } else {
        static_cast<EffectFilter *>(m_proxyModel.get())->setFilterType(false, AssetListType::AssetType::Preferred);
    }
}

bool EffectListWidget::isAudio(const QString &assetId) const
{
    return EffectsRepository::get()->isAudioEffect(assetId);
}

void EffectListWidget::deleteCustomEffect()
{
    if (canEdit()) {
        m_model->deleteEffect(m_contextAsset);
    }
}

void EffectListWidget::reloadSelectedEffect()
{
    if (canEdit()) {
        static_cast<EffectTreeModel *>(m_model.get())->reloadEffectFromIndex(m_contextAsset);
        m_proxyModel->sort(0);
    }
}

void EffectListWidget::reloadCustomEffect(const QString &path)
{
    static_cast<EffectTreeModel *>(m_model.get())->reloadEffect(path);
    m_proxyModel->sort(0, Qt::AscendingOrder);
}

void EffectListWidget::removePluginEffect(const QString &id)
{
    static_cast<EffectTreeModel *>(m_model.get())->removeEffect(id);
}

QString EffectListWidget::editCustomAsset(const QString &name, const QString &comments)
{
    return canEdit() ? m_model->editCustomAsset(name, comments, m_contextAsset) : i18n("Effect not found");
}

QUrl EffectListWidget::suggestedExportFile() const
{
    const auto path = EffectsRepository::get()->getCustomPath(m_contextAsset.data(AssetTreeModel::IdRole).toString());
    const QDir folder(KRecentDirs::dir(QStringLiteral(":WunjoExportCustomEffect")));
    return QUrl::fromLocalFile(folder.filePath(QFileInfo(path).fileName()));
}

void EffectListWidget::exportCustomEffect(const QUrl &target)
{
    if (!canEdit() || !target.isLocalFile()) {
        return;
    }
    const auto path = EffectsRepository::get()->getCustomPath(m_contextAsset.data(AssetTreeModel::IdRole).toString());
    if (path == target.toLocalFile()) {
        return;
    }
    KRecentDirs::add(QStringLiteral(":WunjoExportCustomEffect"), target.adjusted(QUrl::RemoveFilename).toLocalFile());
    QFile source(path);
    QSaveFile output(target.toLocalFile());
    if (source.open(QIODevice::ReadOnly) && output.open(QIODevice::WriteOnly)) {
        const auto data = source.readAll();
        if (source.error() == QFileDevice::NoError && output.write(data) == data.size() && output.commit()) {
            return;
        }
    }
    StackDialog::notify(ownerWindow(), i18n("Unable to write to file %1", target.toLocalFile()), i18n("Export Custom Effect"));
}

bool EffectListWidget::isMasterOnly(const QString &assetId) const
{
    return static_cast<EffectTreeModel *>(m_model.get())->isMasterOnly(assetId);
}
