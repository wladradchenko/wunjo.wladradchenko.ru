/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "assetlistwidget.hpp"
#include "assets/assetlist/model/assetfilter.hpp"
#include "assets/assetlist/model/assettreemodel.hpp"
#include "core.h"
#include "plugins/pluginmanager.h"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <QAction>
#include <QDataStream>
#include <QDrag>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMimeData>
#include <QQuickItem>
#include <QIcon>
#include <QWindow>

AssetListWidget::AssetListWidget(bool isEffect, QObject *parent)
    : StackItem(parent)
    , m_isEffect(isEffect)
{
}

AssetListWidget::~AssetListWidget()
{
    // Release the delegates while their models are still alive.
    releaseItem();
}

void AssetListWidget::initializeBrowser(QAction *includeList, QAction *tenBit, QAction *libraryAction)
{
    m_proxyModel->setSourceModel(m_model.get());
    m_proxyModel->setSortRole(AssetTreeModel::NameRole);
    setFilterType({});
    m_proxyModel->updateIncludeList(filterEnabled());
    m_proxyModel->sort(0);

    if (pCore->debugMode) {
        tenBit->setEnabled(false);
        includeList->setEnabled(false);
    }
    const auto updateFilters = [this, includeList, tenBit]() {
        WunjoSettings::setEnableAssetsIncludeList(includeList->isChecked());
        WunjoSettings::setTenbitpipeline(tenBit->isChecked());
        setFilterEnabled(includeList->isChecked() || tenBit->isChecked());
    };
    connect(includeList, &QAction::triggered, this, updateFilters);
    connect(tenBit, &QAction::toggled, this, updateFilters);

    load(QStringLiteral("AssetBrowser"), {
        {QStringLiteral("assets"), QVariant::fromValue(m_proxyModel.get())},
        {QStringLiteral("effects"), m_isEffect},
        {QStringLiteral("reviewed"), QVariant::fromValue(includeList)},
        {QStringLiteral("tenBit"), QVariant::fromValue(tenBit)},
        {QStringLiteral("libraryAction"), QVariant::fromValue(libraryAction)},
        {QStringLiteral("debugMode"), pCore->debugMode},
        {QStringLiteral("gridMode"), !m_isEffect && WunjoSettings::transitionViewAsIcon()},
        {QStringLiteral("showInfo"), m_isEffect ? WunjoSettings::showEffectsInfo() : WunjoSettings::showTransitionsInfo()},
        {QStringLiteral("infoHeight"), descriptionHeight()},
    });
}

bool AssetListWidget::filterEnabled() const
{
    return m_isEffect ? WunjoSettings::effectsFilter() : WunjoSettings::transitionsFilter();
}

void AssetListWidget::setFilterEnabled(bool enabled)
{
    if (m_isEffect) {
        WunjoSettings::setEffectsFilter(enabled);
    } else {
        WunjoSettings::setTransitionsFilter(enabled);
    }
    m_proxyModel->updateIncludeList(enabled);
    Q_EMIT filterEnabledChanged();
}

void AssetListWidget::setFilterName(const QString &pattern)
{
    m_proxyModel->setFilterName(!pattern.isEmpty(), pattern);
}

void AssetListWidget::activate(const QModelIndex &index)
{
    if (index.model() != m_proxyModel.get() || !index.flags().testFlag(Qt::ItemIsDragEnabled)) {
        return;
    }
    const QString id = index.data(AssetTreeModel::IdRole).toString();
    QVariantMap data{{m_isEffect ? QStringLiteral("wunjo/effect") : QStringLiteral("wunjo/composition"), id}};
    if (isAudio(id)) {
        data.insert(QStringLiteral("type"), QStringLiteral("audio"));
    }
    Q_EMIT activateAsset(data);
}

void AssetListWidget::startDrag(const QModelIndex &index)
{
    if (index.model() != m_proxyModel.get() || !index.flags().testFlag(Qt::ItemIsDragEnabled)) {
        return;
    }
    auto *drag = new QDrag(ownerWindow());
    drag->setMimeData(m_proxyModel->mimeData({index}));
    const QString icon = m_isEffect ? QStringLiteral("show-all-effects") : QStringLiteral("transform-move-horizontal");
    drag->setPixmap(QIcon::fromTheme(icon).pixmap(24, 24));
    drag->exec(Qt::CopyAction);
}

QVariantMap AssetListWidget::contextActions(const QModelIndex &index)
{
    m_contextAsset = m_proxyModel->mapToSource(index);
    const bool custom = canEdit();
    QVariantMap actions{{QStringLiteral("favorite"), m_model->isFavorite(m_contextAsset, m_isEffect)}, {QStringLiteral("custom"), custom}};
    if (custom) {
        actions.insert(QStringLiteral("name"), m_model->getName(m_contextAsset));
        const QString comments = m_model->getDescription(true, m_contextAsset);
        const auto suffix = comments.lastIndexOf(QLatin1Char('('));
        actions.insert(QStringLiteral("comments"), suffix < 0 ? comments : comments.left(suffix).trimmed());
    }
    return actions;
}

bool AssetListWidget::canEdit() const
{
    return m_isEffect && m_contextAsset.isValid() && isCustomType(m_contextAsset.data(AssetTreeModel::TypeRole).value<AssetListType::AssetType>()) &&
           !PluginManager::instance().ownsEffect(m_contextAsset.data(AssetTreeModel::IdRole).toString());
}

void AssetListWidget::toggleFavorite()
{
    if (!m_contextAsset.isValid()) {
        return;
    }
    m_model->setFavorite(m_contextAsset, !m_model->isFavorite(m_contextAsset, m_isEffect), m_isEffect);
    Q_EMIT m_model->dataChanged(m_contextAsset, m_contextAsset, {AssetTreeModel::FavoriteRole});
    m_proxyModel->reloadFilterOnFavorite();
    Q_EMIT reloadFavorites();
}

QString AssetListWidget::description(const QModelIndex &index) const
{
    const QString id = index.data(AssetTreeModel::IdRole).toString();
    if (id.isEmpty() || id == QLatin1String("root")) {
        return {};
    }
    QString text = m_model->getDescription(m_isEffect, m_proxyModel->mapToSource(index));
    const auto type = index.data(AssetTreeModel::TypeRole).value<AssetListType::AssetType>();
    if (!isCustomType(type) && !PluginManager::instance().ownsEffect(id)) {
        const QString link = buildLink(id, type);
        if (!link.isEmpty()) {
            if (!text.isEmpty()) {
                text += QStringLiteral("<br/>");
            }
            text += QStringLiteral("<a title=\"%1\" href=\"%2\">%3</a>").arg(i18nc("@info:tooltip", "Online documentation"), link.toHtmlEscaped(), id.toHtmlEscaped());
        }
    }
    return text;
}

void AssetListWidget::openLink(const QUrl &link)
{
    pCore->openDocumentationLink(link);
}

int AssetListWidget::descriptionHeight() const
{
    const QString value = m_isEffect ? WunjoSettings::effectsInfoHeight() : WunjoSettings::transitionsInfoHeight();
    bool numeric = false;
    const int height = value.toInt(&numeric);
    if (numeric || value.isEmpty()) {
        return height;
    }

    // Older releases saved QSplitter state. Only its two pane sizes are needed.
    QDataStream stream(value.toLatin1());
    qint32 marker, version, count, listHeight, detailHeight;
    stream >> marker >> version >> count >> listHeight >> detailHeight;
    return stream.status() == QDataStream::Ok && marker == 0xff && version <= 1 && count == 2 ? detailHeight : 0;
}

void AssetListWidget::saveDescription(bool visible, int height)
{
    if (m_isEffect) {
        WunjoSettings::setShowEffectsInfo(visible);
        WunjoSettings::setEffectsInfoHeight(QString::number(height));
    } else {
        WunjoSettings::setShowTransitionsInfo(visible);
        WunjoSettings::setTransitionsInfoHeight(QString::number(height));
    }
}

bool AssetListWidget::infoPanelIsFocused() const
{
    return field("infoFocused").toBool();
}

void AssetListWidget::processCopy()
{
    QMetaObject::invokeMethod(item(), "copyInfo");
}

bool AssetListWidget::isCustomType(AssetListType::AssetType itemType)
{
    return (itemType == AssetListType::AssetType::Custom || itemType == AssetListType::AssetType::CustomAudio ||
            itemType == AssetListType::AssetType::TemplateCustom || itemType == AssetListType::AssetType::TemplateCustomAudio);
}

bool AssetListWidget::isAudioType(AssetListType::AssetType type)
{
    return (type == AssetListType::AssetType::Audio || type == AssetListType::AssetType::CustomAudio || type == AssetListType::AssetType::TemplateAudio ||
            type == AssetListType::AssetType::TemplateCustomAudio);
}

QString AssetListWidget::buildLink(const QString &id, AssetListType::AssetType type)
{
    if (type == AssetListType::LumaTransition) {
        return QFileInfo(id).isRelative() ? QString() : QUrl::fromLocalFile(id).toString();
    }

    // Resolve the manual's short links locally. The site handles unknown IDs with a 404 script.
    static const auto pages = [] {
        QFile file(QStringLiteral(":/data/asset-help.json"));
        return file.open(QIODevice::ReadOnly) ? QJsonDocument::fromJson(file.readAll()).object() : QJsonObject();
    }();
    const bool transition = type == AssetListType::AudioComposition || type == AssetListType::AudioTransition ||
                            type == AssetListType::VideoShortComposition || type == AssetListType::VideoComposition || type == AssetListType::VideoTransition;
    const QString key = (transition ? QStringLiteral("transition_link/") : QStringLiteral("effect_link/")) + id;
    const auto fallback = transition ? QStringLiteral("compositing.html") : QStringLiteral("effects_and_filters.html");
    return QStringLiteral("https://docs.wunjo.online/make/") + pages.value(key).toString(fallback);
}
