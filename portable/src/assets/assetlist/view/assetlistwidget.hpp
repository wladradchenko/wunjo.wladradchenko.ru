/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "definitions.h"
#include <QModelIndex>
#include "assets/stackitem.hpp"
#include <memory>

class AssetFilter;
class AssetTreeModel;
class QAction;

/** Shared controller for the Effects and Compositions browsers. */
class AssetListWidget : public StackItem
{
    Q_OBJECT
    Q_PROPERTY(bool filterEnabled READ filterEnabled WRITE setFilterEnabled NOTIFY filterEnabledChanged)

public:
    ~AssetListWidget() override;
    static bool isCustomType(AssetListType::AssetType type);
    static bool isAudioType(AssetListType::AssetType type);
    static QString buildLink(const QString &id, AssetListType::AssetType type);
    bool infoPanelIsFocused() const;
    void processCopy();

    Q_INVOKABLE virtual void setFilterType(const QString &type) = 0;
    Q_INVOKABLE void setFilterName(const QString &pattern);
    Q_INVOKABLE void activate(const QModelIndex &index);
    Q_INVOKABLE void startDrag(const QModelIndex &index);
    Q_INVOKABLE QString description(const QModelIndex &index) const;
    Q_INVOKABLE void openLink(const QUrl &link);
    Q_INVOKABLE void saveDescription(bool visible, int height);
    Q_INVOKABLE QVariantMap contextActions(const QModelIndex &index);
    Q_INVOKABLE void toggleFavorite();

Q_SIGNALS:
    void activateAsset(const QVariantMap &data);
    void reloadFavorites();
    void filterEnabledChanged();
    void notice(const QString &text, bool warning, int duration);

protected:
    AssetListWidget(bool isEffect, QObject *parent);
    void initializeBrowser(QAction *includeList, QAction *tenBit, QAction *libraryAction);
    bool canEdit() const;
    virtual bool isAudio(const QString &assetId) const = 0;
    std::shared_ptr<AssetTreeModel> m_model;
    std::unique_ptr<AssetFilter> m_proxyModel;
    QPersistentModelIndex m_contextAsset;

private:
    bool filterEnabled() const;
    void setFilterEnabled(bool enabled);
    int descriptionHeight() const;
    const bool m_isEffect;
};
