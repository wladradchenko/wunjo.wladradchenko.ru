/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "assets/assetlist/view/assetlistwidget.hpp"

class EffectListWidget : public AssetListWidget
{
    Q_OBJECT

public:
    EffectListWidget(QAction *includeList, QAction *tenBit, QObject *parent = nullptr);
    void setFilterType(const QString &type) override;
    const AssetTreeModel &effectTree() const { return *m_model; }
    bool isMasterOnly(const QString &assetId) const;
    Q_INVOKABLE void deleteCustomEffect();
    Q_INVOKABLE void reloadSelectedEffect();
    Q_INVOKABLE QString editCustomAsset(const QString &name, const QString &comments);
    Q_INVOKABLE QUrl suggestedExportFile() const;
    Q_INVOKABLE void exportCustomEffect(const QUrl &target);

public Q_SLOTS:
    void reloadCustomEffect(const QString &path);
    void removePluginEffect(const QString &id);

private:
    bool isAudio(const QString &assetId) const override;
};
