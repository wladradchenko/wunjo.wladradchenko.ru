/*
    SPDX-FileCopyrightText: 2018 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "assets/stackitem.hpp"
#include <QModelIndex>
#include <memory>

class AssetParameterModel;

class LumaLiftGainParam final : public StackItem
{
    Q_OBJECT
public:
    LumaLiftGainParam(std::shared_ptr<AssetParameterModel> model, int position, QObject *parent);
    void slotRefresh(int position);

Q_SIGNALS:
    void valuesChanged(const QList<QModelIndex> &indexes, const QStringList &source, const QStringList &values, bool createUndo);

private:
    std::shared_ptr<AssetParameterModel> m_model;
    QList<QList<QModelIndex>> m_channels;
};
