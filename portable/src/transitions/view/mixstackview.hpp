/*
    SPDX-FileCopyrightText: 2017 Jean-Baptiste Mardelle
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "assets/view/assetparameterview.hpp"
#include "definitions.h"

class StackItem;

class MixStackView : public AssetParameterView
{
    Q_OBJECT

public:
    MixStackView(QObject *parent = nullptr);
    void setModel(const std::shared_ptr<AssetParameterModel> &model, QSize frameSize) override;
    void unsetModel();
    ObjectId stackOwner() const;

Q_SIGNALS:
    void seekToTransPos(int pos);

private:
    void refreshMix();
    void changeMix(const QString &action, const QVariant &value);
    StackItem *m_controls{nullptr};
};
