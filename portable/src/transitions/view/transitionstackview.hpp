/*
    SPDX-FileCopyrightText: 2017 Jean-Baptiste Mardelle
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "assets/view/assetparameterview.hpp"
#include "definitions.h"

class StackItem;

class TransitionStackView : public AssetParameterView
{
    Q_OBJECT

public:
    TransitionStackView(QObject *parent = nullptr);
    void setModel(const std::shared_ptr<AssetParameterModel> &model, QSize frameSize) override;
    void unsetModel();
    ObjectId stackOwner() const;
    void refreshTracks();
    void openCompositionHelp();

Q_SIGNALS:
    void seekToTransPos(int pos);

private:
    StackItem *m_controls{nullptr};
};
