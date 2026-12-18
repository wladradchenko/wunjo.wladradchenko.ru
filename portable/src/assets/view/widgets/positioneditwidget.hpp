/*
    SPDX-FileCopyrightText: 2008 Marco Gittler <g.marco@freenet.de>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "quickparamwidget.hpp"

class PositionEditWidget final : public QuickParamWidget
{
    Q_OBJECT
public:
    PositionEditWidget(std::shared_ptr<AssetParameterModel> model, const QModelIndex &index, QObject *parent);
    void slotRefresh() override;

private:
    void commitFrame(int frame);
    const bool m_inverted;
};
