/*
    SPDX-FileCopyrightText: 2019 Jean-Baptiste Mardelle
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "quickparamwidget.hpp"

class ButtonParamWidget : public QuickParamWidget
{
    Q_OBJECT
public:
    ButtonParamWidget(std::shared_ptr<AssetParameterModel> model, QModelIndex index, QObject *parent);

public Q_SLOTS:
    void slotRefresh() override;

private:
    QString m_keyParam;
    QString m_buttonName;
    QString m_alternatebuttonName;
    QString m_conditionalText;
    bool m_displayConditional;
    bool m_animated;
};
