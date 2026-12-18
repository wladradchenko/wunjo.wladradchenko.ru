/*
SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "quickparamwidget.hpp"

#include "definitions.h"

/** Runs plugin jobs and shows answers for the current effect parameters. */
class PluginJobParamWidget : public QuickParamWidget
{
    Q_OBJECT
public:
    PluginJobParamWidget(std::shared_ptr<AssetParameterModel> model, QModelIndex index, QObject *parent);

public Q_SLOTS:
    void slotRefresh() override;

private:
    void runJob();
    void ask();
    /** @brief The effect's job as it stands, to tell whether an answer still holds. */
    QByteArray asked() const;
    /** @brief Label, tooltip and progress: whether a render is in flight is
     *  asked of the manager, never remembered here — this widget is destroyed
     *  and rebuilt every time the playhead moves or the clip is reselected. */
    void updateState();

    /** @brief The question this button asks, when it is not a render. */
    QString m_action;
    /** @brief The question that must have been answered yes before this render. */
    QString m_gate;
    QString m_pluginId;
    /** @brief Parameter that receives the produced file, so the effect knows
     *  whether it has a result at all. */
    QString m_resultParam;
    QString m_runLabel;
    QString m_rerunLabel;
    QString m_pendingHint;
    ObjectId m_owner;
    int m_effectItemId{-1};
};
