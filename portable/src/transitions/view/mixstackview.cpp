/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "mixstackview.hpp"
#include "assets/keyframes/model/keyframemodellist.hpp"
#include "assets/model/assetparametermodel.hpp"
#include "core.h"
#include "monitor/monitor.h"
#include "assets/stackitem.hpp"
#include <KLocalizedString>

MixStackView::MixStackView(QObject *parent)
    : AssetParameterView(parent)
{
    connect(this, &AssetParameterView::seekToPos, [this](int pos) {
        // at this point, the effects returns a pos relative to the clip. We need to convert it to a global time
        int clipIn = pCore->getItemPosition(m_model->getOwnerId());
        Q_EMIT seekToTransPos(pos + clipIn);
    });
}

void MixStackView::setModel(const std::shared_ptr<AssetParameterModel> &model, QSize frameSize)
{
    AssetParameterView::setModel(model, frameSize);
    m_model->setActive(true);
    auto kfr = model->getKeyframeModel();
    if (kfr) {
        connect(kfr.get(), &KeyframeModelList::modelChanged, this, &AssetParameterView::slotRefresh);
    }
    pCore->getMonitor(m_model->monitorId)->slotShowEffectScene(needsMonitorEffectScene());
    if (pCore->itemContainsPos(m_model->getOwnerId(), pCore->getMonitor(m_model->monitorId)->position())) {
        Q_EMIT initKeyframeView(true, true);
    } else {
        Q_EMIT initKeyframeView(false, false);
    }

    m_controls = addCompositionControls(true);
    refreshMix();
    connect(m_controls, &StackItem::command, m_controls, [this](const QString &action, const QVariant &value) {
        changeMix(action, value);
    }, Qt::QueuedConnection);
    connect(model.get(), &AssetParameterModel::dataChanged, m_controls, [this](const QModelIndex &, const QModelIndex &, const QList<int> &roles) {
        if (roles.isEmpty() || roles.contains(AssetParameterModel::ParentDurationRole)) {
            refreshMix();
        }
    });
}

void MixStackView::refreshMix()
{
    const auto owner = stackOwner();
    const int duration = pCore->getItemDuration(owner);
    const auto alignment = pCore->getMixAlign(owner);
    QString side;
    if (alignment == MixAlignment::AlignLeft) {
        side = QStringLiteral("left");
    } else if (alignment == MixAlignment::AlignRight) {
        side = QStringLiteral("right");
    } else if (alignment == MixAlignment::AlignCenter) {
        side = QStringLiteral("center");
    }
    m_controls->setField("duration", duration);
    m_controls->setField("position", duration - pCore->getMixCutPos(owner));
    m_controls->setField("alignment", side);
}

void MixStackView::changeMix(const QString &action, const QVariant &value)
{
    const auto owner = stackOwner();
    const int duration = pCore->getItemDuration(owner);
    if (action == "position") {
        pCore->resizeMix(owner, duration, MixAlignment::AlignNone, qBound(0, value.toInt(), duration));
    } else if (action == "align") {
        const auto side = value.toString();
        const auto align = side == "left" ? MixAlignment::AlignLeft : side == "right" ? MixAlignment::AlignRight : MixAlignment::AlignCenter;
        pCore->resizeMix(owner, duration, align);
    } else if (action == "duration" || action == "freeDuration") {
        pCore->resizeMix(owner, value.toInt(), action == "duration" ? pCore->getMixAlign(owner) : MixAlignment::AlignNone);
    }
}

void MixStackView::unsetModel()
{
    if (m_model) {
        m_model->setActive(false);
        m_controls = nullptr;
        auto kfr = m_model->getKeyframeModel();
        if (kfr) {
            disconnect(kfr.get(), &KeyframeModelList::modelChanged, this, &AssetParameterView::slotRefresh);
        }
        pCore->getMonitor(m_model->monitorId)->slotShowEffectScene(SceneType::MonitorSceneDefault);
    }
    AssetParameterView::unsetModel();
}

ObjectId MixStackView::stackOwner() const
{
    if (m_model) {
        return m_model->getOwnerId();
    }
    return ObjectId();
}
