/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "transitionstackview.hpp"
#include "assets/assetlist/view/assetlistwidget.hpp"
#include "assets/keyframes/model/keyframemodellist.hpp"
#include "assets/model/assetparametermodel.hpp"
#include "core.h"
#include "monitor/monitor.h"
#include "transitions/transitionsrepository.hpp"

#include "assets/stackitem.hpp"
#include <KLocalizedString>

TransitionStackView::TransitionStackView(QObject *parent)
    : AssetParameterView(parent)
{
    connect(this, &AssetParameterView::seekToPos, [this](int pos) {
        // at this point, the effects returns a pos relative to the clip. We need to convert it to a global time
        int clipIn = pCore->getItemPosition(m_model->getOwnerId());
        Q_EMIT seekToTransPos(pos + clipIn);
    });
}

void TransitionStackView::refreshTracks()
{
    if (!m_controls || !m_model) {
        return;
    }
    const int id = m_model->getOwnerId().itemId;
    const auto track = pCore->getCompositionATrack(id);
    QVariantList choices;
    const auto append = [&choices](int number, const QString &name) {
        choices << QVariantMap{{"id", number}, {"name", name}};
    };
    append(-1, i18n("Automatic"));
    const auto tracks = pCore->getTrackNames(true);
    auto it = tracks.lowerBound(track.second);
    while (it != tracks.cbegin()) {
        --it;
        append(it.key(), it.value());
    }
    append(0, i18n("Background"));
    m_controls->setField("tracks", choices);
    m_controls->setField("track", pCore->compositionAutoTrack(id) ? -1 : track.first);
}

void TransitionStackView::setModel(const std::shared_ptr<AssetParameterModel> &model, QSize frameSize)
{
    AssetParameterView::setModel(model, frameSize);
    model->setActive(true);
    m_controls = addCompositionControls(false);
    refreshTracks();
    auto kfr = model->getKeyframeModel();
    if (kfr) {
        connect(kfr.get(), &KeyframeModelList::modelChanged, this, &AssetParameterView::slotRefresh);
    }
    connect(model.get(), &AssetParameterModel::compositionTrackChanged, m_controls, [this]() { refreshTracks(); });
    connect(m_controls, &StackItem::command, m_controls, [this](const QString &action, const QVariant &value) {
        if (action == "track") {
            pCore->setCompositionATrack(stackOwner().itemId, value.toInt());
        }
    }, Qt::QueuedConnection);
    if (pCore->itemContainsPos(m_model->getOwnerId(), pCore->getMonitor(m_model->monitorId)->position())) {
        Q_EMIT initKeyframeView(true, true);
    } else {
        Q_EMIT initKeyframeView(false, false);
    }
    pCore->getMonitor(m_model->monitorId)->slotShowEffectScene(needsMonitorEffectScene());
}

void TransitionStackView::unsetModel()
{
    if (m_model) {
        AssetParameterView::disconnectKeyframeWidget();
        m_model->setActive(false);
        auto kfr = m_model->getKeyframeModel();
        if (kfr) {
            disconnect(kfr.get(), &KeyframeModelList::modelChanged, this, &AssetParameterView::slotRefresh);
        }
        pCore->getMonitor(m_model->monitorId)->slotShowEffectScene(SceneType::MonitorSceneDefault);
        m_controls = nullptr;
    }
    AssetParameterView::unsetModel();
}

ObjectId TransitionStackView::stackOwner() const
{
    if (m_model) {
        return m_model->getOwnerId();
    }
    return ObjectId();
}

void TransitionStackView::openCompositionHelp()
{
    if (m_model) {
        const QString id = m_model->getAssetId();
        AssetListType::AssetType type = TransitionsRepository::get()->getType(id);
        const QUrl link(AssetListWidget::buildLink(id, type));
        pCore->openDocumentationLink(link);
    }
}
