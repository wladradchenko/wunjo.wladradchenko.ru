/*
SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "pluginjobparamwidget.hpp"

#include "assets/model/assetparametermodel.hpp"
#include "core.h"
#include "assets/stackitem.hpp"
#include "doc/wunjodoc.h"
#include "mainwindow.h"
#include "plugins/plugineffects.h"
#include "effects/effectstack/model/effectitemmodel.hpp"
#include "plugins/pluginmanager.h"
#include "plugins/pluginsetup.h"

#include <KLocalizedString>

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QUuid>

PluginJobParamWidget::PluginJobParamWidget(std::shared_ptr<AssetParameterModel> model, QModelIndex index, QObject *parent)
    : QuickParamWidget(std::move(model), index, parent)
{
    m_runLabel = m_model->data(m_index, Qt::DisplayRole).toString();
    m_rerunLabel = m_model->data(m_index, AssetParameterModel::AlternateNameRole).toString();
    if (m_rerunLabel.isEmpty()) {
        m_rerunLabel = m_runLabel;
    }
    const QVariantList jobParams = m_model->data(m_index, AssetParameterModel::FilterJobParamsRole).toList();
    for (const QVariant &entry : jobParams) {
        const QStringList pair = entry.toStringList();
        if (pair.size() != 2) {
            continue;
        }
        if (pair.at(0) == QLatin1String("key")) {
            m_resultParam = pair.at(1);
        } else if (pair.at(0) == QLatin1String("conditionalinfo")) {
            m_pendingHint = pair.at(1);
        } else if (pair.at(0) == QLatin1String("action")) {
            m_action = pair.at(1);
        } else if (pair.at(0) == QLatin1String("gate")) {
            m_gate = pair.at(1);
        }
    }
    m_pluginId = PluginManager::instance().pluginForEffect(m_model->getAssetId());
    m_owner = m_model->getOwnerId();
    // The effect's own place in the stack: a clip can carry two of the same
    // effect, and a render belongs to one of them.
    if (auto effect = std::dynamic_pointer_cast<EffectItemModel>(m_model)) {
        m_effectItemId = effect->getId();
    }

    loadEditor(QStringLiteral("job"), {});
    connect(this, &StackItem::command, this, [this](const QString &action) {
        if (action == "run") {
            m_action.isEmpty() ? runJob() : ask();
        }
    });
    if (!m_action.isEmpty() || !m_gate.isEmpty()) {
        // an answer holds for the effect as it was asked about: any change to
        // it, here or in the other button, is a reason to look again
        connect(&PluginManager::instance(), &PluginManager::effectAnswerChanged, this, [this](const ObjectId &owner, int effectItemId) {
            if (owner == m_owner && effectItemId == m_effectItemId) {
                updateState();
            }
        });
        connect(&PluginManager::instance(), &PluginManager::accountChanged, this, [this](const QString &id) {
            if (id == m_pluginId) {
                updateState();
            }
        });
        connect(m_model.get(), &QAbstractItemModel::dataChanged, this, [this]() { updateState(); });
        // an edit made in this very panel does not come back as dataChanged
        // (the panel already shows it), only as updateChildren
        connect(m_model.get(), &AssetParameterModel::updateChildren, this, [this]() { updateState(); });
    }
    // A render outlives this widget, so pick up whatever is already going on and
    // keep following it.
    connect(&PluginManager::instance(), &PluginManager::effectJobProgressChanged, this, [this](const ObjectId &owner, int effectItemId, int progress) {
        if (owner == m_owner && effectItemId == m_effectItemId) {
            Q_UNUSED(progress)
            updateState();
        }
    });
    updateState();
}

QByteArray PluginJobParamWidget::asked() const
{
    return PluginEffects::askedJob(m_model, m_pluginId);
}

void PluginJobParamWidget::ask()
{
    if (m_pluginId.isEmpty()) {
        return;
    }
    if (PluginSetup::defer(m_pluginId, this, [this, request = asked()] {
            if (asked() == request) {
                ask();
            }
        })) {
        return;
    }
    // The answer belongs to the effect, not to this widget, which the stack
    // rebuilds at will: the manager keeps it and tells whoever shows it now.
    if (!PluginEffects::askEffect(m_model, m_pluginId, m_effectItemId, m_action)) {
        pCore->displayMessage(i18n("This effect is not on a clip that can be rendered."), ErrorMessage);
    }
}

void PluginJobParamWidget::updateState()
{
    if (!m_action.isEmpty()) {
        const PluginManager::EffectAnswer answer = PluginManager::instance().effectAnswer(m_owner, m_effectItemId, m_action);
        const bool current = !answer.asked.isEmpty() && answer.asked == asked();
        setField("value", m_runLabel);
        setField("available", !answer.pending && !m_pluginId.isEmpty());
        setField("answer", current && !answer.pending ? PluginEffects::linkify(answer.message) : QString());
        return;
    }
    const int progress = PluginManager::instance().effectJobProgress(m_owner, m_effectItemId);
    const bool queued = progress == PluginManager::JobQueued;
    const bool running = progress >= 0;
    const bool hasResult = !m_resultParam.isEmpty() && !m_model->getParamFromName(m_resultParam).toString().isEmpty();
    if (queued) {
        // its plugin is busy with another clip; this one goes next
        setField("value", i18n("Queued…"));
    } else if (running) {
        setField("value", i18n("Rendering… %1%", progress));
    } else {
        setField("value", hasResult ? m_rerunLabel : m_runLabel);
    }
    bool gateOpen = true;
    if (!m_gate.isEmpty() && !running && !queued) {
        const PluginManager::EffectAnswer answer = PluginManager::instance().effectAnswer(m_owner, m_effectItemId, m_gate);
        gateOpen = answer.ok && !answer.pending && answer.asked == asked();
        if (gateOpen && !answer.confirmLabel.isEmpty()) {
            setField("value", answer.confirmLabel);
        }
    }
    setField("available", !running && !queued && gateOpen && !m_pluginId.isEmpty());
    setField("progress", running ? progress : -1);
    setToolTip(running || queued ? QString() : (!gateOpen ? i18n("Check the price first") : (hasResult ? QString() : m_pendingHint)));
}

void PluginJobParamWidget::runJob()
{
    if (m_pluginId.isEmpty() || PluginManager::instance().effectJobProgress(m_owner, m_effectItemId) != PluginManager::JobNone) {
        return;
    }
    if (PluginSetup::defer(m_pluginId, this, [this, request = asked()] {
            if (asked() == request) {
                runJob();
            }
        })) {
        return;
    }
    int price = -1;
    if (!PluginEffects::gateOpen(m_model, m_pluginId, m_effectItemId, m_gate, &price)) {
        return;
    }
    QJsonObject input = PluginEffects::buildJob(m_model, m_pluginId);
    if (input.isEmpty()) {
        pCore->displayMessage(i18n("This effect is not on a clip that can be rendered."), ErrorMessage);
        return;
    }
    // The user pressed it, having seen the price: the plugin refuses to charge
    // more than that (see plugins/README.md)
    input.insert(QStringLiteral("started_by"), QStringLiteral("user"));
    if (price >= 0) {
        input.insert(QStringLiteral("confirmed"), QJsonObject{{QStringLiteral("price"), price},
                         {QStringLiteral("quote_id"), PluginManager::instance().effectAnswer(m_owner, m_effectItemId, m_gate).quoteId}});
    }
    // Hand it to the manager and forget it: what comes back is watched through
    // the signal, so leaving this clip or moving the playhead changes nothing.
    PluginManager::instance().runEffectJob(m_pluginId, m_owner, m_effectItemId, m_resultParam, input);
    updateState();
}

void PluginJobParamWidget::slotRefresh()
{
    updateState();
}
