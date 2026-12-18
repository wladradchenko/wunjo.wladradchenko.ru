/*
    SPDX-FileCopyrightText: 2019 Jean-Baptiste Mardelle
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "buttonparamwidget.hpp"
#include "assets/model/assetcommand.hpp"
#include "assets/model/assetparametermodel.hpp"
#include "core.h"
#include "assets/stackitem.hpp"
#include "jobs/filtertask.h"
#include <mlt++/Mlt.h>


ButtonParamWidget::ButtonParamWidget(std::shared_ptr<AssetParameterModel> model, QModelIndex index, QObject *parent)
    : QuickParamWidget(std::move(model), index, parent)
    , m_animated(false)
{
    m_buttonName = m_model->data(m_index, Qt::DisplayRole).toString();
    m_alternatebuttonName = m_model->data(m_index, AssetParameterModel::AlternateNameRole).toString();

    QVariantList filterData = m_model->data(m_index, AssetParameterModel::FilterJobParamsRole).toList();
    QStringList filterAddedParams = m_model->data(m_index, AssetParameterModel::FilterParamsRole).toString().split(QLatin1Char(' '), Qt::SkipEmptyParts);
    QStringList consumerParams = m_model->data(m_index, AssetParameterModel::FilterConsumerParamsRole).toString().split(QLatin1Char(' '), Qt::SkipEmptyParts);
    QString defaultValue;
    for (const QVariant &jobElement : std::as_const(filterData)) {
        QStringList d = jobElement.toStringList();
        if (d.size() == 2) {
            if (d.at(0) == QLatin1String("conditionalinfo")) {
                m_conditionalText = d.at(1);
            } else if (d.at(0) == QLatin1String("key")) {
                m_keyParam = d.at(1);
            } else if (d.at(0) == QLatin1String("keydefault")) {
                defaultValue = d.at(1);
            } else if (d.at(0) == QLatin1String("animated")) {
                m_animated = true;
            }
        }
    }
    loadEditor(QStringLiteral("job"), {});
    slotRefresh();
    const QString mltService = m_model->getParam(QStringLiteral("mlt_service"));

    connect(this, &StackItem::command, this, [this, filterData, filterAddedParams, consumerParams, defaultValue, mltService](const QString &action) {
        if (action != "run") {
            return;
        }
        if (field("progress").toInt() >= 0) {
            pCore->taskManager.discardJobs(m_model->getOwnerId(), AbstractTask::FILTERCLIPJOB);
            return;
        }
        // Trigger job
        bool isTracker = mltService == QLatin1String("opencv.tracker");
        if (!m_displayConditional) {
            QVector<QPair<QString, QVariant>> values;
            if (isTracker) {
                // Tracker needs some special config on reset
                QString current = m_model->getAsset()->get(m_keyParam.toUtf8().constData());
                if (!current.isEmpty()) {
                    // Only keep first keyframe
                    current = current.section(QLatin1Char(';'), 0, 0);
                }
                if (current.isEmpty()) {
                    if (defaultValue.contains(QLatin1Char('%'))) {
                        QSize pSize = pCore->getCurrentFrameDisplaySize();
                        QStringList numbers = defaultValue.split(QLatin1Char(' '));
                        int ix = 0;
                        for (QString &val : numbers) {
                            if (val.endsWith(QLatin1Char('%'))) {
                                val.chop(1);
                                double n = val.toDouble() / 100.;
                                if (ix % 2 == 0) {
                                    n *= pSize.width();
                                } else {
                                    n *= pSize.height();
                                }
                                ix++;
                                current.append(QStringLiteral("%1 ").arg(qRound(n)));
                            } else {
                                current.append(QStringLiteral("%1 ").arg(val));
                            }
                        }
                    } else {
                        current = defaultValue;
                    }
                }
                // values << QPair<QString, QVariant>(QStringLiteral("rect"),current);
                // values << QPair<QString, QVariant>(QStringLiteral("_reset"),1);
                values << QPair<QString, QVariant>(m_keyParam, current);
            } else {
                values << QPair<QString, QVariant>(m_keyParam, defaultValue);
            }
            m_model->setParametersFromTask(values);
            return;
        }
        QVector<QPair<QString, QVariant>> filterLastParams = m_model->getAllParameters();
        ObjectId owner = m_model->getOwnerId();
        QString binId;
        int in = -1;
        int out = -1;
        if (owner.type == WunjoObjectType::BinClip) {
            binId = QString::number(owner.itemId);
        } else if (owner.type == WunjoObjectType::TimelineClip) {
            binId = pCore->getTimelineClipBinId(owner);
            in = pCore->getItemIn(owner);
            out = in + pCore->getItemDuration(owner);
        } else if (owner.type == WunjoObjectType::TimelineTrack || owner.type == WunjoObjectType::Master) {
            in = 0;
            out = pCore->getItemDuration(owner);
            binId = QStringLiteral("-1");
        }
        std::unordered_map<QString, QVariant> fParams;
        std::unordered_map<QString, QString> fData;
        for (const QVariant &jobElement : filterData) {
            QStringList d = jobElement.toStringList();
            if (d.size() == 2) fData.insert({d.at(0), d.at(1)});
        }
        for (const auto &param : std::as_const(filterLastParams)) {
            if (param.first != m_keyParam) {
                if (!isTracker || param.first != QLatin1String("rect")) {
                    fParams.insert({param.first, param.second});
                }
            } else if (isTracker) {
                QString initialRect = param.second.toString();
                if (initialRect.contains(QLatin1Char('='))) {
                    initialRect = initialRect.section(QLatin1Char('='), 1);
                }
                if (initialRect.contains(QLatin1Char(';'))) {
                    initialRect = initialRect.section(QLatin1Char(';'), 0, 0);
                }
                fParams.insert({QStringLiteral("rect"), initialRect});
            }
        }
        for (const QString &fparam : filterAddedParams) {
            if (fparam.contains(QLatin1Char('='))) {
                fParams.insert({fparam.section(QLatin1Char('='), 0, 0), fparam.section(QLatin1Char('='), 1)});
            }
        }
        FilterTask::start(owner, binId, m_model, mltService, in, out, fParams, fData, consumerParams, this);
        setToolTip(QString());
        setField("available", false);
    });
}

void ButtonParamWidget::slotRefresh()
{
    const QString value = m_model->getParamFromName(m_keyParam).toString();
    m_displayConditional = value.isEmpty() || (m_animated && !value.contains(QLatin1Char(';')));
    const int progress = m_index.data(AssetParameterModel::FilterProgressRole).toInt();
    const bool running = progress > 0 && progress < 100;
    setField("available", true);
    setField("progress", running ? progress : -1);
    setField("value", running ? i18n("Abort processing") : (m_displayConditional ? m_buttonName : m_alternatebuttonName));
    setToolTip(!running && m_displayConditional ? m_conditionalText : QString());
}
