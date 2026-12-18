/*
    SPDX-FileCopyrightText: 2008 Marco Gittler <g.marco@freenet.de>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "positioneditwidget.hpp"
#include "assets/model/assetparametermodel.hpp"
#include "assets/stackitem.hpp"

using Model = AssetParameterModel;

PositionEditWidget::PositionEditWidget(std::shared_ptr<Model> model, const QModelIndex &index, QObject *parent)
    : QuickParamWidget(std::move(model), index, parent)
    , m_inverted(index.data(Model::DefaultRole).toInt() < 0)
{
    loadEditor(QStringLiteral("position"), {{QStringLiteral("timecode"), QVariant::fromValue(this)}});
    connect(this, &StackItem::command, this, [this](const QString &action, const QVariant &data) {
        if (action == QLatin1String("frame")) {
            commitFrame(data.toInt());
        }
    });
    slotRefresh();
}

void PositionEditWidget::commitFrame(int frame)
{
    setField("frame", frame);
    const int start = m_index.data(Model::ParentInRole).toInt();
    if (m_inverted) {
        frame = start + m_index.data(Model::ParentDurationRole).toInt() - 1 - frame;
    } else if (!m_index.data(Model::RelativePosRole).toBool()) {
        frame += start;
    }
    const auto value = m_index.data(Model::ToTimePosRole).toBool() ? m_model->framesToTime(frame) : QString::number(frame);
    Q_EMIT valueChanged(m_index, value, true);
}

void PositionEditWidget::slotRefresh()
{
    const int start = m_index.data(Model::ParentInRole).toInt();
    const int last = qMax(0, m_index.data(Model::ParentDurationRole).toInt() - 1);
    const auto value = m_index.data(Model::ValueRole);
    int frame;
    if (value.isNull()) {
        frame = m_index.data(Model::DefaultRole).toInt();
        if (m_inverted) {
            frame = -frame - 1;
        }
    } else {
        frame = value.userType() == QMetaType::QString ? m_model->time_to_frames(value.toString()) : value.toInt();
        if (m_inverted) {
            frame = frame < 0 ? -frame : start + last - frame;
        }
    }
    if (!m_inverted && !m_index.data(Model::RelativePosRole).toBool()) {
        frame -= start;
    }
    setField("lastFrame", last);
    setField("frame", qBound(0, frame, last));
}
