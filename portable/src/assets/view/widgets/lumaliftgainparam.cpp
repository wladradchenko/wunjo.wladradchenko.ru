/*
    SPDX-FileCopyrightText: 2018 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "lumaliftgainparam.hpp"
#include "assets/keyframes/model/keyframemodellist.hpp"
#include "assets/model/assetparametermodel.hpp"

namespace {
QStringList rgbValues(const QVariant &data)
{
    QStringList result;
    const auto channels = data.toList();
    for (const auto &value : channels) {
        result << QString::number(value.toDouble(), 'g', 15);
    }
    return result;
}
}

LumaLiftGainParam::LumaLiftGainParam(std::shared_ptr<AssetParameterModel> model, int position, QObject *parent)
    : StackItem(parent)
    , m_model(std::move(model))
{
    QHash<QString, QModelIndex> indexes;
    for (int i = 0; i < m_model->rowCount(); ++i) {
        const auto index = m_model->index(i, 0);
        indexes.insert(index.data(AssetParameterModel::NameRole).toString(), index);
    }
    for (const auto &name : {QStringLiteral("lift"), QStringLiteral("gamma"), QStringLiteral("gain")}) {
        m_channels.append(QList<QModelIndex>{indexes.value(name + QStringLiteral("_r")), indexes.value(name + QStringLiteral("_g")),
                                            indexes.value(name + QStringLiteral("_b"))});
    }
    load(QStringLiteral("EffectWheels"));
    connect(this, &StackItem::command, this, [this](const QString &command, const QVariant &value) {
        if (command != QLatin1String("rgb")) {
            return;
        }
        const auto edit = value.toMap();
        const auto source = rgbValues(edit.value(QStringLiteral("source")));
        const auto next = rgbValues(edit.value(QStringLiteral("next")));
        const int wheel = edit.value(QStringLiteral("wheel")).toInt();
        const auto indexes = m_channels.value(wheel);
        if (indexes.size() == 3 && source.size() == 3 && next.size() == 3) {
            Q_EMIT valuesChanged(indexes, source, next, edit.value(QStringLiteral("undo")).toBool());
        }
    });
    slotRefresh(position);
}

void LumaLiftGainParam::slotRefresh(int position)
{
    const auto keyframes = m_model->getKeyframeModel();
    QVariantList colors;
    for (const auto &channels : std::as_const(m_channels)) {
        QVariantList values;
        for (const auto &index : channels) {
            values << keyframes->getInterpolatedValue(position, index).toDouble();
        }
        colors.append(QVariant(values));
    }
    setField("colors", colors);
}
