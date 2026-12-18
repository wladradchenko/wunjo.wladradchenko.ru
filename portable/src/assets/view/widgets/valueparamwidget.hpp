// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL

#pragma once

#include "abstractparamwidget.hpp"
#include <QPointF>


class ValueParamWidget final : public AbstractParamWidget
{
public:
    ValueParamWidget(std::shared_ptr<AssetParameterModel> model, const QModelIndex &index, QObject *parent, const QVariant &current = {});
    void setValue(const QVariant &value);
    void slotRefresh() override;
    void slotShowComment(bool show) override;

private:
    void setupSampler();
    void handleCommand(const QString &command, const QVariant &value);
    void commitColor(const QColor &color);

    QPointF m_factor{1, 1};
    QPointF m_point;
    bool m_isPoint = false;
    bool m_isColor = false;
};
