/*
    SPDX-FileCopyrightText: 2016 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "../abstractparamwidget.hpp"
#include "bezier/beziersplineeditor.h"
#include "cubic/kis_curve_item.h"
#include "assets/stackitem.hpp"
#include <QColor>

template <typename CurveWidget_t> class CurveParamWidget final : public AbstractParamWidget
{
public:
    CurveParamWidget(std::shared_ptr<AssetParameterModel> model, QModelIndex index, QObject *parent);
    void addAvCurveTab(const QModelIndex &index) override;
    void slotShowComment(bool) override {}
    void slotRefresh() override;

private:
    bool eventFilter(QObject *watched, QEvent *event) override;
    using Point = typename CurveWidget_t::Point_t;
    void selectPoint(const Point &point, bool endpoint);
    void editPoint(const QString &name, const QPointF &point);
    void updateBackground();
    void changeChannel(int index);
    void rebuildGhosts();
    void handleCommand(const QString &action, const QVariant &value);
    CurveWidget_t *m_edit;
    QStringList m_channels;
    QList<QPersistentModelIndex> m_tabIndexes;
    QList<QColor> m_tabColors;
    int m_channel{0};
};

#include "curveparamwidget.ipp"
