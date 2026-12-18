/*
    SPDX-FileCopyrightText: 2016 Nicolas Carion

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "abstractparamwidget.hpp"
#include "assets/model/assetparametermodel.hpp"
#include "buttonparamwidget.hpp"
#include "pluginjobparamwidget.hpp"
#include "curves/bezier/beziersplineeditor.h"
#include "curves/cubic/kis_curve_item.h"
#include "curves/curveparamwidget.h"
#include "geometryeditwidget.hpp"
#include "valueparamwidget.hpp"
#include "quickparamwidget.hpp"
#include "positioneditwidget.hpp"
#include "urllistparamwidget.h"

#include <utility>

AbstractParamWidget::AbstractParamWidget(std::shared_ptr<AssetParameterModel> model, const QModelIndex &index, QObject *parent)
    : StackItem(parent)
    , m_model(std::move(model))
    , m_index(index)
{
    // setup comment
    const QString comment = m_model->data(m_index, AssetParameterModel::CommentRole).toString();
    setToolTip(comment);
}

AbstractParamWidget *AbstractParamWidget::construct(const std::shared_ptr<AssetParameterModel> &model, const QModelIndex &index, QSize frameSize, QObject *parent)
{
    const auto type = index.data(AssetParameterModel::TypeRole).value<ParamType>();

    switch (type) {
    case ParamType::Readonly:
    case ParamType::ListWithDependency:
    case ParamType::List:
    case ParamType::Bool:
    case ParamType::Wipe:
    case ParamType::Switch:
    case ParamType::MultiSwitch:
    case ParamType::Url:
    case ParamType::Fontfamily:
    case ParamType::Keywords:
        return new QuickParamWidget(model, index, parent);
    case ParamType::Double:
    case ParamType::Point:
    case ParamType::FakePoint:
    case ParamType::FixedColor:
        return new ValueParamWidget(model, index, parent);
    case ParamType::UrlList:
        return new UrlListParamWidget(model, index, parent);
    case ParamType::FakeRect:
    case ParamType::Geometry:
        return new GeometryEditWidget(model, index, frameSize, parent);
    case ParamType::Position:
        return new PositionEditWidget(model, index, parent);
    case ParamType::Bezier_spline: {
        using Widget_t = CurveParamWidget<BezierSplineEditor>;
        return new Widget_t(model, index, parent);
    }
    case ParamType::Curve:
    case ParamType::AvCurve: {
        using Widget_t = CurveParamWidget<KisCurveItem>;
        return new Widget_t(model, index, parent);
    }
    case ParamType::Hidden:
        return nullptr;
    case ParamType::Filterjob: {
        return new ButtonParamWidget(model, index, parent);
    }
    case ParamType::PluginJob: {
        return new PluginJobParamWidget(model, index, parent);
    }
    default:
        return new QuickParamWidget(model, index, parent);
    }

}
