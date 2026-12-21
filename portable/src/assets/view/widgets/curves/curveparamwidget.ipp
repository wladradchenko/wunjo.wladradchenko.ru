/*
 * SPDX-FileCopyrightText: 2016 Nicolas Carion
 * SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
 */

#include "assets/model/assetparametermodel.hpp"
#include "wunjosettings.h"
#include <type_traits>

template <typename Editor>
CurveParamWidget<Editor>::CurveParamWidget(std::shared_ptr<AssetParameterModel> model, QModelIndex index, QObject *parent)
    : AbstractParamWidget(std::move(model), index, parent)
    , m_edit(new Editor(this))
{
    constexpr bool bezier = std::is_same_v<Editor, BezierSplineEditor>;
    const bool channels = index.data(AssetParameterModel::TypeRole).value<ParamType>() == ParamType::AvCurve;
    m_edit->installEventFilter(this);
    m_edit->setGridLines(WunjoSettings::bezier_gridlines());
    if constexpr (bezier) {
        m_edit->setShowAllHandles(WunjoSettings::bezier_showallhandles());
    } else if (!channels) {
        m_edit->setMaxPoints(5);
    }
    load(QStringLiteral("CurveControls"), {
        {QStringLiteral("bezier"), bezier},
        {QStringLiteral("graph"), QVariant::fromValue<QQuickItem *>(m_edit)},
        {QStringLiteral("showAll"), WunjoSettings::bezier_showallhandles()},
        {QStringLiteral("backgroundOn"), WunjoSettings::bezier_showpixmap()},
    });
    connect(this, &StackItem::command, this, &CurveParamWidget::handleCommand);
    connect(m_edit, static_cast<void (Editor::*)(const Point &, bool)>(&Editor::currentPoint), this, &CurveParamWidget::selectPoint);
    if (channels) {
        addAvCurveTab(index);
    }
    slotRefresh();
    updateBackground();
    connect(m_edit, &Editor::modified, this, [this]() { Q_EMIT valueChanged(m_index, m_edit->toString(), true); });
}

// Claim Delete before the main window can remove the selected clip.
template <typename Editor> bool CurveParamWidget<Editor>::eventFilter(QObject *watched, QEvent *event)
{
    if (watched == m_edit && event->type() == QEvent::ShortcutOverride && m_edit->hasActiveFocus()) {
        const auto *key = static_cast<QKeyEvent *>(event);
        if (key->key() == Qt::Key_Delete || key->key() == Qt::Key_Backspace) {
            event->accept();
            return true;
        }
    }
    return AbstractParamWidget::eventFilter(watched, event);
}

template <typename Editor> void CurveParamWidget<Editor>::addAvCurveTab(const QModelIndex &index)
{
    if constexpr (std::is_same_v<Editor, KisCurveItem>) {
        m_channels.append(index.data(Qt::DisplayRole).toString());
        m_tabIndexes.append(index);
        m_tabColors.append(QColor(index.data(AssetParameterModel::CurveColorRole).toString()));
        setField("channels", m_channels);
        rebuildGhosts();
    }
}

template <typename Editor> void CurveParamWidget<Editor>::changeChannel(int index)
{
    if (index < 0 || index >= m_tabIndexes.size()) {
        return;
    }
    m_channel = index;
    m_index = m_tabIndexes.at(index);
    setField("selected", false);
    slotRefresh();
    updateBackground();
}

template <typename Editor> void CurveParamWidget<Editor>::rebuildGhosts()
{
    if constexpr (std::is_same_v<Editor, KisCurveItem>) {
        QList<QPair<KisCubicCurve, QColor>> ghosts;
        for (int i = 0; i < m_tabIndexes.size(); ++i) {
            if (i == m_channel) {
                continue;
            }
            const auto text = m_tabIndexes.at(i).data(AssetParameterModel::ValueRole).toString();
            if (!text.isEmpty() && text != QLatin1String("0/0;1/1;")) {
                KisCubicCurve curve;
                curve.fromString(text);
                ghosts.append({curve, m_tabColors.at(i)});
            }
        }
        m_edit->setGhostCurves(ghosts);
        m_edit->setCurveColor(m_tabColors.value(m_channel));
    }
}

template <typename Editor> void CurveParamWidget<Editor>::slotRefresh()
{
    const QSignalBlocker block(m_edit);
    const auto type = m_index.data(AssetParameterModel::TypeRole).template value<ParamType>();
    if (type == ParamType::Curve) {
        QList<QPointF> points;
        const int count = qRound(m_index.data(AssetParameterModel::Enum3Role).toDouble() * 10);
        const int first = m_index.data(AssetParameterModel::MinRole).toInt();
        for (int i = first; i <= count; ++i) {
            const int role = int(AssetParameterModel::Enum6Role) + 2 * (i - 1);
            points.append(QPointF(m_index.data(role).toDouble(), m_index.data(role + 1).toDouble()));
        }
        if (!points.isEmpty()) {
            const auto text = KisCubicCurve(points).toString();
            if (text != m_edit->toString()) {
                setField("selected", false);
                m_edit->setFromString(text);
            }
        }
        return;
    }
    const auto text = m_index.data(AssetParameterModel::ValueRole).toString();
    if (text != m_edit->toString()) {
        setField("selected", false);
        if (text.isEmpty()) {
            m_edit->reset();
        } else {
            m_edit->setFromString(text);
        }
    }
    if (type == ParamType::AvCurve) {
        rebuildGhosts();
    }
}

template <typename Editor> void CurveParamWidget<Editor>::selectPoint(const Point &point, bool endpoint)
{
    setField("selected", !(point == Point()) || endpoint);
    setField("endpoint", endpoint);
    if constexpr (std::is_same_v<Point, BPoint>) {
        setField("point", point.p);
        setField("leftHandle", point.h1);
        setField("rightHandle", point.h2);
        setField("linked", point.handlesLinked);
    } else {
        setField("point", point);
    }
}

template <typename Editor> void CurveParamWidget<Editor>::editPoint(const QString &name, const QPointF &point)
{
    if constexpr (std::is_same_v<Point, BPoint>) {
        auto current = m_edit->getCurrentPoint();
        if (name == QLatin1String("left")) {
            current.setH1(point);
        } else if (name == QLatin1String("right")) {
            current.setH2(point);
        } else {
            current.setP(point);
        }
        m_edit->updateCurrentPoint(current);
    } else {
        m_edit->updateCurrentPoint(point);
    }
}

template <typename Editor> void CurveParamWidget<Editor>::updateBackground()
{
    if (!field("backgroundOn").toBool()) {
        m_edit->setBackground({});
        return;
    }
    using Channel = ColorTools::ColorsRGB;
    const Channel colors[] = {Channel::RGB, Channel::R, Channel::G, Channel::B};
    const auto color = std::is_same_v<Point, BPoint> ? Channel::Luma : colors[qBound(0, m_channel, 3)];
    m_edit->setBackground(ColorTools::rgbCurvePlane(QSize(256, 256), color, 1, QGuiApplication::palette().window().color().rgb()));
}

template <typename Editor> void CurveParamWidget<Editor>::handleCommand(const QString &action, const QVariant &data)
{
    if (action == QLatin1String("channel")) {
        changeChannel(data.toInt());
    } else if (action == QLatin1String("reset")) {
        m_edit->reset();
        setField("selected", false);
    } else if (action == QLatin1String("delete")) {
        m_edit->slotDeleteCurrentPoint();
    } else if (action == QLatin1String("in")) {
        m_edit->slotZoomIn();
    } else if (action == QLatin1String("out")) {
        m_edit->slotZoomOut();
    } else if (action == QLatin1String("grid")) {
        m_edit->setGridLines((m_edit->gridLines() + 1) % 9);
        WunjoSettings::setBezier_gridlines(m_edit->gridLines());
    } else if (action == QLatin1String("background")) {
        WunjoSettings::setBezier_showpixmap(data.toBool());
        updateBackground();
    } else if (action == QLatin1String("point") || action == QLatin1String("left") || action == QLatin1String("right")) {
        editPoint(action, data.toPointF());
    } else if constexpr (std::is_same_v<Point, BPoint>) {
        if (action == QLatin1String("linked")) {
            auto point = m_edit->getCurrentPoint();
            point.setHandlesLinked(data.toBool());
            m_edit->updateCurrentPoint(point);
        } else if (action == QLatin1String("all")) {
            WunjoSettings::setBezier_showallhandles(data.toBool());
            m_edit->setShowAllHandles(data.toBool());
        }
    }
}
