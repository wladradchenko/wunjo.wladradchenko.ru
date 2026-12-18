/*
    SPDX-FileCopyrightText: 2017 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "geometryeditwidget.hpp"

#include "assets/keyframes/model/keyframemodellist.hpp"
#include "assets/model/assetparametermodel.hpp"
#include "assets/stackitem.hpp"
#include "core.h"
#include "monitor/monitor.h"

#include <mlt++/MltProperties.h>

using Model = AssetParameterModel;

namespace {
void setLimits(EffectGeometry &geometry, const QVariantMap &mapping)
{
    for (const auto &entry : mapping) {
        const auto info = entry.value<AssetRectInfo>();
        if (info.maximum <= info.minimum) {
            continue;
        }
        const int minimum = qRound(info.minimum);
        switch (info.positionForTarget()) {
        case 0:
            geometry.minimum.setX(minimum);
            geometry.maximum.setWidth(qRound(info.maximum));
            break;
        case 1:
            geometry.minimum.setY(minimum);
            geometry.maximum.setHeight(qRound(info.maximum));
            break;
        case 2:
            geometry.minSize.setWidth(minimum);
            break;
        case 3:
            geometry.minSize.setHeight(minimum);
            break;
        }
    }
}
}

GeometryEditWidget::GeometryEditWidget(std::shared_ptr<Model> model, const QModelIndex &index, QSize frameSize, QObject *parent, int position)
    : AbstractParamWidget(std::move(model), index, parent)
    , m_monitor(pCore->getMonitor(m_model->monitorId))
{
    const auto type = index.data(Model::TypeRole).value<ParamType>();
    m_animated = Model::isAnimated(type);
    auto &g = m_geometry;
    g.profile = pCore->getCurrentFrameSize().expandedTo(QSize(1, 1));
    g.source = frameSize.isEmpty() ? g.profile : frameSize;
    const double sar = pCore->getCurrentSar();
    if (sar > 0) {
        g.source.setWidth(qMax(1, qRound(g.source.width() / sar)));
    }
    g.hasOpacity = index.data(Model::OpacityRole).toBool();
    g.opacityUnit = EffectGeometry::opacityScale(m_model->getAssetId());
    if (!m_animated) {
        g.minSize = QSize(1, 1);
    }
    if (type == ParamType::FakeRect || type == ParamType::AnimatedFakeRect) {
        setLimits(g, index.data(Model::FakeRectRole).toMap());
    }
    if (m_model->getAssetId() == QLatin1String("qtblend")) {
        m_rotation = m_model->getParamIndexFromName(QStringLiteral("rotation"));
        m_anchor = m_model->getParamIndexFromName(QStringLiteral("rotate_anchor"));
    }
    const QVariantList lower{g.minimum.x(), g.minimum.y(), g.minSize.width(), g.minSize.height(), m_animated ? 0 : 1, 0};
    const QVariantList upper{g.maximum.width(), g.maximum.height(), g.maximum.width(), g.maximum.height(), 99000, 100};
    const QVariantList defaults{0, 0, g.profile.width(), g.profile.height(), 100, 100};
    load(QStringLiteral("EffectGeometry"),
                   {{QStringLiteral("lower"), lower}, {QStringLiteral("upper"), upper}, {QStringLiteral("defaults"), defaults},
                    {QStringLiteral("hasOpacity"), g.hasOpacity}, {QStringLiteral("title"), m_animated ? QString() : index.data(Qt::DisplayRole).toString()}});
    connect(this, &StackItem::command, this, &GeometryEditWidget::handleCommand);
    connect(m_monitor, &Monitor::sceneChanged, this, [this](SceneType::MonitorSceneType scene) {
        if (scene == SceneType::MonitorSceneGeometry || scene == SceneType::MonitorSceneRotatedGeometry) {
            updateLock();
            if (!m_animated) {
                updateMonitor();
            }
        }
    });
    if (m_animated) {
        refreshAt(position);
    } else {
        slotRefresh();
    }
}

void GeometryEditWidget::loadGeometry(const QString &value)
{
    if (value.contains(QLatin1Char('%'))) {
        Mlt::Properties props;
        m_model->passProperties(props);
        props.set("rect", value.toUtf8().constData());
        const auto r = props.get_rect("rect");
        const auto size = m_geometry.profile;
        m_geometry.setRect(QRect(qRound(size.width() * r.x), qRound(size.height() * r.y), qRound(size.width() * r.w), qRound(size.height() * r.h)));
        m_geometry.opacity = r.o < 0 ? 1. : qBound(0., r.o / m_geometry.opacityUnit, 1.);
    } else if (!m_geometry.read(value)) {
        m_geometry.setRect(QRect(QPoint(), m_geometry.profile));
    }
    refreshFields();
}

void GeometryEditWidget::refreshAt(int position)
{
    const auto keyframes = m_model->getKeyframeModel();
    if (m_rotation.isValid()) {
        m_geometry.angle = keyframes->getInterpolatedValue(position, m_rotation).toDouble();
    }
    if (m_anchor.isValid()) {
        const auto anchor = keyframes->getInterpolatedValue(position, m_anchor).toString().split(QLatin1Char(' '), Qt::SkipEmptyParts);
        if (anchor.size() >= 2) {
            m_geometry.anchor = QPointF(anchor.at(0).toDouble(), anchor.at(1).toDouble());
        }
    }
    loadGeometry(keyframes->getInterpolatedValue(position, m_index).toString());
}

void GeometryEditWidget::slotRefresh()
{
    loadGeometry(m_index.data(Model::ValueRole).toString().simplified());
    updateMonitor();
}

void GeometryEditWidget::refreshFields()
{
    const auto &r = m_geometry.rect;
    setField("numbers", QVariantList{r.x(), r.y(), r.width(), r.height(), m_geometry.scale(), m_geometry.opacity * 100.});
}

void GeometryEditWidget::handleCommand(const QString &name, const QVariant &data)
{
    if (name == QLatin1String("edit")) {
        const auto edit = data.toMap();
        editField(edit.value(QStringLiteral("field")).toInt(), edit.value(QStringLiteral("number")).toDouble(), edit.value(QStringLiteral("undo")).toBool());
    } else if (name == QLatin1String("restore") && m_previewing) {
        // A scale or ratio preview can change several fields. Restore all of them before committing.
        m_geometry = m_beforeDrag;
        m_previewing = false;
        publish(-1, false);
    } else if (name == QLatin1String("lock")) {
        m_geometry.locked = data.toBool();
        updateLock();
    } else if (name == QLatin1String("action")) {
        applyAction(data.toString());
    }
}

void GeometryEditWidget::editField(int field, double value, bool undo)
{
    if (!undo && !m_previewing) {
        m_beforeDrag = m_geometry;
        m_previewing = true;
    }
    if (m_previewing) {
        m_geometry = m_beforeDrag;
    }
    auto &g = m_geometry;
    int component = -1;
    switch (field) {
    case 0:
    case 1:
        g.move(field == 0 ? qRound(value) : g.rect.x(), field == 1 ? qRound(value) : g.rect.y());
        component = field;
        break;
    case 2:
    case 3:
        g.resize(field, qRound(value));
        component = g.locked ? -1 : field;
        break;
    case 4:
        g.setScale(value);
        break;
    case 5:
        g.opacity = value / 100.;
        component = 4;
        break;
    default:
        return;
    }
    publish(component, undo);
}

void GeometryEditWidget::applyAction(const QString &action)
{
    static const QHash<QString, Qt::Alignment> alignments{
        {QStringLiteral("left"), Qt::AlignLeft}, {QStringLiteral("centerX"), Qt::AlignHCenter}, {QStringLiteral("right"), Qt::AlignRight},
        {QStringLiteral("top"), Qt::AlignTop}, {QStringLiteral("centerY"), Qt::AlignVCenter}, {QStringLiteral("bottom"), Qt::AlignBottom}};
    const auto alignment = alignments.value(action);
    if (alignment) {
        m_geometry.align(alignment);
    } else if (action == QLatin1String("original")) {
        m_geometry.original = !m_geometry.original;
        m_geometry.setRect(QRect(m_geometry.rect.topLeft(), m_geometry.source));
        setField("useSource", m_geometry.original);
        updateLock();
    } else if (action == QLatin1String("fit")) {
        m_geometry.fit(EffectGeometry::Fit::Frame);
    } else if (action == QLatin1String("width")) {
        m_geometry.fit(EffectGeometry::Fit::Width);
    } else if (action == QLatin1String("height")) {
        m_geometry.fit(EffectGeometry::Fit::Height);
    } else {
        return;
    }
    publish(-1, true);
}

void GeometryEditWidget::publish(int component, bool undo)
{
    refreshFields();
    if (m_animated) {
        Q_EMIT keyframeEdited(m_geometry.value(), component, undo);
    } else {
        updateMonitor();
        Q_EMIT valueChanged(m_index, m_geometry.value(), undo);
    }
}

void GeometryEditWidget::slotInitMonitor(bool active, bool outside)
{
    if (m_animated && active == m_active) {
        return;
    }
    m_inside = !outside;
    if (active != m_active) {
        m_active = active;
        if (active) {
            connect(m_monitor, &Monitor::effectChanged, this, &GeometryEditWidget::monitorRectChanged);
            if (!m_animated) {
                connect(m_monitor, &Monitor::seekPosition, this, &GeometryEditWidget::monitorSeek);
            }
        } else {
            disconnect(m_monitor, &Monitor::effectChanged, this, &GeometryEditWidget::monitorRectChanged);
            disconnect(m_monitor, &Monitor::seekPosition, this, &GeometryEditWidget::monitorSeek);
        }
    }
    updateLock();
    if (active && !m_animated) {
        m_monitor->setEffectKeyframe(true, outside);
        updateMonitor();
    }
}

void GeometryEditWidget::monitorSeek(int position)
{
    const int start = m_index.data(Model::ParentPositionRole).toInt();
    const bool inside = position >= start && position - start < m_index.data(Model::ParentDurationRole).toInt();
    if (m_inside != inside) {
        m_inside = inside;
        m_monitor->setEffectKeyframe(inside, !inside);
        updateMonitor();
    }
}

void GeometryEditWidget::monitorRectChanged(const QRectF &rect)
{
    if (!m_active || !m_inside || !m_model->isActive()) {
        return;
    }
    auto next = m_geometry;
    next.setRect(QRect(qRound(rect.x()), qRound(rect.y()), qRound(rect.width()), qRound(rect.height())));
    if (next.rect == m_geometry.rect) {
        return;
    }
    if (m_animated) {
        Q_EMIT monitorEdited(m_index, next.value());
    } else {
        m_geometry = next;
        refreshFields();
        Q_EMIT valueChanged(m_index, next.value(), true);
    }
}

void GeometryEditWidget::updateMonitor()
{
    if (m_active && m_inside && m_model->isActive()) {
        m_monitor->setUpEffectGeometry(m_geometry.rect);
    }
}

void GeometryEditWidget::updateLock()
{
    if (m_active && m_model->isActive()) {
        m_monitor->setEffectSceneProperty(QStringLiteral("lockratio"), m_geometry.locked ? m_geometry.aspect() : -1.);
    }
}
