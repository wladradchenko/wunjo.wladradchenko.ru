/*
    SPDX-FileCopyrightText: 2011 Till Theato <root@ttill.de>
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "keyframecontainer.hpp"
#include "assets/keyframes/model/corners/cornershelper.hpp"
#include "assets/keyframes/model/keyframemodel.hpp"
#include "assets/keyframes/model/keyframemodellist.hpp"
#include "assets/keyframes/model/rect/recthelper.hpp"
#include "assets/keyframes/model/rect/rotatedrecthelper.hpp"
#include "assets/keyframes/model/rotoscoping/rotohelper.hpp"
#include "assets/keyframes/view/keyframeview.hpp"
#include "assets/model/assetparametermodel.hpp"
#include "assets/view/widgets/keyframeimport.h"
#include "assets/view/widgets/valueparamwidget.hpp"
#include "core.h"
#include "wunjosettings.h"
#include "lumaliftgainparam.hpp"
#include "monitor/monitor.h"
#include "geometryeditwidget.hpp"
#include "assets/stackitem.hpp"
#include "curves/keyframe/keyframecurveeditor.h"

#include <KLocalizedString>
#include <KStandardAction>
#include <QGuiApplication>
#include <QClipboard>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonValue>
#include <utility>

struct
{
    mlt_keyframe_type t;
    const QChar s;
} keyframe_type_map[] = {
    // Map keyframe type to any single character except numeric values.
    {mlt_keyframe_discrete, QChar('|')},
    {mlt_keyframe_discrete, QChar('!')},
    {mlt_keyframe_linear, QChar()},
    {mlt_keyframe_smooth, QChar('~')},
    {mlt_keyframe_smooth_loose, QChar('~')},
    {mlt_keyframe_smooth_natural, QChar('$')},
    {mlt_keyframe_smooth_tight, QChar('-')},
    {mlt_keyframe_sinusoidal_in, QChar('a')},
    {mlt_keyframe_sinusoidal_out, QChar('b')},
    {mlt_keyframe_sinusoidal_in_out, QChar('c')},
    {mlt_keyframe_quadratic_in, QChar('d')},
    {mlt_keyframe_quadratic_out, QChar('e')},
    {mlt_keyframe_quadratic_in_out, QChar('f')},
    {mlt_keyframe_cubic_in, QChar('g')},
    {mlt_keyframe_cubic_out, QChar('h')},
    {mlt_keyframe_cubic_in_out, QChar('i')},
    {mlt_keyframe_quartic_in, QChar('j')},
    {mlt_keyframe_quartic_out, QChar('k')},
    {mlt_keyframe_quartic_in_out, QChar('l')},
    {mlt_keyframe_quintic_in, QChar('m')},
    {mlt_keyframe_quintic_out, QChar('n')},
    {mlt_keyframe_quintic_in_out, QChar('o')},
    {mlt_keyframe_exponential_in, QChar('p')},
    {mlt_keyframe_exponential_out, QChar('q')},
    {mlt_keyframe_exponential_in_out, QChar('r')},
    {mlt_keyframe_circular_in, QChar('s')},
    {mlt_keyframe_circular_out, QChar('t')},
    {mlt_keyframe_circular_in_out, QChar('u')},
    {mlt_keyframe_back_in, QChar('v')},
    {mlt_keyframe_back_out, QChar('w')},
    {mlt_keyframe_back_in_out, QChar('x')},
    {mlt_keyframe_elastic_in, QChar('y')},
    {mlt_keyframe_elastic_out, QChar('z')},
    {mlt_keyframe_elastic_in_out, QChar('A')},
    {mlt_keyframe_bounce_in, QChar('B')},
    {mlt_keyframe_bounce_out, QChar('C')},
    {mlt_keyframe_bounce_in_out, QChar('D')},
};

static mlt_keyframe_type str_to_keyframe_type(const QChar s)
{
    int map_count = sizeof(keyframe_type_map) / sizeof(*keyframe_type_map);
    for (int i = 0; i < map_count; i++) {
        if (s == keyframe_type_map[i].s) {
            return keyframe_type_map[i].t;
        }
    }
    return mlt_keyframe_linear;
}

KeyframeContainer::KeyframeContainer(std::shared_ptr<AssetParameterModel> model, QModelIndex index, QSize frameSize, QObject *parent)
    : QObject(parent)
    , m_model(model)
    , m_index(index)
    , m_panel(new StackItem(this))
    , m_monitorHelper(nullptr)
    , m_neededScene(SceneType::MonitorSceneDefault)
    , m_sourceFrameSize(frameSize.isValid() && !frameSize.isNull() ? frameSize : pCore->getCurrentFrameSize())
{
    m_isRelative = m_model->data(m_index, AssetParameterModel::RelativePosRole).toBool();

    bool ok = false;
    int duration = m_model->data(m_index, AssetParameterModel::ParentDurationRole).toInt(&ok);
    Q_ASSERT(ok);
    m_model->prepareKeyframes();
    m_keyframes = m_model->getKeyframeModel();
    m_keyframeview = new KeyframeView(m_keyframes, duration, m_isRelative, this);
    m_curve = new KeyframeCurveEditor(m_keyframes, m_isRelative, this);
    m_curve->setDuration(duration);
    m_lastFrame = qMax(0, duration - 1);
    const bool isColorWheel = index.data(AssetParameterModel::TypeRole).value<ParamType>() == ParamType::ColorWheel;
    QVariantList types;
    const auto labels = KeyframeModel::getKeyframeTypes();
    for (auto it = labels.cbegin(); it != labels.cend(); ++it) {
        const auto type = it.key();
        const bool standard = type == KeyframeType::Linear || type == KeyframeType::Discrete || type == KeyframeType::CurveSmooth;
        const auto icon = type == KeyframeType::Discrete ? QStringLiteral("keyframe") :
                          type == KeyframeType::Linear ? QStringLiteral("linear") : QStringLiteral("draw-bezier-curves");
        types.append(QVariantMap{{QStringLiteral("label"), it.value()}, {QStringLiteral("value"), int(type)},
                                 {QStringLiteral("symbol"), icon}, {QStringLiteral("standard"), standard}});
    }
    const int defaultType = WunjoSettings::defaultkeyframeinterp();
    m_panel->load(QStringLiteral("KeyframePanel"), {
        {QStringLiteral("ruler"), QVariant::fromValue<QQuickItem *>(m_keyframeview)},
        {QStringLiteral("controller"), QVariant::fromValue(m_curve)},
        {QStringLiteral("types"), types},
        {QStringLiteral("lastFrame"), m_lastFrame},
        {QStringLiteral("allowImport"), !isColorWheel},
        {QStringLiteral("linearOnly"), m_model->getAssetId() == QLatin1String("rotoscoping")},
        {QStringLiteral("defaultType"), defaultType == KeyframeType::Curve ? int(KeyframeType::CurveSmooth) : defaultType},
        {QStringLiteral("seekOnSelect"), WunjoSettings::keyframeseek()},
        {QStringLiteral("limitAutomatic"), WunjoSettings::limitAutoKeyframes() > 0},
    });
    m_rows.append(m_panel->formRow());
    connect(m_panel, &StackItem::command, this, &KeyframeContainer::handleCommand);
    connect(m_curve, &KeyframeCurveEditor::activateEffect, this, &KeyframeContainer::activateEffect);
    connect(m_curve, &KeyframeCurveEditor::seekToPos, this, &KeyframeContainer::slotSeekToPos);
    connect(this, &KeyframeContainer::addRemove, this, &KeyframeContainer::slotAddRemove);
    connect(this, &KeyframeContainer::goToPrevious, this, &KeyframeContainer::slotGoToPrev);
    connect(this, &KeyframeContainer::goToNext, this, &KeyframeContainer::slotGoToNext);
    connect(pCore->getMonitor(m_model->monitorId), &Monitor::seekPosition, this, &KeyframeContainer::monitorSeek, Qt::DirectConnection);
    connect(pCore.get(), &Core::disconnectEffectStack, this, &KeyframeContainer::disconnectEffectStack, Qt::DirectConnection);
    m_keyframeview->slotOnFocus();
    connect(m_keyframeview, &KeyframeView::seekToPos, this, &KeyframeContainer::slotSeekToPos);
    connect(m_keyframeview, &KeyframeView::atKeyframe, this, &KeyframeContainer::slotAtKeyframe);
    connect(m_keyframeview, &KeyframeView::modified, this, &KeyframeContainer::slotRefreshParams);
    connect(m_keyframeview, &KeyframeView::activateEffect, this, &KeyframeContainer::activateEffect);
    connect(m_keyframeview, &KeyframeView::goToNext, this, &KeyframeContainer::slotGoToNext);
    connect(m_keyframeview, &KeyframeView::goToPrevious, this, &KeyframeContainer::slotGoToPrev);
    if (isColorWheel) {
        addParameter(index);
    }
}

KeyframeContainer::~KeyframeContainer() {}

void KeyframeContainer::disconnectEffectStack()
{
    Monitor *monitor = pCore->getMonitor(m_model->monitorId);
    disconnect(monitor, &Monitor::seekPosition, this, &KeyframeContainer::monitorSeek);
}

void KeyframeContainer::monitorSeek(int pos)
{
    int in = 0;
    int out = 0;
    bool canHaveZone = m_model->getOwnerId().type == WunjoObjectType::Master || m_model->getOwnerId().type == WunjoObjectType::TimelineTrack;
    if (canHaveZone) {
        bool ok = false;
        in = m_model->data(m_index, AssetParameterModel::InRole).toInt(&ok);
        out = m_model->data(m_index, AssetParameterModel::OutRole).toInt(&ok);
        Q_ASSERT(ok);
    }
    if (in == 0 && out == 0) {
        in = pCore->getItemPosition(m_model->getOwnerId());
        out = in + pCore->getItemDuration(m_model->getOwnerId());
    }
    bool isInRange = pos >= in && pos < out;
    connectMonitor(isInRange && m_model->isActive());
    m_panel->setField("canToggle", isInRange && pos > in);
    int framePos = qBound(in, pos, out) - in;
    if (isInRange && framePos != m_frame) {
        slotSetPosition(framePos, false);
    }
}

void KeyframeContainer::slotEditKeyframeType(int type)
{
    QList<int> frames;
    if (m_keyframes->selectedKeyframes().count() > 0) {
        for (auto &p : m_keyframes->selectedKeyframes()) {
            frames << m_keyframes->getPosAtIndex(p).frames(pCore->getCurrentFps());
        }
    } else {
        frames << getPosition();
    }
    if (frames.isEmpty()) {
        return;
    }
    m_keyframeview->slotEditFramesType(frames, type, m_index);
    m_panel->setField("interpolation", type);
    Q_EMIT activateEffect();
}

void KeyframeContainer::slotRefreshParams()
{
    int pos = getPosition();
    KeyframeType::KeyframeEnum keyType = m_keyframes->keyframeType(GenTime(pos, pCore->getCurrentFps()));
    m_panel->setField("interpolation", int(keyType));
    for (const auto &w : m_parameters) {
        auto type = m_model->data(w.first, AssetParameterModel::TypeRole).value<ParamType>();
        if (type == ParamType::AnimatedFakePoint || type == ParamType::AnimatedPoint || type == ParamType::KeyframeParam || type == ParamType::Color) {
            static_cast<ValueParamWidget *>(w.second)->setValue(m_keyframes->getInterpolatedValue(pos, w.first));
        } else if (type == ParamType::AnimatedRect || type == ParamType::AnimatedFakeRect) {
            static_cast<GeometryEditWidget *>(w.second)->refreshAt(pos);
        } else if (type == ParamType::ColorWheel) {
            (static_cast<LumaLiftGainParam *>(w.second)->slotRefresh(pos));
        }
    }
    if (m_monitorHelper && m_model->isActive() && m_panel->isEnabled()) {
        m_monitorHelper->refreshParamsWhenReady(pos);
    }
}
void KeyframeContainer::slotSetPosition(int pos, bool update)
{
    pos = pos < 0 ? m_frame : qBound(0, pos, m_lastFrame);
    m_frame = pos;
    m_panel->setField("frame", pos);
    m_keyframeview->slotSetPosition(pos, true);
    slotAtKeyframe(m_keyframes->hasKeyframe(pos + (m_isRelative ? 0 : pCore->getItemIn(m_keyframes->getOwnerId()))), m_keyframes->singleKeyframe());
    m_panel->setField("canToggle", pos > 0);
    slotRefreshParams();

    if (update) {
        const auto owner = m_model->getOwnerId().type;
        const bool zone = owner == WunjoObjectType::Master || owner == WunjoObjectType::TimelineTrack;
        Q_EMIT seekToPos(pos + (zone ? m_index.data(AssetParameterModel::InRole).toInt() : 0));
    }
}

int KeyframeContainer::getPosition() const
{
    return m_frame + (m_isRelative ? 0 : pCore->getItemIn(m_model->getOwnerId()));
}

void KeyframeContainer::slotAtKeyframe(bool atKeyframe, bool singleKeyframe)
{
    m_panel->setField("atKey", atKeyframe);

    int pos = pCore->getMonitorPosition(m_model->monitorId);
    bool outside = !pCore->itemContainsPos(m_keyframes->getOwnerId(), pos);
    Q_EMIT updateEffectKeyframe(atKeyframe || singleKeyframe, outside);
    bool enableWidgets = (m_monitorActive && atKeyframe) || singleKeyframe;
    m_panel->setField("canEdit", enableWidgets);
    for (const auto &w : m_parameters) {
        if (w.second) {
            w.second->setEnabled(enableWidgets);
        }
    }
}

void KeyframeContainer::slotRefresh()
{
    // update duration
    bool ok = false;
    int duration = m_model->data(m_index, AssetParameterModel::ParentDurationRole).toInt(&ok);
    Q_ASSERT(ok);
    int in = m_model->data(m_index, AssetParameterModel::InRole).toInt(&ok);
    Q_ASSERT(ok);
    int out = in + duration;
    setDuration(duration);
    if (m_model->monitorId == Wunjo::ProjectMonitor) {
        monitorSeek(pCore->getMonitorPosition());
    } else {
        int pos = m_frame;
        bool isInRange = pos >= in && pos < out;
        qDebug() << "::: MONITOR SEEK FROM KFRW2: " << (isInRange && m_model->isActive());
        connectMonitor(isInRange && m_model->isActive());
        m_panel->setField("canToggle", isInRange && pos > in);
        int framePos = qBound(in, pos, out) - in;
        if (isInRange && framePos != m_frame) {
            slotSetPosition(framePos, false);
        }
    }
    slotRefreshParams();
}

void KeyframeContainer::setDuration(int duration)
{
    slotAtKeyframe(m_keyframes->hasKeyframe(getPosition()), m_keyframes->singleKeyframe());
    // Unselect keyframes that are outside range if any
    QVector<int> toDelete;
    int offset = m_isRelative ? 0 : pCore->getItemIn(m_keyframes->getOwnerId());
    for (auto &p : m_keyframes->selectedKeyframes()) {
        int kfPos = m_keyframes->getPosAtIndex(p).frames(pCore->getCurrentFps());
        if (kfPos < offset || kfPos >= offset + duration) {
            toDelete << p;
        }
    }
    for (auto &p : toDelete) {
        m_keyframes->removeFromSelected(p);
    }
    m_keyframeview->setDuration(duration);
    m_curve->setDuration(duration);
    m_lastFrame = qMax(0, duration - 1);
    m_panel->setField("lastFrame", m_lastFrame);
    if (m_frame > m_lastFrame) {
        slotSetPosition(m_lastFrame, false);
    }
}
void KeyframeContainer::resetKeyframes()
{
    // update duration
    bool ok = false;
    int duration = m_model->data(m_index, AssetParameterModel::ParentDurationRole).toInt(&ok);
    Q_ASSERT(ok);
    m_model->data(m_index, AssetParameterModel::InRole).toInt(&ok);
    Q_ASSERT(ok);
    // reset keyframes
    m_keyframes->refresh();
    // m_model->dataChanged(QModelIndex(), QModelIndex());
    setDuration(duration);
    slotRefreshParams();
}

void KeyframeContainer::initNeededSceneAndHelper()
{
    // Loop over all parameters to determine the needed scene and helper
    m_monitorHelper = nullptr;
    m_neededScene = SceneType::MonitorSceneDefault;
    for (int i = 0; i < m_model->rowCount(); ++i) {
        QModelIndex index = m_model->index(i, 0);
        auto type = m_model->data(index, AssetParameterModel::TypeRole).value<ParamType>();
        const QString assetId = m_model->getAssetId();
        if (assetId == QLatin1String("qtblend")) {
            m_neededScene = SceneType::MonitorSceneRotatedGeometry;
            m_monitorHelper = new RotatedRectHelper(pCore->getMonitor(m_model->monitorId), m_model, this);
            break;
        } else if (type == ParamType::Roto_spline) {
            m_neededScene = SceneType::MonitorSceneRoto;
            m_monitorHelper = new RotoHelper(pCore->getMonitor(m_model->monitorId), m_model, this);
            break;
        } else if (type == ParamType::AnimatedRect || type == ParamType::AnimatedFakeRect) {
            m_neededScene = SceneType::MonitorSceneGeometry;
            m_monitorHelper = new KeyframeMonitorHelper(pCore->getMonitor(m_model->monitorId), m_model, m_neededScene, this);
            break;
        } else if (assetId == QLatin1String("frei0r.c0rners")) {
            m_neededScene = SceneType::MonitorSceneCorners;
            m_monitorHelper = new CornersHelper(pCore->getMonitor(m_model->monitorId), m_model, this);
            break;
        } else if (assetId == QLatin1String("frei0r.alpha0ps_alphaspot") || assetId.contains(QLatin1String("frei0r.alphaspot"))) {
            m_neededScene = SceneType::MonitorSceneGeometry;
            m_monitorHelper = new RectHelper(pCore->getMonitor(m_model->monitorId), m_model, this);
            break;
        }
    }
    if (m_monitorHelper) {
        connect(this, &KeyframeContainer::addIndex, m_monitorHelper, &KeyframeMonitorHelper::addIndex);
    }
}

void KeyframeContainer::addParameter(const QPersistentModelIndex &index)
{
    const auto type = index.data(AssetParameterModel::TypeRole).value<ParamType>();
    if (type == ParamType::AnimatedRect || type == ParamType::AnimatedFakeRect) {
        QVector<QString> tabname = QVector<QString>() << i18n("X position") << i18n("Y position") << i18n("Width") << i18n("Height");
        if (m_model->data(index, AssetParameterModel::OpacityRole).toBool()) {
            tabname.append(i18n("Opacity"));
        }
        for (int i = 0; i < tabname.size(); i++) {
            addCurveEditor(index, tabname[i], i);
        }
    } else if (type == ParamType::KeyframeParam) {
        addCurveEditor(index);
    } else {
        m_copyFields.append({index, -1});
        m_parameterNames.append(index.data(Qt::DisplayRole).toString());
    }
    m_panel->setField("channels", m_channels);
    m_panel->setField("parameters", m_parameterNames);

    QString label;
    StackItem *paramWidget = nullptr;
    if (type == ParamType::AnimatedRect || type == ParamType::AnimatedFakeRect) {
        Q_EMIT addIndex(index);
        m_geom = new GeometryEditWidget(m_model, index, m_sourceFrameSize, this, getPosition());
        connect(m_geom, &GeometryEditWidget::keyframeEdited, this, [this, index](const QString &value, int component, bool undo) {
            Q_EMIT activateEffect();
            QUndoCommand preview;
            m_keyframes->updateKeyframe(GenTime(getPosition(), pCore->getCurrentFps()), value, component, index, undo ? nullptr : &preview);
            if (!undo) {
                preview.redo();
            }
        });
        connect(m_geom, &GeometryEditWidget::monitorEdited, this, &KeyframeContainer::slotUpdateKeyframesFromMonitor);
        paramWidget = m_geom;
    } else if (type == ParamType::ColorWheel) {
        auto colorWheelWidget = new LumaLiftGainParam(m_model, getPosition(), this);
        connect(colorWheelWidget, &LumaLiftGainParam::valuesChanged, this,
                [this](const QList<QModelIndex> &indexes, const QStringList &sourceList, const QStringList &list, bool createUndo) {
                    Q_EMIT activateEffect();
                    QUndoCommand preview;
                    m_keyframes->updateMultiKeyframe(GenTime(getPosition(), pCore->getCurrentFps()), sourceList, list, indexes, createUndo ? nullptr : &preview);
                    if (!createUndo) {
                        preview.redo();
                    }
                });
        paramWidget = colorWheelWidget;
    } else if (type == ParamType::Roto_spline) {
        Q_EMIT addIndex(index);
    } else {
        const QString paramName = index.data(AssetParameterModel::NameRole).toString();
        const QString asset = m_model->getAssetId();
        const bool rotation = asset == QLatin1String("qtblend") && paramName == QLatin1String("rotation");
        const bool alphaSpot = asset.contains(QLatin1String("frei0r.alphaspot")) || asset == QLatin1String("frei0r.alpha0ps_alphaspot");
        const bool spotGeometry = alphaSpot && (paramName.contains(QLatin1String("Position X")) || paramName.contains(QLatin1String("Position Y")) ||
                                                paramName.contains(QLatin1String("Size X")) || paramName.contains(QLatin1String("Size Y")));
        // Only the first eight corner parameters are coordinates.
        const bool corner = asset == QLatin1String("frei0r.c0rners") && paramName.toInt() < 8;
        if (type == ParamType::AnimatedPoint || type == ParamType::AnimatedFakePoint || rotation || (type == ParamType::KeyframeParam && (corner || spotGeometry))) {
            Q_EMIT addIndex(index);
        }
        auto *editor = new ValueParamWidget(m_model, index, this, m_keyframes->getInterpolatedValue(getPosition(), index));
        connect(editor, &AbstractParamWidget::disableCurrentFilter, this, &KeyframeContainer::disableCurrentFilter);
        connect(editor, &AbstractParamWidget::valueChanged, this, [this, type](const QModelIndex &ix, const QString &text, bool createUndo) {
            Q_EMIT activateEffect();
            const QVariant value = type == ParamType::KeyframeParam ? QVariant(text.toDouble()) : QVariant(text);
            QUndoCommand preview;
            m_keyframes->updateKeyframe(GenTime(getPosition(), pCore->getCurrentFps()), value, -1, ix, createUndo ? nullptr : &preview);
            if (!createUndo) {
                preview.redo();
            }
        });
        paramWidget = editor;
        label = index.data(Qt::DisplayRole).toString();
    }
    m_parameters[index] = paramWidget;
    if (paramWidget) {
        m_rows.append(paramWidget->formRow(label));
    }
}

void KeyframeContainer::slotInitMonitor(bool active, bool)
{
    connectMonitor(active);
    Monitor *monitor = pCore->getMonitor(m_model->monitorId);
    if (m_keyframeview) {
        m_keyframeview->initKeyframePos();
        connect(monitor, &Monitor::updateScene, m_keyframeview, &KeyframeView::slotModelChanged, Qt::UniqueConnection);
    }
    connect(monitor, &Monitor::updateScene, m_curve, &KeyframeCurveEditor::changed, Qt::UniqueConnection);
    if (m_monitorHelper) {
        m_monitorHelper->refreshParamsWhenReady(getPosition());
    }
}

void KeyframeContainer::connectMonitor(bool active)
{
    if (m_monitorHelper) {
        if (m_model->isActive()) {
            connect(m_monitorHelper, &KeyframeMonitorHelper::updateKeyframeData, this, &KeyframeContainer::slotUpdateKeyframesFromMonitor,
                    Qt::UniqueConnection);
            if (m_monitorHelper->connectMonitor(active)) {
                slotRefreshParams();
            }
        } else {
            m_monitorHelper->connectMonitor(false);
            disconnect(m_monitorHelper, &KeyframeMonitorHelper::updateKeyframeData, this, &KeyframeContainer::slotUpdateKeyframesFromMonitor);
        }
    }

    if (m_geom) {
        m_geom->slotInitMonitor(active && m_model->isActive(), false);
    }
    if (m_monitorActive == active) {
        return;
    }
    Monitor *monitor = pCore->getMonitor(m_model->monitorId);
    if (active) {
        connect(monitor, &Monitor::addRemoveKeyframe, this, &KeyframeContainer::slotAddRemove, Qt::UniqueConnection);
        connect(monitor, &Monitor::seekToKeyframe, this, &KeyframeContainer::slotSeekToKeyframe, Qt::UniqueConnection);
        connect(this, &KeyframeContainer::updateEffectKeyframe, monitor, &Monitor::setEffectKeyframe, Qt::UniqueConnection);
    } else {
        disconnect(monitor, &Monitor::addRemoveKeyframe, this, &KeyframeContainer::slotAddRemove);
        disconnect(monitor, &Monitor::seekToKeyframe, this, &KeyframeContainer::slotSeekToKeyframe);
    }
    m_monitorActive = active;
    if (m_geom && active) {
        m_keyframeview->initKeyframePos();
    }
}

void KeyframeContainer::slotUpdateKeyframesFromMonitor(const QPersistentModelIndex &index, const QVariant &res)
{
    Q_EMIT activateEffect();
    QVariant result = res;
    if (m_keyframes->isEmpty()) {
        QStringList updated = res.toString().split(QLatin1Char(' '), Qt::SkipEmptyParts);
        if (updated.count() == 4) {
            // Check if we need to add opacity
            const QString currentValue = m_model->getKeyframeModel()->getInterpolatedValue(0, index).toString();
            const QStringList parts = currentValue.split(QLatin1Char(' '), Qt::SkipEmptyParts);
            if (parts.count() == 5) {
                // Add missing opacity
                updated << parts.at(4);
                result = updated.join(QLatin1Char(' '));
            }
        }

        GenTime pos(((m_isRelative ? 0 : pCore->getItemIn(m_model->getOwnerId()))) + m_frame, pCore->getCurrentFps());
        if (m_frame > 0) {
            // First add keyframe at start of the clip
            GenTime pos0(m_isRelative ? 0 : pCore->getItemIn(m_model->getOwnerId()), pCore->getCurrentFps());
            m_keyframes->addKeyframe(pos0, KeyframeType::Linear);
            m_keyframes->updateKeyframe(pos0, result, -1, index);
            // For rotoscoping, don't add a second keyframe at cursor pos
            auto type = m_model->data(index, AssetParameterModel::TypeRole).value<ParamType>();
            if (type == ParamType::Roto_spline) {
                if (m_model->monitorId == Wunjo::ClipMonitor) {
                    // Clip monitor does not always refresh on first keyframe for some reason
                    pCore->getMonitor(m_model->monitorId)->forceMonitorRefresh();
                }
                return;
            }
        }
        // Next add keyframe at playhead position
        m_keyframes->addKeyframe(pos, KeyframeType::Linear);
        m_keyframes->updateKeyframe(pos, result, -1, index);
        return;
    }
    int framePos = getPosition();
    GenTime pos(framePos, pCore->getCurrentFps());
    if (WunjoSettings::autoKeyframe() && m_neededScene != SceneType::MonitorSceneDefault) {
        if (!m_keyframes->hasKeyframe(framePos)) {
            // Auto add keyframe
            m_keyframes->addKeyframe(pos, KeyframeType::Linear);
        } else if (m_monitorHelper && m_monitorHelper->isPlaying()) {
            // Don't try to modify a keyframe when playing in monitor
            return;
        }
    }
    if (m_keyframes->hasKeyframe(framePos) || m_keyframes->singleKeyframe()) {
        QStringList updated = res.toString().split(QLatin1Char(' '), Qt::SkipEmptyParts);
        if (updated.count() == 4) {
            // Check if we need to add opacity
            const QString currentValue = m_model->getKeyframeModel()->getInterpolatedValue(framePos, index).toString();
            const QStringList parts = currentValue.split(QLatin1Char(' '), Qt::SkipEmptyParts);
            if (parts.count() == 5) {
                // Add missing opacity
                updated << parts.at(4);
                result = updated.join(QLatin1Char(' '));
            }
        }
        m_keyframes->updateKeyframe(pos, result, -1, index);
    } else {
        qDebug() << "==== NO KFR AT: " << framePos;
    }
}

SceneType::MonitorSceneType KeyframeContainer::requiredScene() const
{
    qDebug() << "// // // RESULTING REQUIRED SCENE: " << m_neededScene;
    return m_neededScene;
}

bool KeyframeContainer::keyframesVisible() const
{
    return m_panel->isVisible();
}

void KeyframeContainer::showKeyframes(bool enable)
{
    if (enable != keyframesVisible()) {
        m_panel->setVisible(enable);
    }
}

void KeyframeContainer::slotCopyKeyframes()
{
    QJsonDocument effectDoc = m_model->toJson({}, false);
    if (effectDoc.isEmpty()) {
        return;
    }
    QClipboard *clipboard = QGuiApplication::clipboard();
    clipboard->setText(QString(effectDoc.toJson()));
    pCore->displayMessage(i18n("Keyframes copied"), InformationMessage);
}

void KeyframeContainer::slotPasteKeyframeFromClipBoard()
{
    QClipboard *clipboard = QGuiApplication::clipboard();
    QString values = clipboard->text();
    auto json = QJsonDocument::fromJson(values.toUtf8());
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };
    if (!json.isArray()) {
        pCore->displayMessage(i18n("No valid keyframe data in clipboard"), InformationMessage);
        return;
    }
    auto list = json.array();
    QMap<QString, QMap<std::pair<int, QChar>, QVariant>> storedValues;
    for (const auto &entry : std::as_const(list)) {
        if (!entry.isObject()) {
            qDebug() << "Warning : Skipping invalid marker data";
            continue;
        }
        auto entryObj = entry.toObject();
        if (!entryObj.contains(QLatin1String("name"))) {
            qDebug() << "Warning : Skipping invalid marker data (does not contain name)";
            continue;
        }

        ParamType kfrType = entryObj[QLatin1String("type")].toVariant().value<ParamType>();
        if (m_model->isAnimated(kfrType)) {
            QMap<std::pair<int, QChar>, QVariant> values;
            if (kfrType == ParamType::Roto_spline) {
                auto value = entryObj.value(QLatin1String("value"));
                if (value.isObject()) {
                    QJsonObject obj = value.toObject();
                    QStringList keys = obj.keys();
                    for (auto &k : keys) {
                        values.insert({k.toInt(), QChar()}, obj.value(k));
                    }
                } else if (value.isArray()) {
                    auto list = value.toArray();
                    for (const auto &entry : std::as_const(list)) {
                        if (!entry.isObject()) {
                            qDebug() << "Warning : Skipping invalid category data";
                            continue;
                        }
                        QJsonObject obj = entry.toObject();
                        QStringList keys = obj.keys();
                        for (auto &k : keys) {
                            values.insert({k.toInt(), QChar()}, obj.value(k));
                        }
                    }
                } else {
                    pCore->displayMessage(i18n("No valid keyframe data in clipboard"), InformationMessage);
                    qDebug() << "::: Invalid ROTO VALUE, ABORTING PASTE\n" << value;
                    return;
                }
            } else {
                const QString value = entryObj.value(QLatin1String("value")).toString();
                if (value.isEmpty()) {
                    pCore->displayMessage(i18n("No valid keyframe data in clipboard"), InformationMessage);
                    qDebug() << "::: Invalid KFR VALUE, ABORTING PASTE\n" << value;
                    return;
                }
                const QStringList stringVals = value.split(QLatin1Char(';'), Qt::SkipEmptyParts);
                for (auto &val : stringVals) {
                    QChar separator;
                    QString timeVal = val.section(QLatin1Char('='), 0, 0);
                    if (!timeVal.isEmpty() && !timeVal.back().isDigit()) {
                        separator = timeVal.back();
                        timeVal.chop(1);
                    }
                    int position = m_model->time_to_frames(timeVal);
                    values.insert({position, separator}, val.section(QLatin1Char('='), 1));
                }
            }
            storedValues.insert(entryObj[QLatin1String("name")].toString(), values);
        } else {
            const QString value = entryObj.value(QLatin1String("value")).toString();
            QMap<std::pair<int, QChar>, QVariant> values;
            values.insert({0, QChar()}, value);
            storedValues.insert(entryObj[QLatin1String("name")].toString(), values);
        }
    }
    int destPos = getPosition();

    std::vector<QPersistentModelIndex> indexes = m_keyframes->getIndexes();
    for (const auto &ix : indexes) {
        auto paramName = m_model->data(ix, AssetParameterModel::NameRole).toString();
        if (storedValues.contains(paramName) && !storedValues.value(paramName).isEmpty()) {
            KeyframeModel *km = m_keyframes->getKeyModel(ix);
            const QMap<std::pair<int, QChar>, QVariant> values = storedValues.value(paramName);
            int offset = values.firstKey().first;
            QMapIterator<std::pair<int, QChar>, QVariant> i(values);
            while (i.hasNext()) {
                i.next();
                mlt_keyframe_type type = str_to_keyframe_type(i.key().second);
                km->addKeyframe(GenTime(destPos + i.key().first - offset, pCore->getCurrentFps()), KeyframeModel::convertFromMltType(type), i.value(), true,
                                undo, redo);
            }
        } else {
            qDebug() << "::: NOT FOUND PARAM: " << paramName << " in list: " << storedValues.keys();
        }
    }
    pCore->pushUndo(undo, redo, i18n("Paste keyframe"));
}

void KeyframeContainer::slotCopySelectedKeyframes()
{
    const auto results = m_keyframes->selectedKeyframes();
    if (results.isEmpty()) {
        slotCopyValueAtCursorPos();
        return;
    }
    QJsonDocument effectDoc = m_model->toJson(results, false);
    if (effectDoc.isEmpty()) {
        pCore->displayMessage(i18n("Cannot copy current parameter values"), InformationMessage);
        return;
    }
    QClipboard *clipboard = QGuiApplication::clipboard();
    clipboard->setText(QString(effectDoc.toJson()));
    pCore->displayMessage(i18n("Current values copied"), InformationMessage);
}

void KeyframeContainer::slotCopyValueAtCursorPos()
{
    QJsonDocument effectDoc = m_model->valueAsJson(getPosition(), false);
    if (effectDoc.isEmpty()) {
        return;
    }
    QClipboard *clipboard = QGuiApplication::clipboard();
    clipboard->setText(QString(effectDoc.toJson()));
    pCore->displayMessage(i18n("Current values copied"), InformationMessage);
}

void KeyframeContainer::slotImportKeyframes()
{
    const int start = m_isRelative ? 0 : m_index.data(AssetParameterModel::ParentInRole).toInt();
    const int duration = m_index.data(AssetParameterModel::ParentDurationRole).toInt();
    auto *dialog = new KeyframeImport(QGuiApplication::clipboard()->text(), m_model, start, duration, this);
    dialog->show(m_panel->ownerWindow(), m_panel);
}

void KeyframeContainer::slotAddRemove(bool addOnly)
{
    Q_EMIT activateEffect();
    int position = getPosition();
    if (m_keyframes->hasKeyframe(position)) {
        if (addOnly) {
            // Do nothing
            return;
        }
        QVector<int> selectedPositions;
        for (auto &kf : m_keyframes->selectedKeyframes()) {
            if (kf > 0) {
                selectedPositions << m_keyframes->getPosAtIndex(kf).frames(pCore->getCurrentFps());
            }
        }
        if (selectedPositions.contains(position)) {
            // Delete all selected keyframes
            slotRemoveKeyframe(selectedPositions);
        } else {
            slotRemoveKeyframe({position});
        }
    } else {
        // when playing, limit the keyframe interval
        bool addOnPlay = m_monitorHelper && m_monitorHelper->isPlaying();
        if (addOnPlay && WunjoSettings::limitAutoKeyframes() > 0) {
            if (m_lastKeyframePos < 0) {
                m_lastKeyframePos = position;
            } else if (position < m_lastKeyframePos) {
                m_lastKeyframePos = -1;
            } else if (position - m_lastKeyframePos < WunjoSettings::limitAutoKeyframes()) {
                // Abort keyframe
                return;
            } else {
                // Proceed
                m_lastKeyframePos = position;
            }
        }
        if (slotAddKeyframe(position) && !addOnPlay) {
            GenTime pos(position, pCore->getCurrentFps());
            int currentIx = m_keyframes->getIndexForPos(pos);
            if (currentIx > -1) {
                m_keyframes->setSelectedKeyframes({currentIx});
                m_keyframes->setActiveKeyframe(currentIx);
            }
        }
    }
}
bool KeyframeContainer::slotAddKeyframe(int pos)
{
    if (pos < 0) {
        pos = getPosition();
    }
    return m_keyframes->addKeyframe(GenTime(pos, pCore->getCurrentFps()), KeyframeType::KeyframeEnum(WunjoSettings::defaultkeyframeinterp()));
}
void KeyframeContainer::slotRemoveKeyframe(const QVector<int> &positions)
{
    if (m_keyframes->singleKeyframe()) {
        // Don't allow zero keyframe
        pCore->displayMessage(i18n("Cannot remove the last keyframe"), MessageType::ErrorMessage, 500);
        return;
    }
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };
    for (int pos : positions) {
        if (pos == 0) {
            // Don't allow moving first keyframe
            continue;
        }
        m_keyframes->removeKeyframeWithUndo(GenTime(pos, pCore->getCurrentFps()), undo, redo);
    }
    pCore->pushUndo(undo, redo, i18np("Remove keyframe", "Remove keyframes", positions.size()));
}

void KeyframeContainer::slotGoToPrev()
{
    Q_EMIT activateEffect();
    bool ok;
    int position = getPosition();
    if (position == 0 || m_frame == 0) {
        // No keyframe before
        return;
    }

    int offset = m_isRelative ? 0 : pCore->getItemIn(m_keyframes->getOwnerId());
    auto prev = m_keyframes->getPrevKeyframe(GenTime(position, pCore->getCurrentFps()), &ok);

    if (ok) {
        slotSeekToPos(qMax(0, int(prev.first.frames(pCore->getCurrentFps())) - offset));
    } else {
        // Seek to start
        slotSeekToPos(0);
    }
}
void KeyframeContainer::slotGoToNext()
{
    Q_EMIT activateEffect();
    bool ok;
    int duration = m_model->data(m_index, AssetParameterModel::ParentDurationRole).toInt(&ok);
    if (m_frame == duration - 1) {
        // Already at end
        return;
    }

    int position = getPosition();
    int offset = m_isRelative ? 0 : pCore->getItemIn(m_keyframes->getOwnerId());
    auto next = m_keyframes->getNextKeyframe(GenTime(position, pCore->getCurrentFps()), &ok);

    if (ok) {
        slotSeekToPos(qMin(int(next.first.frames(pCore->getCurrentFps())) - offset, duration - 1));
    } else {
        // Seek to end
        slotSeekToPos(duration - 1);
    }
}

void KeyframeContainer::slotRemoveNextKeyframes()
{
    int pos = getPosition();
    m_keyframes->removeNextKeyframes(GenTime(pos, pCore->getCurrentFps()));
}

void KeyframeContainer::slotSeekToKeyframe(int ix, int offset)
{
    if (offset > 0) {
        slotGoToNext();
        return;
    }
    if (offset < 0) {
        slotGoToPrev();
        return;
    }
    int pos = m_keyframes->getPosAtIndex(ix).frames(pCore->getCurrentFps()) - m_model->data(m_index, AssetParameterModel::ParentInRole).toInt();
    slotSetPosition(pos, true);
}
void KeyframeContainer::slotSeekToPos(int pos)
{
    slotSetPosition(qMax(0, pos));
}

void KeyframeContainer::sendStandardCommand(int command)
{
    if (command == KStandardAction::Copy) {
        slotCopySelectedKeyframes();
    } else if (command == KStandardAction::Paste) {
        slotPasteKeyframeFromClipBoard();
    }
}

void KeyframeContainer::addCurveEditor(const QPersistentModelIndex &index, QString name, int component)
{
    if (name.isEmpty()) {
        name = index.data(Qt::DisplayRole).toString();
    }
    m_curve->addChannel(index, component);
    m_channels.append(name);
    m_copyFields.append({index, component});
    m_parameterNames.append(name);
}

void KeyframeContainer::handleCommand(const QString &action, const QVariant &data)
{
    if (action == QLatin1String("seek")) {
        slotSeekToPos(data.toInt());
    } else if (action == QLatin1String("previous")) {
        slotGoToPrev();
    } else if (action == QLatin1String("next")) {
        slotGoToNext();
    } else if (action == QLatin1String("toggle")) {
        slotAddRemove(false);
    } else if (action == QLatin1String("center")) {
        m_keyframeview->slotCenterKeyframe();
    } else if (action == QLatin1String("type")) {
        slotEditKeyframeType(data.toInt());
    } else if (action == QLatin1String("copy")) {
        slotCopySelectedKeyframes();
    } else if (action == QLatin1String("paste")) {
        slotPasteKeyframeFromClipBoard();
    } else if (action == QLatin1String("copyAll")) {
        slotCopyKeyframes();
    } else if (action == QLatin1String("apply")) {
        applyParameters(data.toList());
    } else if (action == QLatin1String("import")) {
        slotImportKeyframes();
    } else if (action == QLatin1String("removeNext")) {
        slotRemoveNextKeyframes();
    } else if (action == QLatin1String("default")) {
        WunjoSettings::setDefaultkeyframeinterp(data.toInt());
    } else if (action == QLatin1String("seekOnSelect")) {
        WunjoSettings::setKeyframeseek(data.toBool());
    } else if (action == QLatin1String("limit")) {
        WunjoSettings::setLimitAutoKeyframes(data.toBool() ? WunjoSettings::limitAutoKeyframesInterval() : 0);
    }
}

void KeyframeContainer::applyParameters(const QVariantList &fields)
{
    const auto selection = m_keyframes->selectedKeyframes();
    QMap<QPersistentModelIndex, QList<int>> components;
    for (const auto &field : fields) {
        const auto parameter = m_copyFields.value(field.toInt());
        if (parameter.index.isValid()) {
            components[parameter.index].append(parameter.component);
        }
    }
    auto command = std::make_unique<QUndoCommand>(i18n("Update keyframes value"));
    for (auto it = components.cbegin(); it != components.cend(); ++it) {
        const auto value = m_keyframes->getInterpolatedValue(getPosition(), it.key());
        const auto source = value.toString().split(QLatin1Char(' '), Qt::SkipEmptyParts);
        for (const int row : selection) {
            if (row < 0 || row >= m_keyframes->count()) {
                continue;
            }
            const GenTime target = m_keyframes->getPosAtIndex(row);
            const auto original = m_keyframes->getInterpolatedValue(target, it.key());
            QVariant updated = value;
            if (!it.value().contains(-1)) {
                auto parts = original.toString().split(QLatin1Char(' '), Qt::SkipEmptyParts);
                for (int component : it.value()) {
                    if (component < parts.size() && component < source.size()) {
                        parts[component] = source.at(component);
                    }
                }
                updated = parts.join(QLatin1Char(' '));
            }
            if (original != updated) {
                m_keyframes->updateKeyframe(target, updated, -1, it.key(), command.get());
            }
        }
    }
    if (command->childCount()) {
        pCore->pushUndo(command.release());
        pCore->displayMessage(i18n("Keyframe value copied"), InformationMessage);
    }
}
