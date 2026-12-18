/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "assetparameterview.hpp"

#include "assets/keyframes/model/keyframemodellist.hpp"
#include "assets/model/assetcommand.hpp"
#include "assets/model/assetparametermodel.hpp"
#include "assets/view/widgets/abstractparamwidget.hpp"
#include "assets/view/widgets/geometryeditwidget.hpp"
#include "assets/view/widgets/keyframecontainer.hpp"
#include "assets/stackitem.hpp"
#include "core.h"
#include "monitor/monitor.h"

#include "effects/effectstack/view/stackdialog.hpp"
#include <QDebug>
#include <QDir>
#include <QStandardPaths>
#include <utility>

AssetParameterView::AssetParameterView(QObject *parent)
    : StackItem(parent)
{
    load(QStringLiteral("StackForm"));
}

void AssetParameterView::setModel(const std::shared_ptr<AssetParameterModel> &model, QSize frameSize)
{
    unsetModel();
    QMutexLocker lock(&m_lock);
    m_model = model;
    m_presetFile = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + QStringLiteral("/effects/presets/%1.json").arg(model->getAssetId());
    m_currentPreset.clear();
    m_presets.clear();
    connect(m_model.get(), &AssetParameterModel::dataChanged, this, &AssetParameterView::refresh);
    QVariantList rows;
    // Positions in m_widgets match model rows, including rows handled by shared editors.
    m_widgets.resize(model->rowCount(), nullptr);
    for (int i = 0; i < model->rowCount(); ++i) {
        const auto index = model->index(i, 0);
        const auto type = index.data(AssetParameterModel::TypeRole).value<ParamType>();
        if (AssetParameterModel::isAnimated(type)) {
            if (!m_mainKeyframeWidget) {
                m_mainKeyframeWidget = new KeyframeContainer(model, index, frameSize, this);
                connect(this, &AssetParameterView::initKeyframeView, m_mainKeyframeWidget, &KeyframeContainer::slotInitMonitor);
                connect(m_mainKeyframeWidget, &KeyframeContainer::seekToPos, this, &AssetParameterView::seekToPos);
                connect(m_mainKeyframeWidget, &KeyframeContainer::activateEffect, this, &AssetParameterView::activateEffect);
                connect(m_mainKeyframeWidget, &KeyframeContainer::disableCurrentFilter, this, &AssetParameterView::disableCurrentFilter);
                connect(this, &AssetParameterView::nextKeyframe, m_mainKeyframeWidget, &KeyframeContainer::goToNext);
                connect(this, &AssetParameterView::previousKeyframe, m_mainKeyframeWidget, &KeyframeContainer::goToPrevious);
                connect(this, &AssetParameterView::addRemoveKeyframe, m_mainKeyframeWidget, &KeyframeContainer::addRemove);
                connect(this, &AssetParameterView::sendStandardCommand, m_mainKeyframeWidget, &KeyframeContainer::sendStandardCommand);
                m_mainKeyframeWidget->initNeededSceneAndHelper();
            }
            if (type != ParamType::ColorWheel) {
                m_mainKeyframeWidget->addParameter(index);
            }
            continue;
        }
        if (type == ParamType::AvCurve && m_mainCurveWidget) {
            m_mainCurveWidget->addAvCurveTab(index);
            continue;
        }
        auto *editor = AbstractParamWidget::construct(model, index, frameSize, this);
        if (!editor) {
            continue;
        }
        m_widgets[i] = editor;
        if (type == ParamType::AvCurve) {
            m_mainCurveWidget = editor;
        }
        connect(this, &AssetParameterView::initKeyframeView, editor, &AbstractParamWidget::slotInitMonitor);
        connect(editor, &AbstractParamWidget::valueChanged, this, &AssetParameterView::commitChanges);
        connect(editor, &AbstractParamWidget::disableCurrentFilter, this, &AssetParameterView::disableCurrentFilter);
        connect(editor, &AbstractParamWidget::seekToPos, this, &AssetParameterView::seekToPos);
        connect(editor, &AbstractParamWidget::activateEffect, this, &AssetParameterView::activateEffect);
        if (type == ParamType::AvCurve || type == ParamType::Curve || type == ParamType::Bezier_spline || type == ParamType::Keywords || type == ParamType::Wipe ||
            type == ParamType::Geometry || type == ParamType::FakeRect || type == ParamType::Filterjob || type == ParamType::PluginJob) {
            rows.append(editor->formRow());
        } else {
            rows.append(editor->formRow(index.data(Qt::DisplayRole).toString()));
        }
    }
    if (m_mainKeyframeWidget) {
        rows.append(m_mainKeyframeWidget->rows());
    }
    setField("rows", rows);
    // Ensure effect parameters are adjusted to current position
    Monitor *monitor = pCore->getMonitor(m_model->monitorId);
    Q_EMIT monitor->seekPosition(monitor->position());
}

StackItem *AssetParameterView::addCompositionControls(bool mix)
{
    m_compositionControls = new StackItem(this);
    m_compositionControls->load(QStringLiteral("CompositionControls"), {{"mix", mix}});
    setField("controls", QVariant::fromValue(m_compositionControls));
    return m_compositionControls;
}

QVector<QPair<QString, QVariant>> AssetParameterView::getDefaultValues() const
{
    QVector<QPair<QString, QVariant>> values;
    for (int i = 0; i < m_model->rowCount(); ++i) {
        QModelIndex index = m_model->index(i, 0);
        QString name = m_model->data(index, AssetParameterModel::NameRole).toString();
        auto type = m_model->data(index, AssetParameterModel::TypeRole).value<ParamType>();
        QVariant defaultValue = m_model->data(index, AssetParameterModel::DefaultRole);
        if (AssetParameterModel::isAnimated(type) && type != ParamType::Roto_spline) {
            // Roto_spline keyframes are stored as JSON so do not apply this to roto
            QString val = defaultValue.toString();
            if (!val.isEmpty() && !val.contains(QLatin1Char('='))) {
                val.prepend(QStringLiteral("%1=").arg(m_model->data(index, AssetParameterModel::ParentInRole).toInt()));
                defaultValue = QVariant(val);
            }
        }
        values.append({name, defaultValue});
    }
    return values;
}

void AssetParameterView::resetValues()
{
    const QVector<QPair<QString, QVariant>> values = getDefaultValues();
    auto *command = new AssetUpdateCommand(m_model, values);
    if (m_model->getOwnerId().itemId != -1) {
        pCore->pushUndo(command);
    } else {
        command->redo();
        delete command;
    }
    m_currentPreset.clear();
    Q_EMIT presetsChanged();
}

void AssetParameterView::disableCurrentFilter(bool disable)
{
    m_model->setParameter(QStringLiteral("disable"), disable ? 1 : 0, true);
}

void AssetParameterView::commitChanges(const QModelIndex &index, const QString &value, bool storeUndo)
{
    // Warning: please note that some widgets (for example keyframes) do NOT send the valueChanged signal and do modifications on their own
    const QString previousValue = m_model->data(index, AssetParameterModel::ValueRole).toString();
    auto *command = new AssetCommand(m_model, index, value);
    qDebug() << "::: COMMIT CHANGES: " << index.data(AssetParameterModel::NameRole).toString() << value;
    if (storeUndo && m_model->getOwnerId().itemId != -1) {
        if (m_model->getOwnerId().type == WunjoObjectType::TimelineClip || m_model->getOwnerId().type == WunjoObjectType::BinClip) {
            pCore->groupAssetCommand(m_model->getOwnerId(), m_model->getAssetId(), index, previousValue, value, command);
        }
        pCore->pushUndo(command);
    } else {
        command->redo();
        delete command;
    }
}

void AssetParameterView::commitMultipleChanges(const QList<QModelIndex> &indexes, const QStringList &values, bool storeUndo)
{
    // Warning: please note that some widgets (for example keyframes) do NOT send the valueChanged signal and do modifications on their own
    auto *command = new AssetMultiCommand(m_model, indexes, values);
    if (storeUndo) {
        pCore->pushUndo(command);
    } else {
        command->redo();
        delete command;
    }
}

void AssetParameterView::disconnectKeyframeWidget()
{
    if (m_mainKeyframeWidget) {
        disconnect(this, &AssetParameterView::initKeyframeView, m_mainKeyframeWidget, &KeyframeContainer::slotInitMonitor);
        disconnect(m_mainKeyframeWidget, &KeyframeContainer::seekToPos, this, &AssetParameterView::seekToPos);
        disconnect(m_mainKeyframeWidget, &KeyframeContainer::activateEffect, this, &AssetParameterView::activateEffect);

        disconnect(this, &AssetParameterView::nextKeyframe, m_mainKeyframeWidget, &KeyframeContainer::goToNext);
        disconnect(this, &AssetParameterView::previousKeyframe, m_mainKeyframeWidget, &KeyframeContainer::goToPrevious);
        disconnect(this, &AssetParameterView::addRemoveKeyframe, m_mainKeyframeWidget, &KeyframeContainer::addRemove);
        disconnect(this, &AssetParameterView::sendStandardCommand, m_mainKeyframeWidget, &KeyframeContainer::sendStandardCommand);
    }
}

void AssetParameterView::unsetModel()
{
    QMutexLocker lock(&m_lock);
    if (m_model) {
        // if a model is already there, we have to disconnect signals first
        disconnect(m_model.get(), &AssetParameterModel::dataChanged, this, &AssetParameterView::refresh);
    }
    setField("rows", QVariantList());
    setField("controls", QVariant::fromValue<QObject *>(nullptr));
    delete m_compositionControls;
    m_compositionControls = nullptr;
    delete m_mainKeyframeWidget;
    m_mainKeyframeWidget = nullptr;
    m_mainCurveWidget = nullptr;
    qDeleteAll(m_widgets);
    m_widgets.clear();

    // Release ownership of smart pointer
    m_model.reset();
}

void AssetParameterView::refresh(const QModelIndex &topLeft, const QModelIndex &bottomRight, const QVector<int> &roles)
{
    QMutexLocker lock(&m_lock);
    if (!m_model || (m_widgets.empty() && !m_mainKeyframeWidget)) {
        // no visible param for this asset, abort
        return;
    }
    Q_UNUSED(roles);
    // We are expecting indexes that are children of the root index, which is "invalid"
    Q_ASSERT(!topLeft.parent().isValid());
    // We make sure the range is valid
    auto type = m_model->data(m_model->index(topLeft.row(), 0), AssetParameterModel::TypeRole).value<ParamType>();
    if (type == ParamType::ColorWheel) {
        // Some special widgets, like colorwheel handle multiple params so we can have cases where param index row is greater than the number of widgets.
        // Should be better managed
        if (!m_widgets.empty() && m_widgets.at(0)) {
            m_widgets.at(0)->slotRefresh();
        } else if (m_mainKeyframeWidget) {
            m_mainKeyframeWidget->slotRefresh();
        }
        return;
    }
    if (!m_widgets.empty()) {
        size_t max = m_widgets.size() - 1;
        if (bottomRight.isValid()) {
            max = qMin(max, size_t(bottomRight.row()));
        }
        bool curveWidgetRefreshed = false;
        for (auto i = size_t(topLeft.row()); i <= max; ++i) {
            if (m_widgets.at(i)) {
                m_widgets.at(i)->slotRefresh();
                if (m_widgets.at(i) == m_mainCurveWidget) {
                    curveWidgetRefreshed = true;
                }
            }
        }
        // If a secondary AvCurve param changed, refresh the shared curve widget too
        if (m_mainCurveWidget && !curveWidgetRefreshed) {
            m_mainCurveWidget->slotRefresh();
        }
    }
    if (m_mainKeyframeWidget) {
        m_mainKeyframeWidget->slotRefresh();
    }
}

SceneType::MonitorSceneType AssetParameterView::needsMonitorEffectScene() const
{
    SceneType::MonitorSceneType requestedType = SceneType::MonitorSceneDefault;
    if (m_mainKeyframeWidget) {
        requestedType = m_mainKeyframeWidget->requiredScene();
    }
    if (requestedType != SceneType::MonitorSceneDefault) {
        return requestedType;
    }
    for (int i = 0; i < m_model->rowCount(); ++i) {
        QModelIndex index = m_model->index(i, 0);
        auto type = m_model->data(index, AssetParameterModel::TypeRole).value<ParamType>();
        if (type == ParamType::Geometry || type == ParamType::FakeRect) {
            return SceneType::MonitorSceneGeometry;
        }
    }
    return SceneType::MonitorSceneDefault;
}

void AssetParameterView::slotRefresh()
{
    if (m_model) {
        refresh(m_model->index(0, 0), m_model->index(m_model->rowCount() - 1, 0), {});
    }
}

bool AssetParameterView::keyframesAllowed() const
{
    return m_mainKeyframeWidget != nullptr;
}

bool AssetParameterView::hasMultipleKeyframes() const
{
    if (m_model->getKeyframeModel()) {
        return !m_model->getKeyframeModel()->singleKeyframe();
    }
    return false;
}

bool AssetParameterView::modelHideKeyframes() const
{
    return m_mainKeyframeWidget != nullptr && !m_mainKeyframeWidget->keyframesVisible();
}

void AssetParameterView::toggleKeyframes(bool enable)
{
    if (m_mainKeyframeWidget) {
        m_mainKeyframeWidget->showKeyframes(enable);
    }
}

void AssetParameterView::refreshPresets()
{
    m_presets = m_model->getPresetList(m_presetFile);
    if (!m_presets.contains(m_currentPreset)) {
        m_currentPreset.clear();
    }
    Q_EMIT presetsChanged();
}

void AssetParameterView::slotDeletePreset(const QString &presetName)
{
    if (!presetName.isEmpty()) {
        m_model->deletePreset(m_presetFile, presetName);
        refreshPresets();
    }
}

void AssetParameterView::slotSavePreset(QString presetName)
{
    if (presetName.isEmpty()) {
        const auto entry = StackDialog::edit(ownerWindow(), StackDialog::Form::Preset);
        if (!entry) {
            return;
        }
        presetName = entry->name;
    }
    if (!QDir().mkpath(QFileInfo(m_presetFile).absolutePath())) {
        StackDialog::notify(ownerWindow(), i18n("Cannot write to file %1", m_presetFile));
        return;
    }
    m_model->savePreset(m_presetFile, presetName);
    m_currentPreset = presetName;
    refreshPresets();
}

void AssetParameterView::slotLoadPreset(const QString &presetName)
{
    const auto params = m_model->loadPreset(m_presetFile, presetName);
    if (params.isEmpty()) {
        return;
    }
    auto *command = new AssetUpdateCommand(m_model, params);
    if (m_model->getOwnerId().itemId == -1) {
        command->redo();
        delete command;
    } else {
        pCore->pushUndo(command);
    }
    m_currentPreset = presetName;
    Q_EMIT presetsChanged();
}
