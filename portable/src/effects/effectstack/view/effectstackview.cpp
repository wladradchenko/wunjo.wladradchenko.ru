/*
    SPDX-FileCopyrightText: 2017 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "effectstackview.hpp"
#include "assets/assetpanel.hpp"
#include "assets/stackitem.hpp"
#include "assets/view/assetparameterview.hpp"
#include "collapsibleeffectview.hpp"
#include "core.h"
#include "effects/effectsrepository.hpp"
#include "effects/effectstack/model/effectitemmodel.hpp"
#include "effects/effectstack/model/effectstackmodel.hpp"
#include "wunjosettings.h"
#include "monitor/monitor.h"
#include "plugins/plugineffects.h"
#include "timeline2/model/timelinemodel.hpp"
#include "utils/qstringutils.h"

#include <QDrag>
#include <QWindow>
#include <QQuickItemGrabResult>
#include <QMimeData>

#include "stackdialog.hpp"
#include <utility>

EffectStackView::EffectStackView(AssetPanel *parent)
    : StackItem(parent)
    , m_builtStack(new StackItem(this))
    , m_assetPanel(parent)
{
    m_builtStack->load(QStringLiteral("BuiltInEffects"));
    connect(m_builtStack, &StackItem::command, this, [this](const QString &action, const QVariant &value) {
        if (!m_model) {
            return;
        }
        if (action == "mask") {
            launchObjectMask();
        } else if (action == "abort") {
            Q_EMIT abortSam();
        } else if (action == "horizontal" || action == "vertical") {
            toggleFlip(action == "horizontal" ? QStringLiteral("avfilter.hflip") : QStringLiteral("avfilter.vflip"), value.toBool());
        }
    });
    m_builtStack->setVisible(false);
    load(QStringLiteral("StackEffects"), {{"builtins", QVariant::fromValue(m_builtStack)}});
    connect(this, &StackItem::command, this, [this](const QString &action, const QVariant &value) {
        if (!m_model) {
            return;
        }
        if (action == "drop") {
            const auto data = value.toMap();
            dropEffect(data.value("row").toInt(), data.value("effect").toString());
        } else if (action == "focus") {
            focusEffect(value.toInt());
        }
    });
    connect(pCore.get(), &Core::updateEffectZone, this, [this](const QPoint &zone, bool withUndo) {
        if (auto *view = viewForRow(m_model ? m_model->getActiveEffect() : -1)) {
            view->updateInOut({zone.x(), zone.y()}, withUndo);
        }
    });
    // A single model operation can insert, move and remove several related effects.
    m_reload.setSingleShot(true);
    connect(&m_reload, &QTimer::timeout, this, &EffectStackView::loadEffects);
}

void EffectStackView::dropEffect(int row, const QString &effectId)
{
    if (row < 0 || row > m_model->rowCount() || effectId.isEmpty()) {
        return;
    }
    if (m_draggedRow >= 0) {
        if (row != m_draggedRow && row != m_draggedRow + 1) {
            QMetaObject::invokeMethod(m_model.get(), "moveEffectByRow", Qt::QueuedConnection, Q_ARG(int, row), Q_ARG(int, m_draggedRow));
        }
        return;
    }
    if (row == m_model->rowCount()) {
        if (m_model->appendEffect(effectId)) {
            m_model->setActiveEffect(m_model->rowCount() - 1);
        }
        return;
    }
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };
    if (m_model->appendEffectWithUndo(effectId, undo, redo).first) {
        m_model->moveEffectWithUndo(row, m_model->getEffectStackRow(m_model->rowCount() - 1), undo, redo);
        pCore->pushUndo(undo, redo, i18n("Add effect %1", EffectsRepository::get()->getName(effectId)));
    }
}

bool EffectStackView::isLocked() const
{
    return pCore->getMonitor(Wunjo::ClipMonitor)->maskMode() == MaskModeType::MaskInput;
}

void EffectStackView::setModel(std::shared_ptr<EffectStackModel> model, const QSize frameSize)
{
    if (isLocked()) {
        // Don't switch while building a mask
        return;
    }
    unsetModel();
    if (!model) {
        return;
    }
    const auto newState = pCore->getItemState(model->getOwnerId());
    m_model = std::move(model);
    m_builtStack->setVisible(WunjoSettings::enableBuiltInEffects() && newState.first != PlaylistState::AudioOnly && newState.second != ClipType::Color);
    m_builtStack->setField("masking", pCore->getMonitor(Wunjo::ClipMonitor)->maskMode() != MaskModeType::MaskNone);
    m_builtStack->setField("exporting", false);
    m_builtStack->setField("progress", 100);
    m_sourceFrameSize = frameSize;
    auto schedule = [this]() { m_reload.start(0); };
    connect(m_model.get(), &QAbstractItemModel::rowsInserted, this, schedule);
    connect(m_model.get(), &QAbstractItemModel::rowsRemoved, this, schedule);
    connect(m_model.get(), &QAbstractItemModel::rowsMoved, this, schedule);
    connect(m_model.get(), &QAbstractItemModel::modelReset, this, schedule);
    connect(m_model.get(), &EffectStackModel::dataChanged, this, &EffectStackView::refresh);
    connect(m_model.get(), &EffectStackModel::customDataChanged, this, &EffectStackView::refresh);
    connect(m_model.get(), &EffectStackModel::enabledStateChanged, this, &EffectStackView::changeEnabledState);
    connect(m_model.get(), &EffectStackModel::currentChanged, this, &EffectStackView::activateEffect, Qt::DirectConnection);
    connect(this, &EffectStackView::removeCurrentEffect, m_model.get(), &EffectStackModel::removeCurrentEffect);
    loadEffects();
}

void EffectStackView::launchObjectMask()
{
    if (pCore->getMonitor(Wunjo::ClipMonitor)->maskMode() != MaskModeType::MaskNone) {
        // Abort
        m_builtStack->setField("masking", false);
        m_builtStack->setField("exporting", false);
        Q_EMIT abortSam();
        return;
    }
    if (m_assetPanel->launchObjectMask()) {
        m_builtStack->setField("exporting", true);
        connect(pCore.get(), &Core::transcodeProgress, this, &EffectStackView::transcodeProgress, Qt::UniqueConnection);
    }
}

CollapsibleEffectView *EffectStackView::viewForRow(int row) const
{
    return m_views.value(row, nullptr);
}

void EffectStackView::activateEffect(const QModelIndex &index, bool active)
{
    // A pending structural change means row numbers refer to the new model already.
    if (m_reload.isActive()) {
        return;
    }
    if (auto *view = viewForRow(index.row())) {
        view->slotActivateEffect(active);
    }
}

void EffectStackView::changeEnabledState()
{
    if (auto *view = viewForRow(m_model->getActiveEffect())) {
        view->updateScene();
    }
    Q_EMIT updateEnabledState();
}

CollapsibleEffectView *EffectStackView::createView(const QString &name, const std::shared_ptr<EffectItemModel> &effect)
{
    auto *view = new CollapsibleEffectView(name, effect, m_sourceFrameSize, this);
    connect(view, &CollapsibleEffectView::deleteEffect, this, &EffectStackView::slotDeleteEffect);
    connect(view, &CollapsibleEffectView::moveEffect, m_model.get(), &EffectStackModel::moveEffect);
    connect(view, &CollapsibleEffectView::reloadEffect, this, &EffectStackView::reloadEffect);
    connect(view, &CollapsibleEffectView::collapseAllEffects, this, &EffectStackView::slotCollapseAllEffects);
    connect(view, &CollapsibleEffectView::activateEffect, this, [this](int row) { m_model->setActiveEffect(row); });
    connect(view, &CollapsibleEffectView::effectNamesUpdated, this,
            [this]() { Q_EMIT m_model->customDataChanged(QModelIndex(), QModelIndex(), {TimelineModel::EffectNamesRole}); });
    connect(view, &CollapsibleEffectView::createGroup, m_model.get(), &EffectStackModel::slotCreateGroup);
    connect(view, &CollapsibleEffectView::showEffectZone, pCore.get(), &Core::showEffectZone);
    connect(this, &EffectStackView::updateEffectsGroupesInstances, view, &CollapsibleEffectView::updateGroupedInstances);
    connect(view, &CollapsibleEffectView::seekToPos, this, [this](int pos) { Q_EMIT seekToPos(pos + pCore->getItemPosition(m_model->getOwnerId())); });
    connect(this, &EffectStackView::switchCollapsedView, view, &CollapsibleEffectView::switchCollapsed);
    connect(view, &CollapsibleEffectView::dragRequested, this, [this, view](bool singleTarget) {
        if (m_model && view->isMovable() && !view->isBuiltIn()) {
            startDrag(view, singleTarget);
        }
    });
    return view;
}

void EffectStackView::loadEffects()
{
    if (!m_model) {
        return;
    }
    m_model->plugBuiltinEffects();
    if (m_builtStack->isVisible()) {
        m_builtStack->setField("horizontalFlip", m_model->hasBuiltInEffect(QStringLiteral("avfilter.hflip")));
        m_builtStack->setField("verticalFlip", m_model->hasBuiltInEffect(QStringLiteral("avfilter.vflip")));
    }

    // Index by model identity, including duplicate effects. Keep editor state across moves.
    QHash<EffectItemModel *, CollapsibleEffectView *> previous;
    for (auto *view : std::as_const(m_views)) {
        if (view) {
            previous.insert(view->model(), view);
        }
    }
    const int count = m_model->rowCount();
    const int active = m_model->getActiveEffect();
    m_views.fill(nullptr, count);
    QVariantList rows;
    for (int row = 0; row < count; ++row) {
        const auto effect = std::dynamic_pointer_cast<EffectItemModel>(m_model->getEffectStackRow(row));
        if (!effect || effect->isHiddenBuiltIn() || effect->hideFromStack()) {
            continue;
        }
        auto id = effect->getAssetId();
        if (!EffectsRepository::get()->exists(id)) {
            id = effect->getAssetMltService();
        }
        auto name = EffectsRepository::get()->getName(id);
        const auto mark = PluginEffects::pairMark(m_model, effect);
        if (!mark.isEmpty()) {
            name += QLatin1Char(' ') + mark;
        }
        auto *view = previous.take(effect.get());
        if (view) {
            view->setField("label", name);
        } else {
            view = createView(name, effect);
        }
        if (view->isActive() && row != active) {
            view->slotActivateEffect(false);
        }
        view->adjustButtons(row, count);
        m_views[row] = view;
        rows.append(QVariantMap{{"row", row}, {"controller", QVariant::fromValue(view)}});
    }
    setField("rows", rows);
    setField("rowCount", count);
    qDeleteAll(previous);

    if (auto *view = viewForRow(active)) {
        view->model()->setActive(true);
        view->slotActivateEffect(true);
        Q_EMIT revealRow(active);
    } else if (rows.isEmpty()) {
        const auto owner = m_model->getOwnerId();
        pCore->getMonitor(owner.type == WunjoObjectType::BinClip ? Wunjo::ClipMonitor : Wunjo::ProjectMonitor)
            ->slotShowEffectScene(SceneType::MonitorSceneDefault);
    }
    Q_EMIT effectsCountChanged();
}

void EffectStackView::slotDeleteEffect(const std::shared_ptr<EffectItemModel> &effect)
{
    auto type = m_model->getOwnerId().type;
    if ((type == WunjoObjectType::TimelineClip || type == WunjoObjectType::BinClip) && WunjoSettings::applyEffectParamsToGroup()) {
        pCore->removeGroupEffect(m_model->getOwnerId(), effect->getAssetId(), effect->getId());
    } else {
        m_model->removeEffect(effect);
    }
}

void EffectStackView::startDrag(CollapsibleEffectView *view, bool singleTarget)
{
    auto *owner = ownerWindow();
    if (!owner || m_draggedRow >= 0) {
        return;
    }
    const auto assetId = view->getAssetId();
    const auto sourceObject = m_model->getOwnerId();
    const int row = view->getEffectRow();
    QDrag drag(owner);
    if (auto preview = view->item()->grabToImage()) {
        connect(preview.get(), &QQuickItemGrabResult::ready, &drag, [&drag, preview]() {
            drag.setPixmap(QPixmap::fromImage(preview->image()));
        });
    }
    auto *mime = new QMimeData;
    mime->setData(QStringLiteral("wunjo/effect"), assetId.toUtf8());
    QStringList dragData = {QString::number(int(sourceObject.type)), QString::number(int(sourceObject.itemId)), QString::number(row)};
    if (sourceObject.type == WunjoObjectType::BinClip) {
        dragData << QString();
    } else {
        // Keep a reference to the timeline model
        dragData << pCore->currentTimelineId().toString();
    }
    if (singleTarget) {
        dragData << QStringLiteral("1");
    } else {
        dragData << QStringLiteral("0");
    }

    const QByteArray effectSource = dragData.join(QLatin1Char(',')).toLatin1();
    mime->setData(QStringLiteral("wunjo/effectsource"), effectSource);
    // Assign ownership of the QMimeData object to the QDrag object.
    drag.setMimeData(mime);
    m_draggedRow = row;
    setField("draggedRow", row);
    drag.exec(Qt::CopyAction | Qt::MoveAction, Qt::CopyAction);
    m_draggedRow = -1;
    setField("draggedRow", -1);
}

void EffectStackView::slotSwitchCollapseAll()
{
    for (auto *view : std::as_const(m_views)) {
        if (view) {
            slotCollapseAllEffects(!view->isCollapsed());
            return;
        }
    }
}

void EffectStackView::slotCollapseAllEffects(bool collapse)
{
    for (auto *view : std::as_const(m_views)) {
        if (view) {
            view->collapseEffect(collapse);
        }
    }
}

void EffectStackView::refresh(const QModelIndex &first, const QModelIndex &last, const QVector<int> &roles)
{
    if (roles == QVector<int>{TimelineModel::EffectNamesRole}) {
        return;
    }
    for (int row = first.row(); row <= last.row(); ++row) {
        if (auto *view = viewForRow(row)) {
            Q_EMIT view->refresh();
        }
    }
}

void EffectStackView::unsetModel()
{
    if (isLocked() || !m_model) {
        return;
    }
    m_reload.stop();
    const auto owner = m_model->getOwnerId();
    pCore->showEffectZone(owner, {0, 0}, false);
    disconnect(m_model.get(), nullptr, this, nullptr);
    disconnect(this, &EffectStackView::removeCurrentEffect, m_model.get(), &EffectStackModel::removeCurrentEffect);
    disconnect(pCore.get(), &Core::transcodeProgress, this, &EffectStackView::transcodeProgress);
    Q_EMIT pCore->disconnectEffectStack();
    setField("rows", QVariantList());
    setField("rowCount", 0);
    qDeleteAll(m_views);
    m_views.clear();
    m_model.reset();
    m_builtStack->setVisible(false);
    pCore->getMonitor(owner.type == WunjoObjectType::BinClip ? Wunjo::ClipMonitor : Wunjo::ProjectMonitor)
        ->slotShowEffectScene(SceneType::MonitorSceneDefault);
}

ObjectId EffectStackView::stackOwner() const
{
    if (m_model) {
        return m_model->getOwnerId();
    }
    return ObjectId();
}

bool EffectStackView::addEffect(const QString &effectId)
{
    if (m_model) {
        return m_model->appendEffect(effectId, true);
    }
    return false;
}

bool EffectStackView::isEmpty() const
{
    return !m_model || m_model->rowCount() == 0;
}

void EffectStackView::enableStack(bool enable)
{
    if (m_model) {
        Fun redo = [model = m_model, enable]() {
            model->setEffectStackEnabled(enable);
            return true;
        };
        Fun undo = [model = m_model, enable]() {
            model->setEffectStackEnabled(!enable);
            return true;
        };
        redo();
        pCore->pushUndo(undo, redo, enable ? i18n("Enable Effect Stack") : i18n("Disable Effect Stack"));
    }
}

bool EffectStackView::isStackEnabled() const
{
    if (m_model) {
        return m_model->isStackEnabled();
    }
    return false;
}

void EffectStackView::switchCollapsed()
{
    if (m_model) {
        Q_EMIT switchCollapsedView(m_model->getActiveEffect());
    }
}

void EffectStackView::slotSaveStack()
{
    if (!m_model) {
        return;
    }
    // Check how many effects are enabled
    QList<int> rowsToSave;
    for (int i = 0; i < m_model->rowCount(); ++i) {
        auto item = std::static_pointer_cast<EffectItemModel>(m_model->getEffectStackRow(i));
        if (item->isBuiltIn() && !item->isAssetEnabled()) {
            // Don't save disabled built-in
            continue;
        }
        rowsToSave << i;
    }
    if (rowsToSave.isEmpty()) {
        StackDialog::notify(ownerWindow(), i18n("No effect selected."));
        return;
    }
    if (rowsToSave.size() == 1) {
        if (auto *view = viewForRow(rowsToSave.first())) {
            view->slotSaveEffect();
            return;
        }
    }

    auto *owner = ownerWindow();
    const auto entry = StackDialog::edit(owner, StackDialog::Form::Stack);
    if (!entry) {
        return;
    }
    const QString name = entry->name;
    const auto description = entry->description;
    if (description.trimmed().isEmpty() && !StackDialog::confirm(owner, i18n("No description provided. \nSave effect with no description?"), i18n("Save"))) {
        return;
    }
    const QString path = StackDialog::effectPath(owner, name);
    if (path.isEmpty()) {
        return;
    }
    QDomDocument doc;

    QDomElement effect = doc.createElement(QStringLiteral("effectgroup"));
    effect.setAttribute(QStringLiteral("id"), name);

    QDomElement descriptionNode = doc.createElement(QStringLiteral("description"));
    QDomText descriptionText = doc.createTextNode(description);
    descriptionNode.appendChild(descriptionText);

    effect.appendChild(descriptionNode);
    effect.setAttribute(QStringLiteral("description"), description);
    effect.setAttribute(QStringLiteral("parentIn"), pCore->getItemIn(m_model->getOwnerId()));
    doc.appendChild(effect);
    for (int i : rowsToSave) {
        auto item = std::static_pointer_cast<EffectItemModel>(m_model->getEffectStackRow(i));
        if (i == rowsToSave.first() && item->isAudio()) {
            effect.setAttribute(QStringLiteral("type"), QStringLiteral("customAudio"));
        }
        effect.appendChild(doc.importNode(item->toXml().documentElement(), true));
    }
    if (StackDialog::saveEffect(owner, path, doc)) {
        Q_EMIT reloadEffect(path);
    }
}

void EffectStackView::slotGoToKeyframe(bool next)
{
    if (auto *view = viewForRow(m_model ? m_model->getActiveEffect() : -1)) {
        next ? view->slotNextKeyframe() : view->slotPreviousKeyframe();
    }
}

void EffectStackView::addRemoveKeyframe()
{
    if (auto *view = viewForRow(m_model ? m_model->getActiveEffect() : -1)) {
        view->addRemoveKeyframe();
    }
}

void EffectStackView::sendStandardCommand(int command)
{
    if (auto *view = viewForRow(m_model ? m_model->getActiveEffect() : -1)) {
        view->sendStandardCommand(command);
    }
}

void EffectStackView::revealPluginEffect(int row)
{
    // The row can arrive before the coalesced refresh of an already open stack.
    if (m_reload.isActive()) {
        m_reload.stop();
        loadEffects();
    }
    if (auto *view = viewForRow(row)) {
        view->collapseEffect(false);
        Q_EMIT revealRow(row, true);
    }
}

void EffectStackView::focusEffect(int row)
{
    if (viewForRow(row)) {
        m_model->setActiveEffect(row);
        Q_EMIT revealRow(row);
    }
}

void EffectStackView::updateSamProgress(int progress, bool exportStep)
{
    m_builtStack->setField("progress", progress);
    if (progress >= 100) {
        m_builtStack->setField("exporting", false);
        m_builtStack->setField("masking", exportStep || pCore->getMonitor(Wunjo::ClipMonitor)->maskMode() == MaskModeType::MaskInput);
    }
}

void EffectStackView::transcodeProgress(ObjectId owner, int progress)
{
    if (m_model && owner == m_model->getOwnerId()) {
        updateSamProgress(progress, true);
        if (progress >= 100) {
            disconnect(pCore.get(), &Core::transcodeProgress, this, &EffectStackView::transcodeProgress);
        }
    }
}

void EffectStackView::toggleFlip(const QString &effectName, bool enabled)
{
    if (enabled) {
        m_model->appendEffect(effectName, false, {{QStringLiteral("wunjo:builtin"), QStringLiteral("1")}, {QStringLiteral("wunjo:hiddenbuiltin"), QStringLiteral("1")}});
    } else if (const auto item = m_model->getAssetModelById(effectName)) {
        m_model->removeEffect(std::static_pointer_cast<EffectItemModel>(item));
    }
}
