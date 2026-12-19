/*
    SPDX-FileCopyrightText: 2017 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "definitions.h"
#include "assets/stackitem.hpp"
#include <QTimer>
#include <memory>

class AssetPanel;
class CollapsibleEffectView;
class EffectStackModel;
class EffectItemModel;

class EffectStackView : public StackItem
{
    Q_OBJECT

public:
    EffectStackView(AssetPanel *parent);
    void setModel(std::shared_ptr<EffectStackModel> model, const QSize frameSize);
    void unsetModel();
    ObjectId stackOwner() const;
    void revealPluginEffect(int row);
    /** @brief Add an effect to the current stack
     */
    bool addEffect(const QString &effectId);
    /** @brief Returns true if effectstack is empty
     */
    bool isEmpty() const;
    /** @brief Enables / disables the stack
     */
    void enableStack(bool enable);
    bool isStackEnabled() const;
    /** @brief Collapse / expand current effect
     */
    void switchCollapsed();
    /** @brief Go to next keyframe in current effect
     */
    void slotGoToKeyframe(bool next);
    void addRemoveKeyframe();
    /** @brief Used to pass a standard action like copy or paste to the effect stack widget */
    void sendStandardCommand(int command);
    /** @brief WHen in mask mode, don't allow switching */
    bool isLocked() const;

public Q_SLOTS:
    /** @brief Save current effect stack
     */
    void slotSaveStack();
    void updateSamProgress(int progress, bool exportStep = false);
    /** @brief Collapse / expand all effects in the stack
     */
    void slotSwitchCollapseAll();

private:
    std::shared_ptr<EffectStackModel> m_model;
    QList<CollapsibleEffectView *> m_views;
    StackItem *m_builtStack;
    AssetPanel *m_assetPanel;
    QSize m_sourceFrameSize;
    QTimer m_reload;
    int m_draggedRow{-1};

    CollapsibleEffectView *viewForRow(int row) const;
    CollapsibleEffectView *createView(const QString &name, const std::shared_ptr<EffectItemModel> &effect);
    void startDrag(CollapsibleEffectView *view, bool singleTarget);
    void dropEffect(int row, const QString &effectId);
    void toggleFlip(const QString &effectName, bool enabled);
    void focusEffect(int row);

private Q_SLOTS:
    void refresh(const QModelIndex &topLeft, const QModelIndex &bottomRight, const QVector<int> &roles);
    void slotCollapseAllEffects(bool collapse);
    void slotDeleteEffect(const std::shared_ptr<EffectItemModel> &effect);
    void loadEffects();
    /** @brief Refresh the enabled state on widgets
     */
    void changeEnabledState();
    /** @brief Activate an effect in the view
     */
    void activateEffect(const QModelIndex &ix, bool active);
    /** @brief Display progress of frames export task
     */
    void transcodeProgress(ObjectId owner, int progress);
    /** @brief Start mask creation mode
     */
    void launchObjectMask();

Q_SIGNALS:
    void switchCollapsedView(int row);
    void revealRow(int row, bool highlight = false);
    void seekToPos(int);
    void reloadEffect(const QString &path);
    void updateEnabledState();
    void removeCurrentEffect();
    void updateEffectsGroupesInstances();
    void abortSam();
    void effectsCountChanged();
};
