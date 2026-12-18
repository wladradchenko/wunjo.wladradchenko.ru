/*
    SPDX-FileCopyrightText: 2017 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "assets/stackitem.hpp"
#include "definitions.h"
#include "utils/timecode.h"

#include <QDomElement>
#include <memory>

class QAction;
class KDualAction;
class EffectItemModel;
class AssetParameterView;

/**)
 * @class CollapsibleEffectView
 * @brief A container for the parameters of an effect
 * @author Jean-Baptiste Mardelle
 */
class CollapsibleEffectView : public StackItem
{
    Q_OBJECT

public:
    explicit CollapsibleEffectView(const QString &effectName, const std::shared_ptr<EffectItemModel> &effectModel, QSize frameSize, QObject *parent = nullptr);
    ~CollapsibleEffectView() override;

    EffectItemModel *model() const { return m_model.get(); }
    bool isActive() const;
    /** @brief Show / hide up / down buttons. */
    void adjustButtons(int ix, int max);
    /** @brief Returns this effect's monitor scene type if any is needed. */
    SceneType::MonitorSceneType needsMonitorEffectScene() const;
    /** @brief Returns true if effect can be moved (false for speed effect). */
    bool isMovable() const;
    /** @brief Update monitor scene depending on effect enabled state. */
    void updateScene();
    void updateInOut(QPair<int, int> inOut, bool withUndo);
    void slotNextKeyframe();
    void slotPreviousKeyframe();
    void addRemoveKeyframe();
    /** @brief Used to pass a standard action like copy or paste to the effect stack widget */
    void sendStandardCommand(int command);
    /** @brief Get the row of this effect in the stack */
    int getEffectRow() const;
    /** @brief Get the asset id */
    const QString getAssetId() const;
    /** @brief Collapse / expand the effect */
    void collapseEffect(bool collapse);
    bool isCollapsed() const;
    bool isBuiltIn() const;

public Q_SLOTS:
    /** @brief Enable / disable an effect. */
    void slotDisable(bool disable);
    /** @brief Restrict an effect to an in/out point region, of full length. */
    void switchInOut(bool checked);
    void slotResetEffect();
    void slotActivateEffect(bool active);
    /** @brief Switch between collapsed/expanded state */
    void switchCollapsed(int row);
    /** @brief Open a save effect dialog */
    void slotSaveEffect(const QString title = QString(), const QString description = QString());
    /** @brief Show hide the count of grouped instances for this effect */
    void updateGroupedInstances();

private Q_SLOTS:
    void enableView(bool enabled);
    void enableHideKeyframes(bool enabled);
    void slotSwitch(bool expand);
    void slotDeleteEffect();
    void slotEffectUp();
    void slotEffectDown();
    void slotCreateGroup();
    void slotCreateRegion();
    void slotUnGroup();
    void updateEffectZone(bool start, int frame);
    void displayZone(const QPair<int, int> &range);
    void slotHideKeyframes(bool hide);
    void enableAndExpand();

private:
    AssetParameterView *m_view;
    std::shared_ptr<EffectItemModel> m_model;
    KDualAction *m_collapse;
    bool m_isMovable{true};
    KDualAction *m_enabledButton{nullptr};
    KDualAction *m_keyframesButton;
    QAction *m_inOutButton;
    bool m_isActive{false};

Q_SIGNALS:
    void seekToPos(int);
    void reloadEffect(const QString &path);
    void dragRequested(bool singleTarget);
    void deleteEffect(std::shared_ptr<EffectItemModel> effect);
    void moveEffect(int destRow, std::shared_ptr<EffectItemModel> effect);
    /** @brief Ask for creation of a group. */
    void createGroup(std::shared_ptr<EffectItemModel> effectModel);
    void unGroup(CollapsibleEffectView *);
    void createRegion(int, const QUrl &);
    void activateEffect(int row);
    void showEffectZone(ObjectId id, QPair<int, int> inOut, bool checked);
    /** @brief A built in effect was enabled/disabled, udate effect names. */
    void effectNamesUpdated();
    /** @brief Collapse / Expand all effects in the stack. */
    void collapseAllEffects(bool collapse);
    void refresh();
};
