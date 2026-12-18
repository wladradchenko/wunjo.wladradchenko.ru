/*
    SPDX-FileCopyrightText: 2011 Till Theato <root@ttill.de>
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "abstractparamwidget.hpp"
#include "definitions.h"
#include <QPersistentModelIndex>
#include <memory>
#include <unordered_map>

class AssetParameterModel;
class KeyframeView;
class KeyframeCurveEditor;
class KeyframeModelList;
class KeyframeMonitorHelper;
class GeometryEditWidget;

class KeyframeContainer : public QObject
{
    Q_OBJECT

public:
    explicit KeyframeContainer(std::shared_ptr<AssetParameterModel> model, QModelIndex index, QSize frameSize, QObject *parent);
    ~KeyframeContainer() override;

    /** @brief Add a new parameter to be managed using the same keyframe viewer. Registers its graph channels and copy options */
    void addParameter(const QPersistentModelIndex &index);
    int getPosition() const;
    /** @brief Returns the monitor scene required for this asset
     */
    SceneType::MonitorSceneType requiredScene() const;
    /** @brief Show / hide keyframe related widgets
     */
    void showKeyframes(bool enable);
    /** @brief Returns true if keyframes options are visible
     */
    bool keyframesVisible() const;
    void resetKeyframes();
    const QVariantList &rows() const { return m_rows; }
    /** @brief Initialize the needed scene and monitor helper for the effect/asset. Should be called before addParameter when setting up the widget. */
    void initNeededSceneAndHelper();

public Q_SLOTS:
    void slotRefresh();
    /** @brief initialize qml overlay
     */
    void slotInitMonitor(bool active, bool);
    /** @brief Activate a standard action passed from the mainwindow, like copy or paste */
    void sendStandardCommand(int command);
    void slotAddRemove(bool addOnly);
    void slotGoToNext();
    void slotGoToPrev();
    void slotSetPosition(int pos = -1, bool update = true);
    /** @brief remove the keyframe at given position
       If pos is negative, we remove keyframe at current position
     */
    void slotRemoveKeyframe(const QVector<int> &positions);
    /** @brief Add a keyframe with given parameter value at given pos.
       If pos is negative, then keyframe is added at current position
    */
    bool slotAddKeyframe(int pos = -1);
    void disconnectEffectStack();

private Q_SLOTS:
    /** @brief Update the value of the widgets to reflect keyframe change */
    void slotRefreshParams();
    void slotAtKeyframe(bool atKeyframe, bool singleKeyframe);
    void slotEditKeyframeType(int type);
    void slotUpdateKeyframesFromMonitor(const QPersistentModelIndex &index, const QVariant &res);
    /** @brief Paste a keyframe from clipboard */
    void slotPasteKeyframeFromClipBoard();
    void slotCopySelectedKeyframes();
    void slotCopyKeyframes();
    void slotCopyValueAtCursorPos();
    void slotImportKeyframes();
    void slotRemoveNextKeyframes();
    /** @brief Seek to keyframe.
     *  @param ix the index of the keyframe we want to reach
     *  @param offset if different than 0, the parameter ix  is ignored and we seek to next or previous keyframe
     */
    void slotSeekToKeyframe(int ix, int offset);
    void slotSeekToPos(int pos);
    void monitorSeek(int pos);

private:
    std::shared_ptr<AssetParameterModel> m_model;
    QModelIndex m_index;
    StackItem *m_panel;
    std::shared_ptr<KeyframeModelList> m_keyframes;
    KeyframeView *m_keyframeview;
    KeyframeMonitorHelper *m_monitorHelper;
    KeyframeCurveEditor *m_curve;
    int m_lastKeyframePos{-1};
    int m_frame{0};
    int m_lastFrame{0};
    QStringList m_channels;
    QStringList m_parameterNames;
    struct CopyField {
        QPersistentModelIndex index;
        int component;
    };
    QList<CopyField> m_copyFields;
    void handleCommand(const QString &action, const QVariant &data);
    void applyParameters(const QVariantList &fields);
    SceneType::MonitorSceneType m_neededScene;
    bool m_monitorActive{false};
    bool m_isRelative{false};
    QSize m_sourceFrameSize;
    void connectMonitor(bool active);
    void setDuration(int duration);
    void addCurveEditor(const QPersistentModelIndex &index, QString name = "", int rectindex = -1);
    std::unordered_map<QPersistentModelIndex, StackItem *> m_parameters;
    QVariantList m_rows;
    GeometryEditWidget *m_geom{nullptr};

Q_SIGNALS:
    void addIndex(QPersistentModelIndex ix);
    void setKeyframes(const QString &);
    void updateEffectKeyframe(bool atkeyframe, bool outside);
    void goToNext();
    void goToPrevious();
    void addRemove(bool addOnly = false);
    void seekToPos(int);
    void activateEffect();
    void disableCurrentFilter(bool);
};
