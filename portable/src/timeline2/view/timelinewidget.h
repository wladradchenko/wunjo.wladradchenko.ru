/*
    SPDX-FileCopyrightText: 2017 Jean-Baptiste Mardelle
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "timeline2/model/timelineitemmodel.hpp"
#include "timelinecontroller.h"
#include <QJsonObject>
#include "widgets/quickpanel.h"
class QMouseEvent;

class ThumbnailProvider;
class QSortFilterProxyModel;
class MonitorProxy;
class MediaCapture;
class MenuModel;
class QActionGroup;

class TimelineWidget : public QuickPanel
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap chatContext READ chatContext NOTIFY monitorActionsChanged)
    Q_PROPERTY(QVariantList monitorActions READ monitorActions NOTIFY monitorActionsChanged)

public:
    TimelineWidget(const QUuid uuid, QQuickItem *viewport);
    void trackMouse(QMouseEvent *event);
    ~TimelineWidget() override;
    /** @brief Sets the model shown by this widget */
    void setModel(const std::shared_ptr<TimelineItemModel> &model, MonitorProxy *proxy);
    /** @brief Load the marker model (created after model is instantiated) */
    void loadMarkerModel();

    /** @brief Return the project's tractor
     */
    Mlt::Tractor *tractor();
    TimelineController *controller();
    std::shared_ptr<TimelineItemModel> model();
    QPair<int, int> getAvTracksCount() const;
    /** @brief calculate zoom level for a scale */
    int zoomForScale(double value) const;
    /** @brief Give keyboard focus to timeline qml */
    void focusTimeline();
    /** @brief Initiate timeline clip context menu */
    void refreshClipMenu(MenuModel *source);
    void setTimelineMenu(MenuModel *clipMenu, MenuModel *compositionMenu, MenuModel *timelineMenu, MenuModel *guideMenu, MenuModel *timelineRulerMenu, QAction *editGuideAction,
                         MenuModel *headerMenu, MenuModel *thumbsMenu, MenuModel *subtitleClipMenu, MenuModel *addClipMenu);
    void updateAddClipMenuStatus();
    bool loading;
    void connectSubtitleModel(bool firstConnect);
    const QUuid &getUuid() const;
    bool hasSubtitles() const;
    QVariantList monitorActions() const;
    QVariantMap chatContext() const { return m_chatContext; }
    Q_INVOKABLE void triggerChatAction(QAction *action, QQuickItem *anchor);
    Q_INVOKABLE void triggerMonitorAction(int index, QQuickItem *anchor, const QList<int> &shown = {});

protected:

public Q_SLOTS:
    void slotChangeZoom(int value, bool zoomOnMouse);
    void slotFitZoom();
    /** @brief Center timeline view on current timeline cursor position */
    void slotCenterView();
    void zoneUpdated(const QPoint &zone);
    void zoneUpdatedWithUndo(const QPoint &oldZone, const QPoint &newZone);
    /** @brief Favorite effects have changed, reload model for context menu */
    void updateEffectFavorites();
    /** @brief Favorite transitions have changed, reload model for context menu */
    void updateTransitionFavorites();
    /** @brief Bin clip drag ended, make sure we correctly processed the drop */
    void endDrag();
    /** @brief Start an audio recording on track tid*/
    void startAudioRecord(int tid);
    void stopAudioRecord();
    /** @brief Show menu to switch track target audio stream */
    void showTargetMenu(int tid = -1);
    /** @brief Focus qml item under mouse in timeline, for example after app looses focus or a menu showed up*/
    void regainFocus();

private Q_SLOTS:
    void slotUngrabHack();
    void slotResetContextPos(QAction *);
    void showClipMenu(int cid, bool aiOnly);
    void showMixMenu(int cid);
    void showCompositionMenu();
    void showTimelineMenu();
    void showRulerMenu();
    void showHeaderMenu();
    void showSubtitleClipMenu();
    void emitMousePos(int);

private:
    TimelineController timelineController;
    MenuModel *m_timelineClipMenu;
    MenuModel *m_timelineMixMenu;
    MenuModel *m_timelineCompositionMenu;
    MenuModel *m_timelineMenu;
    MenuModel *m_timelineRulerMenu;
    MenuModel *m_guideMenu;
    MenuModel *m_headerMenu;
    MenuModel *m_targetsMenu;
    QActionGroup *m_targetsGroup{nullptr};
    MenuModel *m_thumbsMenu;
    MenuModel *m_addClipMenu;
    /** @brief "Artificial Intelligence" on an empty spot: the generators, each
     *  opening its card in the chat. Rebuilt on every show, hidden when no
     *  generator is installed. */
    MenuModel *m_generateMenu{nullptr};
    /** @brief Fill @p menu with an entry per installed generator: its card,
     *  or a submenu of its cards. */
    void refreshMarkerMenu();
    void addGeneratorEntries(MenuModel *menu);
    void addClipPlugins(MenuModel *menu, int cid, bool video, bool audio, bool multiple);
    void refreshMonitorActions();
    bool monitorContextCurrent();
    QVariantMap m_chatContext;
    void updateChatContext(const QString &target, const QString &name);
    MenuModel *m_monitorMenu{nullptr};
    QList<int> m_monitorSelection;
    int m_monitorMainItem{-1};
    MenuModel *m_favEffects;
    MenuModel *m_favCompositions;
    QAction *m_editGuideAction;
    MenuModel *m_timelineSubtitleClipMenu;
    static const int comboScale[];
    std::unique_ptr<QSortFilterProxyModel> m_sortModel;
    /** @brief Keep last scale before fit to restore it on second click */
    double m_prevScale;
    /** @brief Keep last scroll position before fit to restore it on second click */
    int m_scrollPos;
    /** @brief Returns an alphabetically sorted list of favorite effects or transitions */
    const QMap<QString, QString> sortedItems(const QStringList &items, bool isTransition);
    QPoint m_clickPos;
    QMetaObject::Connection m_addMenuConnection;
    QUuid m_uuid;
    /** @brief Build a plugin job "input" for @p target over the current clip
     *  selection (or just @p cid when it is not part of a selection). */
    QJsonObject buildPluginClipInput(const QString &target, int cid);

Q_SIGNALS:
    void monitorActionsChanged();
    void focusProjectMonitor();
    void zoneMoved(const QPoint &zone);
};
