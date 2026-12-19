/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QMutex>
#include "widgets/quickpanel.h"
#include <QUuid>
#include <QSize>

class QAction;
#include <memory>

class TimelineWidget;
class TimelineItemModel;
class AssetParameterModel;
class EffectStackModel;
class MonitorProxy;
class MenuModel;

class TimelineTabs : public QuickPanel
{
    Q_OBJECT
    Q_PROPERTY(QVariantList sequences READ sequences NOTIFY sequencesChanged)
    Q_PROPERTY(int selected READ currentIndex NOTIFY selectionChanged)
public:
    QVariantList sequences() const;
    int currentIndex() const { return m_current; }
    int count() const { return m_pages.size(); }
    Q_INVOKABLE void setCurrentIndex(int index);
    Q_INVOKABLE void moveSequence(int from, int to);
    Q_INVOKABLE void addSequence();
    Q_INVOKABLE bool dropSequenceEffect(const QString &effect, const QString &source);
    Q_INVOKABLE void onTabBarDoubleClicked(int index);

    /** @brief Construct the tabs as well as the widget for the main timeline */
    TimelineTabs(QObject *parent = nullptr);
    ~TimelineTabs() override;

    /** @brief Returns a pointer to the current timeline */
    TimelineWidget *getCurrentTimeline() const;
    /** @brief Activate a timeline tab by uuid */
    bool raiseTimeline(const QUuid &uuid);
    void disconnectTimeline(TimelineWidget *timeline);
    /** @brief Store timeline menus */
    void setTimelineMenu(MenuModel *compositionMenu, MenuModel *timelineMenu, MenuModel *guideMenu, MenuModel *timelineRulerMenu, QAction *editGuideAction, MenuModel *headerMenu,
                         MenuModel *thumbsMenu, MenuModel *subtitleClipMenu, MenuModel *addClipMenu);
    /** @brief Mark a tab as modified */
    void setModified(const QUuid &uuid, bool modified);
    /** @brief Returns the uuid list for opened timeline tabs. */
    const QStringList openedSequences();
    /** @brief Get a timeline tab by uuid. */
    TimelineWidget *getTimeline(const QUuid uuid) const;
    /** @brief We display the current tab's name in window title if the tab bar is hidden
     */
    void updateWindowTitle();
    /** @brief Build the timeline clip menu with dynamic actions. */
    void buildClipMenu();

protected:
    /** @brief Helper function to connect a timeline's signals/slots*/
    TimelineWidget *timelineAt(int index) const;
    void connectTimeline(TimelineWidget *timeline);

Q_SIGNALS:
    void sequencesChanged();
    void selectionChanged();
    void currentChanged(int index);
    /** @brief Change the level of zoom
        This is an input signal, forwarded to the timelines
     */
    void changeZoom(int value, bool zoomOnMouse);
    void fitZoom();
    /** @brief Requests that a given parameter model is displayed in the asset panel */
    void showTransitionModel(int tid, std::shared_ptr<AssetParameterModel>);
    /** @brief Requests that a given mix is displayed in the asset panel */
    void showMixModel(int cid, std::shared_ptr<AssetParameterModel>, bool refreshOnly);
    /** @brief Requests that a given effectstack model is displayed in the asset panel */
    void showItemEffectStack(const QString &clipName, std::shared_ptr<EffectStackModel>, QSize size, bool showKeyframes);
    void showSubtitle(int itemId);
    void updateAssetPosition(int itemId, const QUuid uuid);
    /** @brief Zoom level changed in timeline, update slider
     */
    void updateZoom(int);

public Q_SLOTS:
    TimelineWidget *addTimeline(const QUuid uuid, int ix, const QString &tabName, std::shared_ptr<TimelineItemModel> timelineModel, MonitorProxy *proxy,
                                bool openInMonitor = true);
    void connectCurrent(int ix);
    void doConnectCurrent(int ix, bool openInMonitor = true);
    void closeTimelineByIndex(int ix);
    void closeTimelineTab(const QUuid uuid, bool checkActiveClosed = false);
    void renameTab(const QUuid &uuid, const QString &name);
    void slotNextSequence();
    void slotPreviousSequence();

private Q_SLOTS:
    /** @brief Save an image of the timeline
     */
    void saveTimelinePreview(const QString &path);

private:
    struct Page
    {
        TimelineWidget *timeline;
        QString name;
        bool modified{false};
    };
    QList<Page> m_pages;
    int m_current{-1};
    QQuickItem *m_viewport{nullptr};
    void removeTab(int index);
    QString tabText(int index) const;
    TimelineWidget *m_activeTimeline;
    MenuModel *m_timelineClipMenu{nullptr};
    MenuModel *m_timelineCompositionMenu;
    MenuModel *m_timelineMenu;
    MenuModel *m_timelineRulerMenu;
    MenuModel *m_guideMenu;
    MenuModel *m_headerMenu;
    MenuModel *m_thumbsMenu;
    QAction *m_editGuideAction;
    MenuModel *m_timelineSubtitleClipMenu;
    MenuModel *m_timelineAddClipMenu{nullptr};
    QMutex m_lock;
    int getTimelineIndex(const QUuid &uuid);
};
