/*
    SPDX-FileCopyrightText: 2017 Nicolas Carion
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "layouts/editorcommands.h"
#include "assets/model/assetparametermodel.hpp"
#include "dialogs/userprompt.h"
#include "audiomixer/mixermanager.hpp"
#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "mainwindow.h"
#include "monitor/monitor.h"
#include "monitor/monitormanager.h"
#include "monitor/monitorproxy.h"
#include "project/projectmanager.h"
#include "qmltypes/thumbnailprovider.h"
#include "timelinecontroller.h"
#include "timelinetabs.hpp"
#include "timelinewidget.h"


#include "widgets/menumodel.h"
#include "widgets/panelpointerfilter.h"
#include "widgets/kdemenus.h"
#include <QQuickItem>
#include <QQuickItemGrabResult>
#include <QMouseEvent>
#include <QFontDatabase>

TimelineTabs::TimelineTabs(QObject *parent)
    : QuickPanel(Core::sharedQmlEngine(), parent)
    , m_activeTimeline(nullptr)
{
    setInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(this)}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("TimelineWorkspace"));
    pCore->monitorManager()->projectMonitor()->workspace()->rootObject()->setProperty("tabs", QVariant::fromValue(this));
    m_viewport = rootObject()->findChild<QQuickItem *>(QStringLiteral("sequenceViewport"));
    new PanelPointerFilter(m_viewport, [this](QEvent *event) {
        if (m_activeTimeline && (event->type() == QEvent::MouseButtonPress || event->type() == QEvent::MouseMove)) {
            m_activeTimeline->trackMouse(static_cast<QMouseEvent *>(event));
        }
        return false;
    });
    connect(this, &TimelineTabs::currentChanged, this, &TimelineTabs::connectCurrent);
    connect(pCore.get(), &Core::saveTimelinePreview, this, &TimelineTabs::saveTimelinePreview);
}

TimelineTabs::~TimelineTabs()
{
    for (const auto &page : std::as_const(m_pages)) {
        delete page.timeline;
    }
    unload();
}

QVariantList TimelineTabs::sequences() const
{
    QVariantList rows;
    rows.reserve(count());
    for (const auto &page : m_pages) {
        rows.append(QVariantMap{{QStringLiteral("name"), KLocalizedString::removeAcceleratorMarker(page.name)}, {QStringLiteral("modified"), page.modified}});
    }
    return rows;
}

TimelineWidget *TimelineTabs::timelineAt(int index) const
{
    return index >= 0 && index < count() ? m_pages.at(index).timeline : nullptr;
}

QString TimelineTabs::tabText(int index) const
{
    return index >= 0 && index < count() ? m_pages.at(index).name : QString();
}

void TimelineTabs::setCurrentIndex(int index)
{
    auto *next = timelineAt(index);
    if (!next || m_current == index) {
        return;
    }
    if (auto *previous = timelineAt(m_current)) {
        previous->rootObject()->setVisible(false);
    }
    m_current = index;
    next->rootObject()->setVisible(true);
    Q_EMIT selectionChanged();
    Q_EMIT currentChanged(index);
}

void TimelineTabs::moveSequence(int from, int to)
{
    if (from == to || !timelineAt(from) || !timelineAt(to)) {
        return;
    }
    auto *active = timelineAt(m_current);
    m_pages.move(from, to);
    m_current = getTimelineIndex(active->getUuid());
    Q_EMIT sequencesChanged();
    Q_EMIT selectionChanged();
}

void TimelineTabs::removeTab(int index)
{
    const bool selected = index == m_current;
    m_pages.removeAt(index);
    if (selected) {
        m_current = -1;
    } else if (index < m_current) {
        --m_current;
    }
    Q_EMIT sequencesChanged();
    if (selected && count() > 0) {
        setCurrentIndex(qMin(index, count() - 1));
    } else {
        Q_EMIT selectionChanged();
    }
}

void TimelineTabs::addSequence()
{
    pCore->triggerAction(QStringLiteral("add_playlist_clip"));
}

bool TimelineTabs::dropSequenceEffect(const QString &effect, const QString &source)
{
    auto *timeline = getCurrentTimeline();
    const auto model = timeline ? timeline->model() : nullptr;
    if (!model) {
        return false;
    }
    return source.isEmpty() ? model->addTrackEffect(-1, effect) : model->copyTrackEffect(-1, source);
}

void TimelineTabs::updateWindowTitle()
{
    // Show current timeline name in Window title if we have multiple sequences but only one opened
    if (m_activeTimeline == nullptr || pCore->currentDoc()->closing) {
        return;
    }
    if (count() == 1 && pCore->projectItemModel()->sequenceCount() > 1) {
        pCore->window()->setWindowTitle(pCore->currentDoc()->description(KLocalizedString::removeAcceleratorMarker(tabText(0))));
        m_activeTimeline->model()->updateVisibleSequenceName(tabText(0));
    } else {
        pCore->window()->setWindowTitle(pCore->currentDoc()->description());
        m_activeTimeline->model()->updateVisibleSequenceName(QString());
    }
}

bool TimelineTabs::raiseTimeline(const QUuid &uuid)
{
    for (int i = 0; i < count(); i++) {
        TimelineWidget *timeline = timelineAt(i);
        if (timeline->getUuid() == uuid) {
            if (i != currentIndex()) {
                setCurrentIndex(i);
            }
            return true;
        }
    }
    return false;
}

int TimelineTabs::getTimelineIndex(const QUuid &uuid)
{
    for (int i = 0; i < count(); i++) {
        TimelineWidget *timeline = timelineAt(i);
        if (timeline->getUuid() == uuid) {
            return i;
        }
    }
    return -1;
}

void TimelineTabs::setModified(const QUuid &uuid, bool modified)
{
    for (int i = 0; i < count(); i++) {
        TimelineWidget *timeline = timelineAt(i);
        if (timeline->getUuid() == uuid) {
            m_pages[i].modified = modified;
            Q_EMIT sequencesChanged();
            break;
        }
    }
}

TimelineWidget *TimelineTabs::addTimeline(const QUuid uuid, int ix, const QString &tabName, std::shared_ptr<TimelineItemModel> timelineModel,
                                          MonitorProxy *proxy, bool openInMonitor)
{
    QMutexLocker lk(&m_lock);
    if (count() == 1 && m_activeTimeline) {
        m_activeTimeline->model()->updateVisibleSequenceName(QString());
    }
    disconnect(this, &TimelineTabs::currentChanged, this, &TimelineTabs::connectCurrent);
    TimelineWidget *newTimeline = new TimelineWidget(uuid, m_viewport);
    newTimeline->setTimelineMenu(m_timelineClipMenu, m_timelineCompositionMenu, m_timelineMenu, m_guideMenu, m_timelineRulerMenu, m_editGuideAction,
                                 m_headerMenu, m_thumbsMenu, m_timelineSubtitleClipMenu, m_timelineAddClipMenu);
    newTimeline->setModel(timelineModel, proxy);
    newTimeline->setParent(this);
    const int newIndex = ix < 0 || ix >= count() ? count() : ix;
    if (m_current >= newIndex) {
        ++m_current;
    }
    m_pages.insert(newIndex, Page{newTimeline, tabName});
    Q_EMIT sequencesChanged();
    setCurrentIndex(newIndex);
    lk.unlock();
    doConnectCurrent(newIndex, openInMonitor);
    connect(this, &TimelineTabs::currentChanged, this, &TimelineTabs::connectCurrent);
    return newTimeline;
}

void TimelineTabs::connectCurrent(int ix)
{
    doConnectCurrent(ix, true);
}

void TimelineTabs::doConnectCurrent(int ix, bool openInMonitor)
{
    QMutexLocker lk(&m_lock);
    QUuid previousTab = QUuid();
    if (m_activeTimeline && m_activeTimeline->model()) {
        previousTab = m_activeTimeline->getUuid();
        pCore->window()->disableMulticam();
        if (openInMonitor && !pCore->currentDoc()->loading) {
            if (pCore->isMediaCapturing()) {
                pCore->switchCapture();
            } else if (pCore->isMediaMonitoring()) {
                pCore->setAudioMonitoring(false);
            }
            int pos = pCore->getMonitorPosition();
            m_activeTimeline->model()->updateDuration();
            std::pair<int, int> durations = m_activeTimeline->model()->durations();
            qDebug() << "::::: GOT SEQUENCES DURATIONS: " << durations;
            if (durations.second > 0) {
                int previousIndex = getTimelineIndex(previousTab);
                const QString seqName = KLocalizedString::removeAcceleratorMarker(tabText(previousIndex));
                // A sequence was made shorter, this will resize its instance in other sequences. Warn user
                if (Prompt::choose(ownerWindow(),
                                   i18n("The timeline sequence <b>%1</b> was shortened.<br/>Resize all instances in other timelines ?<br>Not "
                                        "resizing will temporarily keep the current duration in all other sequences.",
                                        seqName),
                                   {}, i18nc("@action:button", "Resize"), i18nc("@action:button", "Don't Resize")) == Prompt::Primary) {
                    durations.second = 0;
                }
            }
            pCore->bin()->updateSequenceClip(previousTab, durations, pos);
        }
        pCore->window()->disconnectTimeline(m_activeTimeline);
        disconnectTimeline(m_activeTimeline);
    } else {
        qDebug() << "==== NO PREVIOUS TIMELINE";
    }
    if (ix < 0 || ix >= count() || pCore->currentDoc()->closing) {
        m_activeTimeline = nullptr;
        qDebug() << "==== ABORTING NO TIMELINE AVAILABLE";
        return;
    }
    m_activeTimeline = timelineAt(ix);
    if (m_activeTimeline->model() == nullptr || m_activeTimeline->model()->m_closing) {
        // Closing app
        qDebug() << "++++++++++++\n\nCLOSING APP\n\n+++++++++++++";
        return;
    }
    if (openInMonitor) {
        pCore->window()->connectTimeline();
        connectTimeline(m_activeTimeline);
        updateWindowTitle();
        if (!m_activeTimeline->model()->isLoading) {
            pCore->bin()->sequenceActivated();
            pCore->projectManager()->polishTimelines({m_activeTimeline->getUuid()});
        }
        // Wait a few milliseconds to allow for the qml view to display
        pCore->monitorManager()->projectMonitor()->refreshMonitorTimer.start();
    } else {
        connectTimeline(m_activeTimeline);
    }
}

void TimelineTabs::renameTab(const QUuid &uuid, const QString &name)
{
    qDebug() << "==== READY TO RENAME!!!!!!!!!";
    for (int i = 0; i < count(); i++) {
        if (timelineAt(i)->getUuid() == uuid) {
            m_pages[i].name = name;
            Q_EMIT sequencesChanged();
            pCore->projectManager()->setTimelineProperty(uuid, QStringLiteral("wunjo:clipname"), name);
            updateWindowTitle();
            break;
        }
    }
}

void TimelineTabs::closeTimelineByIndex(int ix)
{
    TimelineWidget *timeline = timelineAt(ix);
    if (!timeline || count() <= 1) {
        return;
    }
    if (timeline == m_activeTimeline) {
        Q_EMIT timeline->model()->requestClearAssetView(-1);
        pCore->clearTimeRemap();
        pCore->mixer()->unsetModel();
        pCore->window()->disableMulticam();
        m_activeTimeline->model()->updateDuration();
        // timeline->controller()->saveSequenceProperties();
    }
    const QString seqName = KLocalizedString::removeAcceleratorMarker(tabText(ix));
    std::shared_ptr<TimelineItemModel> model = timeline->model();
    const QUuid uuid = timeline->getUuid();
    const QString id = pCore->projectItemModel()->getSequenceId(uuid);
    Fun undo = [uuid, id, model]() { return pCore->projectManager()->openTimeline(id, -1, uuid, -1, false, model); };
    Fun redo = [this, uuid]() {
        const int ix = getTimelineIndex(uuid);
        if (ix < 0) {
            return false;
        }
        pCore->projectManager()->closeTimeline(uuid, false, false);
        TimelineWidget *timeline = timelineAt(ix);
        removeTab(ix);
        timeline->blockSignals(true);
        if (timeline == m_activeTimeline) {
            pCore->window()->disconnectTimeline(timeline);
            disconnectTimeline(timeline);
        }
        if (m_activeTimeline == timeline) {
            m_activeTimeline = nullptr;
        }
        delete timeline;
        updateWindowTitle();
        return true;
    };
    redo();
    pCore->pushUndo(undo, redo, i18n("Close %1", seqName));
}

TimelineWidget *TimelineTabs::getCurrentTimeline() const
{
    return m_activeTimeline;
}

void TimelineTabs::closeTimelineTab(const QUuid uuid, bool checkActiveClosed)
{
    QMutexLocker lk(&m_lock);
    int currentCount = count();
    bool activeTimelineClosed = false;
    disconnect(this, &TimelineTabs::currentChanged, this, &TimelineTabs::connectCurrent);
    bool closing = pCore->currentDoc()->closing;
    for (int i = 0; i < currentCount; i++) {
        TimelineWidget *timeline = timelineAt(i);
        if (uuid == timeline->getUuid()) {
            removeTab(i);
            timeline->blockSignals(true);
            if (timeline == m_activeTimeline) {
                activeTimelineClosed = true;
                Q_EMIT showSubtitle(-1);
                pCore->window()->disconnectTimeline(timeline, closing);
                disconnectTimeline(timeline);
                m_activeTimeline = nullptr;
            }
            delete timeline;
            // pCore->projectManager()->closeTimeline(uuid);
            if (currentCount == 2) {
                updateWindowTitle();
            }
            break;
        }
    }
    lk.unlock();
    if (closing) {
        // We are closing document, no need to reconnect
        return;
    }
    connect(this, &TimelineTabs::currentChanged, this, &TimelineTabs::connectCurrent);
    // if the tab is being closed by an undo action,
    // we need to trigger the connection of the remaining tab, as the undo stack won't trigger a currentChanged signal
    if (checkActiveClosed && activeTimelineClosed && count() > 0) {
        connectCurrent(currentIndex());
    }
}

void TimelineTabs::connectTimeline(TimelineWidget *timeline)
{
    int position = pCore->currentDoc()->getSequenceProperty(timeline->getUuid(), QStringLiteral("position"), QString::number(0)).toInt();
    pCore->monitorManager()->projectMonitor()->getControllerProxy()->setCursorPosition(position);
    connect(timeline, &TimelineWidget::focusProjectMonitor, pCore->monitorManager(), &MonitorManager::focusProjectMonitor, Qt::DirectConnection);
    connect(this, &TimelineTabs::changeZoom, timeline, &TimelineWidget::slotChangeZoom);
    connect(this, &TimelineTabs::fitZoom, timeline, &TimelineWidget::slotFitZoom);
    connect(timeline->controller(), &TimelineController::showTransitionModel, this, &TimelineTabs::showTransitionModel);
    connect(timeline->controller(), &TimelineController::showMixModel, this, &TimelineTabs::showMixModel);
    connect(timeline->controller(), &TimelineController::updateZoom, this, [&](double value) { Q_EMIT updateZoom(getCurrentTimeline()->zoomForScale(value)); });
    connect(timeline->controller(), &TimelineController::showItemEffectStack, this, &TimelineTabs::showItemEffectStack);
    connect(timeline->controller(), &TimelineController::showSubtitle, this, &TimelineTabs::showSubtitle);
    connect(timeline->controller(), &TimelineController::updateAssetPosition, this, &TimelineTabs::updateAssetPosition);
    connect(timeline->controller(), &TimelineController::centerView, timeline, &TimelineWidget::slotCenterView);

    connect(pCore->monitorManager()->projectMonitor(), &Monitor::zoneUpdated, m_activeTimeline, &TimelineWidget::zoneUpdated);
    connect(pCore->monitorManager()->projectMonitor(), &Monitor::zoneUpdatedWithUndo, m_activeTimeline, &TimelineWidget::zoneUpdatedWithUndo);
    connect(m_activeTimeline, &TimelineWidget::zoneMoved, pCore->monitorManager()->projectMonitor(), &Monitor::slotLoadClipZone);
    connect(pCore->monitorManager()->projectMonitor(), &Monitor::addTimelineEffect, m_activeTimeline->controller(),
            &TimelineController::addEffectToCurrentClip);
    QQmlEngine::setObjectOwnership(pCore->monitorManager()->projectMonitor()->getControllerProxy(), QQmlEngine::CppOwnership);
    pCore->monitorManager()->projectMonitor()->workspace()->rootObject()->setProperty("timeline", QVariant::fromValue(timeline));
    Q_EMIT timeline->controller()->selectionChanged();
    timeline->rootObject()->setEnabled(true);
    timeline->focusTimeline();
}

void TimelineTabs::disconnectTimeline(TimelineWidget *timeline)
{
    pCore->monitorManager()->projectMonitor()->workspace()->rootObject()->setProperty("timeline", QVariant::fromValue<TimelineWidget *>(nullptr));
    timeline->rootObject()->setEnabled(false);
    disconnect(timeline, &TimelineWidget::focusProjectMonitor, pCore->monitorManager(), &MonitorManager::focusProjectMonitor);
    disconnect(this, &TimelineTabs::changeZoom, timeline, &TimelineWidget::slotChangeZoom);
    disconnect(this, &TimelineTabs::fitZoom, timeline, &TimelineWidget::slotFitZoom);
    disconnect(timeline->controller(), &TimelineController::showTransitionModel, this, &TimelineTabs::showTransitionModel);
    disconnect(timeline->controller(), &TimelineController::showMixModel, this, &TimelineTabs::showMixModel);
    disconnect(timeline->controller(), &TimelineController::showItemEffectStack, this, &TimelineTabs::showItemEffectStack);
    disconnect(timeline->controller(), &TimelineController::showSubtitle, this, &TimelineTabs::showSubtitle);
    disconnect(timeline->controller(), &TimelineController::updateAssetPosition, this, &TimelineTabs::updateAssetPosition);

    disconnect(pCore->monitorManager()->projectMonitor(), &Monitor::zoneUpdated, timeline, &TimelineWidget::zoneUpdated);
    disconnect(pCore->monitorManager()->projectMonitor(), &Monitor::zoneUpdatedWithUndo, timeline, &TimelineWidget::zoneUpdatedWithUndo);
    disconnect(timeline, &TimelineWidget::zoneMoved, pCore->monitorManager()->projectMonitor(), &Monitor::slotLoadClipZone);
    disconnect(pCore->monitorManager()->projectMonitor(), &Monitor::addTimelineEffect, timeline->controller(), &TimelineController::addEffectToCurrentClip);
}

void TimelineTabs::buildClipMenu()
{
    if (m_timelineClipMenu) {
        m_timelineClipMenu->clear();
        if (m_timelineAddClipMenu) {
            m_timelineAddClipMenu->addMenu(pCore->window()->commandMenu(QStringLiteral("generators")));
        }
    } else {
        m_timelineClipMenu = new MenuModel(this);
    }
    KActionCollection *coll = pCore->commands().actionCollection();
    // [Wunjo] AI tools sit at the top of the clip menu, spelled out in full
    // so they catch the eye; every AI plugin gathers here. Video tools are
    // hidden on audio clips and vice versa (see TimelineWidget::showClipMenu).
    MenuModel *aiMenu = new MenuModel(i18n("Artificial Intelligence"), m_timelineClipMenu);
    aiMenu->menuAction()->setIcon(QIcon::fromTheme(QStringLiteral("tools-wizard")));
    aiMenu->menuAction()->setObjectName(QStringLiteral("ai_menu"));
    if (QAction *maskAction = coll->action(QStringLiteral("ai_object_mask"))) {
        aiMenu->addAction(maskAction);
    }
    if (QAction *facesAction = coll->action(QStringLiteral("ai_detect_faces"))) {
        aiMenu->addAction(facesAction);
    }
    if (QAction *speechAction = coll->action(QStringLiteral("audio_recognition"))) {
        // proxy action: its visibility is tuned per clip, which must not
        // affect the global action used in the Sequence > Subtitles menu
        QAction *speechProxy = new QAction(speechAction->icon(), speechAction->text(), aiMenu);
        speechProxy->setObjectName(QStringLiteral("ai_speech_proxy"));
        connect(speechProxy, &QAction::triggered, speechAction, &QAction::trigger);
        aiMenu->addAction(speechProxy);
    }
    m_timelineClipMenu->addMenu(aiMenu);
    m_timelineClipMenu->addSeparator();
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("edit_copy")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("paste_effects")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("delete_effects")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("group_clip")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("ungroup_clip")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("edit_item_duration")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("clip_split")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("clip_switch")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("delete_timeline_clip")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("extract_clip")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("replace_timeline_clip")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("save_to_bin")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("send_sequence")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("copy_to_sequence")));

    MenuModel *markerMenu = pCore->window()->commandMenu(QStringLiteral("markers"));
    if (markerMenu) {
        m_timelineClipMenu->addMenu(markerMenu);
    }
    MenuModel *alignMenu = new MenuModel(i18n("Align to Reference"), m_timelineClipMenu);
    if (alignMenu) {
        m_timelineClipMenu->addMenu(alignMenu);
    }
    alignMenu->addAction(coll->action(QStringLiteral("set_audio_align_ref")));
    alignMenu->addAction(coll->action(QStringLiteral("align_audio")));
    alignMenu->addAction(coll->action(QStringLiteral("set_timecode_ref")));
    alignMenu->addAction(coll->action(QStringLiteral("align_timecode")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("edit_item_speed")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("edit_item_remap")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("clip_in_project_tree")));
    m_timelineClipMenu->addAction(coll->action(QStringLiteral("cut_timeline_clip")));
    for (const auto &page : std::as_const(m_pages)) {
        page.timeline->refreshClipMenu(m_timelineClipMenu);
    }
}

void TimelineTabs::setTimelineMenu(MenuModel *compositionMenu, MenuModel *timelineMenu, MenuModel *guideMenu, MenuModel *timelineRulerMenu, QAction *editGuideAction,
                                   MenuModel *headerMenu, MenuModel *thumbsMenu, MenuModel *subtitleClipMenu, MenuModel *addClipMenu)
{
    if (!m_timelineClipMenu) {
        buildClipMenu();
    }
    m_timelineCompositionMenu = compositionMenu;
    m_timelineMenu = timelineMenu;
    m_timelineRulerMenu = timelineRulerMenu;
    m_guideMenu = guideMenu;
    m_headerMenu = headerMenu;
    m_thumbsMenu = thumbsMenu;
    m_headerMenu->addMenu(m_thumbsMenu);
    m_timelineSubtitleClipMenu = subtitleClipMenu;
    m_editGuideAction = editGuideAction;
    m_timelineAddClipMenu = addClipMenu;
}

const QStringList TimelineTabs::openedSequences()
{
    QStringList result;
    for (int i = 0; i < count(); i++) {
        result << timelineAt(i)->getUuid().toString();
    }
    return result;
}

TimelineWidget *TimelineTabs::getTimeline(const QUuid uuid) const
{
    for (int i = 0; i < count(); i++) {
        TimelineWidget *tl = timelineAt(i);
        if (tl->getUuid() == uuid) {
            return tl;
        }
    }
    return nullptr;
}

void TimelineTabs::slotNextSequence()
{
    int max = count();
    int focus = currentIndex() + 1;
    if (focus >= max) {
        focus = 0;
    }
    setCurrentIndex(focus);
}

void TimelineTabs::slotPreviousSequence()
{
    int focus = currentIndex() - 1;
    if (focus < 0) {
        focus = count() - 1;
    }
    setCurrentIndex(focus);
}

void TimelineTabs::onTabBarDoubleClicked(int index)
{
    if (index == -1) {
        // No action when double clicking in empty space
        return;
    }
    const QString currentTabName = KLocalizedString::removeAcceleratorMarker(tabText(index));
    const QString newName = Prompt::input(ownerWindow(), i18n("Rename Sequence"), i18n("Rename Sequence"), currentTabName);
    if (!newName.isEmpty()) {
        TimelineWidget *timeline = timelineAt(index);
        if (timeline) {
            const QString id = pCore->projectItemModel()->getSequenceId(timeline->getUuid());
            std::shared_ptr<ProjectClip> clip = pCore->projectItemModel()->getClipByBinID(id);
            if (clip) {
                clip->rename(newName, 0);
            }
        }
    }
}

void TimelineTabs::saveTimelinePreview(const QString &path)
{
    // Workspaces such as Motion may have no mounted timeline surface.
    if (!isVisible() || !ownerWindow()) {
        return;
    }
    const auto preview = rootObject()->grabToImage();
    if (preview) {
        connect(preview.data(), &QQuickItemGrabResult::ready, this, [preview, path]() {
            preview->image().scaledToWidth(600, Qt::SmoothTransformation).save(path);
        }, Qt::SingleShotConnection);
    }
}
