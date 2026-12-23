/*
    SPDX-FileCopyrightText: 2007 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "layouts/editorcommands.h"
#include "widgets/quickmenu.h"
#include "monitor.h"
#include "dialogs/userprompt.h"
#include "editortoolbar.h"
#include "bin/bin.h"
#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "capture/mediacapture.h"
#include "core.h"
#include "plugins/plugineffects.h"
#include "plugins/pluginmanager.h"
#include "plugins/pluginsetup.h"
#include "dialogs/markerdialog.h"
#include "doc/wunjodoc.h"
#include "doc/kthumb.h"
#include "jobs/cuttask.h"
#include "wunjosettings.h"
#include "ai/facedatastore.h"
#include "ai/faceeffect.h"
#include "effects/effectstack/model/effectstackmodel.hpp"
#include "ai/facedetector.h"
#include "lib/audio/audioStreamInfo.h"
#include "mainwindow.h"
#include "mltcontroller/clipcontroller.h"
#include "project/dialogs/guideslist.h"
#include "videowidget.h"
#if defined(Q_OS_WIN)
#include "d3dvideowidget.h"
#include "openglvideowidget.h"
#elif defined(Q_OS_MACOS)
#include "metalvideowidget.h"
#else
// Linux
#include "openglvideowidget.h"
#endif

#include "bin/model/markersortmodel.h"
#include "monitormanager.h"
#include "monitorproxy.h"
#include "effects/effectsrepository.hpp"
#include "profiles/profilemodel.hpp"
#include "project/projectmanager.h"
#include "qmlmanager.h"
#include "recmanager.h"
#include "scopes/monitoraudiolevel.h"
#include "timeline2/model/snapmodel.hpp"
#include "timeline2/view/timelinecontroller.h"
#include "timeline2/view/timelinewidget.h"
#include "transitions/transitionsrepository.hpp"

#include "KLocalizedString"
#include <KColorScheme>
#include <KDualAction>
#include "project/dialogs/mediapicker.h"
#include "widgets/quickpanel.h"
#include <KRecentDirs>
#include <KSelectAction>

#include "wunjo_debug.h"
#include <QApplication>
#include <QClipboard>
#include <QDrag>
#include <QJsonArray>
#include <QJsonObject>
#include "widgets/menumodel.h"
#include "widgets/kdemenus.h"
#include <QMimeData>
#include <QQuickItem>
#include <QScreen>
#include <QStyle>
#include "layouts/editordock.h"
#include <QQuickWindow>
#include <QtConcurrent/QtConcurrentRun>
#include <utility>

#define SEEK_INACTIVE (-1)

static VideoWidget *createVideoView(Wunjo::MonitorId id)
{
#if defined(Q_OS_WIN)
    if (QQuickWindow::graphicsApi() == QSGRendererInterface::Direct3D11) {
        return new D3DVideoWidget(id);
    }
#endif
#if defined(Q_OS_MACOS)
    return new MetalVideoWidget(id);
#else
    return new OpenGLVideoWidget(id);
#endif
}

Monitor::Monitor(Wunjo::MonitorId id, MonitorManager *manager, QObject *parent)
    : AbstractMonitor(id, manager, parent)
    , m_controller(nullptr)
    , m_glMonitor(nullptr)
    , m_snaps(new SnapModel())
    , m_splitEffect(nullptr)
    , m_splitProducer(nullptr)
    , m_recManager(nullptr)
    , m_loopClipAction(nullptr)
    , m_contextMenu(nullptr)
    , m_markerMenu(nullptr)
    , m_audioChannels(nullptr)
    , m_loopClipTransition(true)
    , m_editMarker(nullptr)
    , m_forceSizeFactor(0)
    , m_lastMonitorSceneType(SceneType::MonitorSceneDefault)
{
    m_glMonitor = createVideoView(id);
    m_glMonitor->setObjectName(QStringLiteral("monitorVideoWindow"));
    m_glMonitor->refreshZoom = true;
    connect(m_glMonitor, &VideoWidget::passKeyEvent, this, &Monitor::doKeyPressEvent);
    connect(m_glMonitor, &VideoWidget::panView, this, &Monitor::panView);
    connect(m_glMonitor->getControllerProxy(), &MonitorProxy::requestSeek, this, &Monitor::processSeek, Qt::DirectConnection);
    connect(m_glMonitor->getControllerProxy(), &MonitorProxy::positionChanged, this, &Monitor::slotSeekPosition);
    connect(m_glMonitor->getControllerProxy(), &MonitorProxy::addTimelineEffect, this, &Monitor::addTimelineEffect);
    connect(m_glMonitor->getControllerProxy(), &MonitorProxy::rebuildAudio, this, &Monitor::rebuildAudio);

    m_qmlManager = new QmlManager(m_glMonitor, this);
    connect(this, &Monitor::blockSceneChange, m_qmlManager, &QmlManager::blockSceneChange);
    connect(m_qmlManager, &QmlManager::effectPointsChanged, this, &Monitor::effectPointsChanged, Qt::QueuedConnection);
    connect(m_qmlManager, &QmlManager::activateTrack, this, [&](int ix) { Q_EMIT activateTrack(ix, false); });

    connect(m_glMonitor, &VideoWidget::frameDisplayed, this, &Monitor::onFrameDisplayed, Qt::DirectConnection);
    connect(m_glMonitor, &VideoWidget::pressed, this, [this]() {
        if (m_id == Wunjo::ProjectMonitor && m_controls->rootObject()->property("editingClipMask").toBool()) {
            m_monitorManager->clipMonitor()->slotActivateMonitor();
        } else {
            slotActivateMonitor();
        }
    });
    connect(m_glMonitor, &VideoWidget::mouseSeek, this, &Monitor::slotMouseSeek);
    connect(m_glMonitor, &VideoWidget::switchFullScreen, this, &Monitor::slotSwitchFullScreen);
    connect(m_glMonitor, &VideoWidget::zoomChanged, this, &Monitor::setZoom);
    connect(m_glMonitor, SIGNAL(lockMonitor(bool)), this, SLOT(slotLockMonitor(bool)), Qt::DirectConnection);
    connect(m_glMonitor, &VideoWidget::showContextMenu, this, &Monitor::slotShowMenu);
    connect(m_glMonitor, &VideoWidget::gpuNotSupported, this, &Monitor::gpuError);

    auto *viewport = EditorWorkspace::panelParent(parent);
    m_workspace = new QuickPanel(Core::sharedQmlEngine(), viewport);
    m_workspace->setInitialProperties({{QStringLiteral("video"), QVariant::fromValue<QQuickWindow *>(m_glMonitor)}});
    m_workspace->loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("MonitorWorkspace"));
    auto *workspace = m_workspace->rootObject();
    connect(workspace, SIGNAL(scrolled(double,double,int)), this, SLOT(updateOffsets(double,double,int)));
    connect(m_glMonitor, &QWindow::widthChanged, this, [this]() { m_glMonitor->updateImagePosition(); });
    connect(m_glMonitor, &QWindow::heightChanged, this, [this]() { m_glMonitor->updateImagePosition(); });
    // The restored playhead may be set before the native video surface is shown.
    connect(m_glMonitor, &QWindow::visibleChanged, this, [this](bool visible) {
        if (!visible && !m_glMonitor->isVisible() && m_id == Wunjo::ClipMonitor && isActive()
            && m_workspace->rootObject() && m_workspace->rootObject()->property("embedded").toBool()
            && m_monitorManager->projectMonitorVisible()) {
            // Space should control the project after collapsing its source preview.
            m_monitorManager->activateMonitor(Wunjo::ProjectMonitor, false);
        }
        if (visible && m_glMonitor->isVisible()) {
            if (m_id == Wunjo::ClipMonitor && m_controller && m_workspace->rootObject()->property("embedded").toBool()
                && !m_monitorManager->projectMonitor()->isPlaying()) {
                slotRefreshMonitor(true);
            } else {
                refreshMonitorIfActive(false);
            }
        }
    }, Qt::QueuedConnection);
    m_controls = new QuickPanel(Core::sharedQmlEngine(), workspace->findChild<QQuickItem *>(QStringLiteral("controlsHost")));
    workspace->setProperty("clipMonitor", id == Wunjo::ClipMonitor);
    if (id == Wunjo::ClipMonitor) {
        workspace->setProperty("sourceProxy", QVariant::fromValue(m_glMonitor->getControllerProxy()));
    }
    m_controls->setInitialProperties({{QStringLiteral("workspace"), QVariant::fromValue(workspace)}});
    m_controls->loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("MonitorControls"));
    auto *controls = m_controls->rootObject();
    auto *toolbarSlot = controls->findChild<QQuickItem *>(QStringLiteral("monitorAuxToolbar"));
    auto *playbackSlot = id == Wunjo::ClipMonitor ? toolbarSlot : controls->findChild<QQuickItem *>(QStringLiteral("monitorToolbar"));
    m_toolbar = new EditorToolBar(playbackSlot, true);
    m_toolbar->setOption("workspace", QVariant::fromValue(workspace));
    if (id == Wunjo::ClipMonitor) {
        workspace->setProperty("clipToolbar", QVariant::fromValue(m_toolbar->rootObject()));
    }
    connect(manager, &MonitorManager::updatePreviewScaling, this, [this]() {
        if (m_glMonitor->updateScaling()) {
            m_glMonitor->requestRefresh();
        }
    });

    if (id == Wunjo::ClipMonitor) {
        // Add options for recording
        m_recManager = new RecManager(this, toolbarSlot);
        connect(m_recManager, &RecManager::warningMessage, this, &Monitor::warningMessage);
        connect(m_recManager, &RecManager::addClipToProject, this, &Monitor::addClipToProject);
        connect(m_glMonitor, &VideoWidget::startDrag, this, &Monitor::slotStartDrag);
        connect(pCore.get(), &Core::binClipDeleted, m_glMonitor->getControllerProxy(), &MonitorProxy::clipDeleted);
        // Show timeline clip usage
        connect(pCore.get(), &Core::clipInstanceResized, this, [this](const QString &binId) {
            if (m_controller && activeClipId() == binId) {
                m_controller->checkClipBounds();
            }
        });

        m_toolbar->addCommand(manager->getAction(QStringLiteral("insert_project_tree")));
        m_toolbar->addControl(QStringLiteral("separator"));
        m_audioChannels = new MenuModel(i18n("Audio streams"), this);
        m_streamAction = m_audioChannels->menuAction();
        m_streamAction->setIcon(QIcon::fromTheme(QStringLiteral("speaker")));
        m_toolbar->addCommand(m_streamAction);
        m_streamAction->setVisible(false);

        // Connect job data
        connect(&pCore->taskManager, &TaskManager::detailedProgress, m_glMonitor->getControllerProxy(), &MonitorProxy::setJobsProgress);

        connect(m_audioChannels, &MenuModel::triggered, this, [this](QAction *ac) {
            // m_audioChannels->show();
            QList<QAction *> actions = m_audioChannels->actions();
            QMap<int, QString> enabledStreams;
            QVector<int> streamsList;
            if (ac->data().toInt() == INT_MAX) {
                // Merge stream selected, clear all others
                enabledStreams.clear();
                enabledStreams.insert(INT_MAX, i18n("Merged streams"));
                // Disable all other streams
                QSignalBlocker bk(m_audioChannels);
                for (auto act : std::as_const(actions)) {
                    if (act->isChecked() && act != ac) {
                        act->setChecked(false);
                    }
                    if (act->data().toInt() != INT_MAX) {
                        streamsList << act->data().toInt();
                    }
                }
            } else {
                for (auto act : std::as_const(actions)) {
                    if (act->isChecked()) {
                        // Audio stream is selected
                        if (act->data().toInt() == INT_MAX) {
                            QSignalBlocker bk(m_audioChannels);
                            act->setChecked(false);
                        } else {
                            enabledStreams.insert(act->data().toInt(), act->text().remove(QLatin1Char('&')));
                        }
                    }
                    if (act->data().toInt() != INT_MAX) {
                        streamsList << act->data().toInt();
                    }
                }
            }
            if (!enabledStreams.isEmpty()) {
                // Only 1 stream wanted, easy
                QMap<QString, QString> props;
                props.insert(QStringLiteral("audio_index"), QString::number(enabledStreams.firstKey()));
                props.insert(QStringLiteral("astream"), QString::number(streamsList.indexOf(enabledStreams.firstKey())));
                QList<int> streams = enabledStreams.keys();
                QStringList astreams;
                for (const int st : std::as_const(streams)) {
                    astreams << QString::number(st);
                }
                props.insert(QStringLiteral("wunjo:active_streams"), astreams.join(QLatin1Char(';')));
                m_controller->setProperties(props, true);
            } else {
                // No active stream
                QMap<QString, QString> props;
                props.insert(QStringLiteral("audio_index"), QStringLiteral("-1"));
                props.insert(QStringLiteral("astream"), QStringLiteral("-1"));
                props.insert(QStringLiteral("wunjo:active_streams"), QStringLiteral("-1"));
                m_controller->setProperties(props, true);
            }
        });
    } else if (id == Wunjo::ProjectMonitor) {
        // JBM - This caused the track audio levels to go blank on pause, doesn't seem to have another use
        // connect(m_glMonitor, &VideoWidget::paused, m_monitorManager, &MonitorManager::cleanMixer);
    }

    m_markIn = new QAction(QIcon::fromTheme(QStringLiteral("zone-in")), i18n("Set Zone In"), this);
    m_markOut = new QAction(QIcon::fromTheme(QStringLiteral("zone-out")), i18n("Set Zone Out"), this);
    m_toolbar->addCommand(m_markIn);
    m_toolbar->addCommand(m_markOut);
    connect(m_markIn, &QAction::triggered, this, [&, manager]() {
        m_monitorManager->activateMonitor(m_id);
        manager->getAction(QStringLiteral("mark_in"))->trigger();
    });
    connect(m_markOut, &QAction::triggered, this, [&, manager]() {
        m_monitorManager->activateMonitor(m_id);
        manager->getAction(QStringLiteral("mark_out"))->trigger();
    });
    m_toolbar->addControl(QStringLiteral("time"));
    // Per monitor rewind action
    QAction *rewind = new QAction(QIcon::fromTheme(QStringLiteral("media-seek-backward")), i18n("Rewind"), this);
    m_toolbar->addCommand(rewind);
    connect(rewind, &QAction::triggered, this, [&]() { Monitor::slotRewind(); });

    m_playMenu = new MenuModel(i18n("Play"), this);
    connect(m_playMenu, &MenuModel::aboutToShow, this, &Monitor::slotActivateMonitor);
    QAction *originalPlayAction = static_cast<KDualAction *>(manager->getAction(QStringLiteral("monitor_play")));
    m_playAction = new KDualAction(i18n("Play"), i18n("Pause"), this);
    m_playAction->setInactiveIcon(QIcon::fromTheme(QStringLiteral("media-playback-start")));
    m_playAction->setActiveIcon(QIcon::fromTheme(QStringLiteral("media-playback-pause")));
    connect(m_glMonitor, &VideoWidget::monitorPlay, m_playAction, &QAction::trigger);
    static const QRegularExpression tooltipRegexp(QStringLiteral("\\s\\(.*\\)"));
    QString strippedTooltip = m_playAction->toolTip().remove(tooltipRegexp);
    // append shortcut if it exists for action
    if (originalPlayAction->shortcut() == QKeySequence(0)) {
        m_playAction->setToolTip(strippedTooltip);
    } else {
        m_playAction->setToolTip(strippedTooltip + QStringLiteral(" (") + originalPlayAction->shortcut().toString(QKeySequence::NativeText) + QLatin1Char(')'));
    }
    m_playMenu->addAction(m_playAction);
    connect(m_playAction, &QAction::triggered, this, &Monitor::slotSwitchPlay);

    m_toolbar->addCommand(m_playAction, m_playMenu);

    // Per monitor forward action
    QAction *forward = new QAction(QIcon::fromTheme(QStringLiteral("media-seek-forward")), i18n("Forward"), this);
    m_toolbar->addCommand(forward);
    m_toolbar->addControl(QStringLiteral("duration"));
    connect(forward, &QAction::triggered, this, [this]() { Monitor::slotForward(); });

    m_configMenu = new MenuModel(i18n("More Options…"), this);
    auto *options = m_configMenu->menuAction();
    options->setIcon(QIcon::fromTheme(QStringLiteral("application-menu")));
    options->setWhatsThis(xi18nc("@info:whatsthis", "Opens the list of project/clip monitor options (e.g. audio volume, monitor size)."));
    connect(m_configMenu, &MenuModel::aboutToShow, this, &Monitor::updateMarkers);

    new QuickMenu(m_configMenu, [this](QQuickItem *slot) {
        auto *volume = new QuickPanel(Core::sharedQmlEngine(), slot);
        volume->setInitialProperties({{QStringLiteral("level"), WunjoSettings::volume()}});
        volume->loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("MonitorVolume"));
        connect(volume->rootObject(), SIGNAL(edited(int)), this, SLOT(slotSetVolume(int)));
    });

    m_markerMenu = new MenuModel(id == Wunjo::ClipMonitor ? i18n("Go to Clip Marker…") : i18n("Go to Timeline Marker…"), this);
    m_markerMenu->setEnabled(false);
    m_configMenu->addMenu(m_markerMenu);
    connect(m_markerMenu, &MenuModel::triggered, this, &Monitor::slotGoToMarker);
    m_forceSize = new KSelectAction(QIcon::fromTheme(QStringLiteral("transform-scale")), i18n("Force Monitor Size"), this);
    QAction *fullAction = m_forceSize->addAction(QIcon(), i18n("Force 100%"));
    fullAction->setData(100);
    QAction *halfAction = m_forceSize->addAction(QIcon(), i18n("Force 50%"));
    halfAction->setData(50);
    QAction *freeAction = m_forceSize->addAction(QIcon(), i18n("Free Resize"));
    freeAction->setData(0);
    m_configMenu->addMenu(KdeMenus::forAction(m_forceSize));
    m_forceSize->setCurrentAction(freeAction);
    connect(m_forceSize, &KSelectAction::actionTriggered, this, &Monitor::slotForceSize);

    if (m_id == Wunjo::ClipMonitor) {
        m_background = new KSelectAction(QIcon::fromTheme(QStringLiteral("paper-color")), i18n("Background Color"), this);
        QAction *blackAction = m_background->addAction(QIcon(), i18n("Black"));
        blackAction->setData("black");
        QAction *whiteAction = m_background->addAction(QIcon(), i18n("White"));
        whiteAction->setData("white");
        QAction *pinkAction = m_background->addAction(QIcon(), i18n("Pink"));
        pinkAction->setData("#ff00ff");
        QAction *checkerboardAction = m_background->addAction(QIcon(), i18n("Checkerboard"));
        checkerboardAction->setData("checkerboard");

        m_configMenu->addMenu(KdeMenus::forAction(m_background));
        if (WunjoSettings::monitor_background() == whiteAction->data().toString()) {
            m_background->setCurrentAction(whiteAction);
        } else if (WunjoSettings::monitor_background() == pinkAction->data().toString()) {
            m_background->setCurrentAction(pinkAction);
        } else if (WunjoSettings::monitor_background() == checkerboardAction->data().toString()) {
            m_background->setCurrentAction(checkerboardAction);
        } else {
            m_background->setCurrentAction(blackAction);
        }
        connect(m_background, &KSelectAction::actionTriggered, this, [this](QAction *a) {
            WunjoSettings::setMonitor_background(a->data().toString());
            buildBackgroundedProducer(position());
        });
    }

    connect(this, &Monitor::scopesClear, m_glMonitor, &VideoWidget::releaseAnalyse, Qt::DirectConnection);
    connect(m_glMonitor, &VideoWidget::analyseFrame, this, &Monitor::frameUpdated);
    connect(m_glMonitor->getControllerProxy(), &MonitorProxy::positionChanged, this, &Monitor::updateFaceOverlay);
    connect(m_glMonitor->getControllerProxy(), &MonitorProxy::faceMenuRequested, this, &Monitor::showFaceMenu);
    // an analysis that just finished must show up without seeking first
    connect(pCore.get(), &Core::faceDataChanged, this, [this](const QString &) { updateFaceOverlay(); });
    if (id == Wunjo::ProjectMonitor) {
        connect(m_glMonitor->getControllerProxy(), &MonitorProxy::saveZone, this, &Monitor::zoneUpdated);
        connect(m_glMonitor->getControllerProxy(), &MonitorProxy::saveZoneWithUndo, this, &Monitor::zoneUpdatedWithUndo);
        connect(m_glMonitor->getControllerProxy(), &MonitorProxy::switchFocusClip, this,
                []() { pCore->window()->getCurrentTimeline()->controller()->switchFocusClip(); });
        connect(m_glMonitor->getControllerProxy(), &MonitorProxy::enableTransform, this, [&]() {
            // We need to perform an async operation since it will delete the caller qml button
            auto controller = pCore->window()->getCurrentTimeline()->controller();
            QMetaObject::invokeMethod(controller, "enableBuildInTransform", Qt::QueuedConnection);
        });
    } else if (id == Wunjo::ClipMonitor) {
        connect(m_glMonitor->getControllerProxy(), &MonitorProxy::saveZone, this, &Monitor::updateClipZone);
    }
    connect(m_toolbar, &EditorToolBar::displayChanged, m_glMonitor->getControllerProxy(), &MonitorProxy::setTimeCode);
    connect(m_toolbar, &EditorToolBar::seekRequested, this, qOverload<int>(&Monitor::slotSeek));
    m_glMonitor->getControllerProxy()->setTimeCode(m_toolbar->displayText());
    connect(m_glMonitor->getControllerProxy(), &MonitorProxy::addRemoveKeyframe, this, &Monitor::addRemoveKeyframe);
    connect(m_glMonitor->getControllerProxy(), &MonitorProxy::seekToKeyframe, this, &Monitor::seekToKeyframe);

    m_toolbar->addCommand(manager->getAction(QStringLiteral("monitor_editmode")));

    m_toolbar->addCommand(options);
    m_toolbar->addControl(QStringLiteral("meter"));
    m_toolbar->setOption("showMeter", (WunjoSettings::monitoraudio() & m_id) != 0);
    m_toolbar->publish();
    m_audioLevels = new MonitorAudioLevel(this);
    connect(m_audioLevels, &MonitorAudioLevel::audioLevelsAvailable, m_toolbar, [this](const QVector<double> &levels) {
        m_toolbar->setOption("channels", int(levels.size()));
        m_toolbar->setOption("levels", QVariant::fromValue(levels));
    });
    if (id == Wunjo::ProjectMonitor) {
        connect(m_audioLevels, &MonitorAudioLevel::audioLevelsAvailable, pCore.get(), &Core::audioLevelsAvailable);
    }

    m_trimmingbar = new EditorToolBar(toolbarSlot);
    m_trimmingOffset = new QAction(this);
    m_trimmingbar->addControl(QStringLiteral("label"), m_trimmingOffset);

    m_fiveLess = new QAction(i18n("-5"), this);
    m_trimmingbar->addControl(QStringLiteral("text"), m_fiveLess);
    connect(m_fiveLess, &QAction::triggered, this, [&]() {
        slotTrimmingPos(-5);
        pCore->window()->getCurrentTimeline()->model()->requestSlipSelection(-5, true);
    });
    m_oneLess = new QAction(i18n("-1"), this);
    m_trimmingbar->addControl(QStringLiteral("text"), m_oneLess);
    connect(m_oneLess, &QAction::triggered, this, [&]() {
        slotTrimmingPos(-1);
        pCore->window()->getCurrentTimeline()->model()->requestSlipSelection(-1, true);
    });
    m_oneMore = new QAction(i18n("+1"), this);
    m_trimmingbar->addControl(QStringLiteral("text"), m_oneMore);
    connect(m_oneMore, &QAction::triggered, this, [&]() {
        slotTrimmingPos(1);
        pCore->window()->getCurrentTimeline()->model()->requestSlipSelection(1, true);
    });
    m_fiveMore = new QAction(i18n("+5"), this);
    m_trimmingbar->addControl(QStringLiteral("text"), m_fiveMore);
    connect(m_fiveMore, &QAction::triggered, this, [&]() {
        slotTrimmingPos(5);
        pCore->window()->getCurrentTimeline()->model()->requestSlipSelection(5, true);
    });

    m_trimmingbar->publish();
    m_trimmingbar->rootObject()->setVisible(false);

    // Load monitor overlay qml
    loadQmlScene(SceneType::MonitorSceneDefault);

    // Monitor dropped fps timer
    m_droppedTimer.setInterval(1000);
    m_droppedTimer.setSingleShot(false);
    connect(&m_droppedTimer, &QTimer::timeout, this, &Monitor::checkDrops);

    // Restore fullscreen state
    if (m_id == Wunjo::ProjectMonitor) {
        if (!WunjoSettings::project_monitor_fullscreen().isEmpty()) {
            slotSwitchFullScreen();
        }
    } else if (!WunjoSettings::clip_monitor_fullscreen().isEmpty()) {
        slotSwitchFullScreen();
    }
    refreshMonitorTimer.setSingleShot(true);
    refreshMonitorTimer.setInterval(250);
    connect(&refreshMonitorTimer, &QTimer::timeout, this, &Monitor::updateTimelineProducer);

    // Connect to palette updates to refresh timecode display styling
    connect(pCore.get(), &Core::updatePalette, this, &Monitor::applyTimecodeDisplayStyling);

    // Power management
    m_preventSleepTimer.setSingleShot(true);
    // Only prevent sleep if we play for more than 20 seconds to avoid always turning it on/off
    m_preventSleepTimer.setInterval(20000);
    connect(&m_preventSleepTimer, &QTimer::timeout, this, &Monitor::updatePowerManagement);
}

Monitor::~Monitor()
{
    destroyFullscreenMirror();
    m_markerModel.reset();
    m_workspace->unload();
    delete m_glMonitor;
}

void Monitor::updateOffsets(double horizontal, double vertical, int gutter)
{
    const int width = qMax(1, qRound(m_glMonitor->width() * m_glMonitor->zoom()));
    const int height = qMax(1, qRound(m_glMonitor->height() * m_glMonitor->zoom()));
    m_glMonitor->setOffsetX(qRound(width * horizontal), width, gutter);
    m_glMonitor->setOffsetY(qRound(height * vertical), height, gutter);
}

void Monitor::slotGetCurrentImage(bool request)
{
    m_glMonitor->sendFrameForAnalysis = request;
    if (request) {
        slotActivateMonitor();
        refreshMonitor(true);
        // Update analysis state
        QTimer::singleShot(500, m_monitorManager, &MonitorManager::checkScopes);
    } else {
        m_glMonitor->releaseAnalyse();
    }
}

void Monitor::refreshFaceDetection()
{
    // Face boxes live in the Project Monitor only: that is where the clip is
    // seen in its timeline context, which is also the clip the box acts on.
    // Active while any clip has the property enabled.
    m_faceDetectEnabled = m_id == Wunjo::ProjectMonitor && FaceDataStore::instance().hasAnyEnabled();
    updateFaceOverlay();
}

void Monitor::updateFaceOverlay()
{
    if (!m_faceDetectEnabled) {
        if (!m_glMonitor->getControllerProxy()->detectedFaces().isEmpty()) {
            m_glMonitor->getControllerProxy()->setDetectedFaces({});
        }
        return;
    }
    const int position = m_glMonitor->getControllerProxy()->getPosition();
    const QString dataFolder = pCore->currentDoc() ? pCore->currentDoc()->projectDataFolder() : QString();
    QList<QRectF> faces;
    FaceDataStore &store = FaceDataStore::instance();
    m_faceOverlayBinId.clear();
    m_faceOverlayTimelineCid = -1;
    m_faceOverlayClipIn = 0;
    m_faceOverlaySourcePos = position;
    if (pCore->window()->getCurrentTimeline() && pCore->window()->getCurrentTimeline()->model()) {
        // Find the clip that is actually on screen under the playhead: the
        // topmost one on a track that is not hidden. Whether it has faces is a
        // separate question, asked afterwards.
        //
        // Looking for the topmost clip *that has faces* instead — which is what
        // this did — skipped right past a clip covering the frame if nobody had
        // analysed it, and drew the boxes of the clip underneath over a picture
        // they had nothing to do with. A render placed on a track above its
        // source shows this immediately: the source's boxes float over a
        // different video, pointing at faces that are not where they say.
        auto model = pCore->window()->getCurrentTimeline()->model();
        int topTrackPosition = -1;
        int visibleCid = -1;
        const auto trackIds = model->getAllTracksIds();
        for (int trackId : trackIds) {
            if (model->isAudioTrack(trackId) || model->getTrackPosition(trackId) <= topTrackPosition) {
                continue;
            }
            // a hidden video track composites nothing, so it hides nothing either
            if (model->getTrackProperty(trackId, QStringLiteral("hide")).toInt() & 1) {
                continue;
            }
            const int cid = model->getClipByPosition(trackId, position);
            if (cid > -1) {
                topTrackPosition = model->getTrackPosition(trackId);
                visibleCid = cid;
            }
        }
        if (visibleCid > -1) {
            const QString binId = model->getClipBinId(visibleCid);
            if (store.isEnabled(binId)) {
                store.ensureLoaded(binId, dataFolder);
                const int sourcePos = position - model->getClipPosition(visibleCid) + model->getClipIn(visibleCid);
                faces = store.interpolatedFrameData(binId, sourcePos);
                m_faceOverlayBinId = binId;
                m_faceOverlayTimelineCid = visibleCid;
                m_faceOverlayClipIn = model->getClipIn(visibleCid);
                m_faceOverlaySourcePos = sourcePos;
            }
        }
    }
    QVariantList list;
    for (const QRectF &rect : faces) {
        list << rect;
    }
    if (list != m_glMonitor->getControllerProxy()->detectedFaces()) {
        m_glMonitor->getControllerProxy()->setDetectedFaces(list);
    }
}

void Monitor::showFaceMenu(int index)
{
    const QVariantList faces = m_glMonitor->getControllerProxy()->detectedFaces();
    if (index < 0 || index >= faces.size()) {
        return;
    }
    // The menu is the mount point for face-based tools: modules plug in here
    // and receive the face rect (normalized) + position from FaceDataStore
    auto *menu = new MenuModel(this);
    // one entry — it lands as a single Motion Tracker effect where the blur
    // type (blur / pixelate / opaque fill) and strength are switched anytime
    QAction *hideAction = menu->addAction(QIcon::fromTheme(QStringLiteral("view-hidden")), i18n("Hide Face"));
    connect(hideAction, &QAction::triggered, this, [this, index]() { applyFaceEffect(index); });
    QAction *maskAction = menu->addAction(QIcon::fromTheme(QStringLiteral("path-mask-edit")), i18n("Create Object Mask here…"));
    connect(maskAction, &QAction::triggered, this, []() {
        if (QAction *aiMask = pCore->commands().action(QStringLiteral("ai_object_mask"))) {
            aiMask->trigger();
        }
    });
    // Face-target plugins plug in here — the menu was always meant as the mount
    // point for face tools. Each receives the normalized face rect and the
    // source frame position; the detection and Hide Face code stay untouched.
    const QList<PluginManifest> facePlugins = PluginManager::instance().pluginsForTarget(QStringLiteral("face"));
    if (!facePlugins.isEmpty() && !m_faceOverlayBinId.isEmpty()) {
        menu->addSeparator();
        const QRectF rect = faces.at(index).toRectF();
        const int position = m_faceOverlaySourcePos;
        const QString binId = m_faceOverlayBinId;
        for (const PluginManifest &plugin : facePlugins) {
            // A plugin that brings an effect works through it: the entry puts
            // that effect on the clicked face, where its parameters are tuned
            // and keyframed. Only a plugin without one runs its script here.
            QList<PluginEffects::MenuEntry> entries;
            const QList<PluginEffect> effects = PluginEffects::menuEffects(plugin);
            if (!effects.isEmpty() && plugin.appliesEffectsTogether()) {
                // its effects are ways of working on one face: offer the
                // plugin once and put the whole set on the clicked face
                entries.append(PluginEffects::MenuEntry{plugin.name(), [this, index, plugin]() { applyPluginFaceEffect(index, plugin, {}); }});
            } else if (!effects.isEmpty()) {
                for (const PluginEffect &effect : effects) {
                    entries.append(PluginEffects::MenuEntry{EffectsRepository::get()->getName(effect.id),
                                                            [this, index, plugin, effect]() { applyPluginFaceEffect(index, plugin, effect); }});
                }
            } else {
                const QString pluginId = plugin.id();
                entries.append(PluginEffects::MenuEntry{plugin.name(), [pluginId, binId, rect, position]() {
                                    QJsonObject face;
                                    face.insert(QStringLiteral("rect"), QJsonArray{rect.x(), rect.y(), rect.width(), rect.height()});
                                    face.insert(QStringLiteral("position"), position);
                                    QJsonObject clip;
                                    clip.insert(QStringLiteral("bin_id"), binId);
                                    if (std::shared_ptr<ProjectClip> binClip = pCore->projectItemModel()->getClipByBinID(binId)) {
                                        clip.insert(QStringLiteral("path"), binClip->url());
                                    }
                                    QJsonObject input;
                                    input.insert(QStringLiteral("clips"), QJsonArray{clip});
                                    input.insert(QStringLiteral("face"), face);
                                    PluginManager::instance().runPlugin(pluginId, input);
                                }});
            }
            for (auto &entry : entries) {
                entry.trigger = [this, id = plugin.id(), binId, position, faces, trigger = std::move(entry.trigger)] {
                    const auto resume = [this, binId, position, faces, trigger] {
                        if (m_faceOverlayBinId == binId && m_faceOverlaySourcePos == position && m_glMonitor->getControllerProxy()->detectedFaces() == faces) {
                            trigger();
                        } else {
                            pCore->displayMessage(i18n("The plugin is ready. Select the action again."), InformationMessage);
                        }
                    };
                    if (!PluginSetup::defer(id, this, resume)) {
                        trigger();
                    }
                };
            }
            PluginEffects::addToMenu(menu, plugin, entries);
        }
    }
    QuickMenu::popupTemporary(menu, m_glMonitor->isTopLevel() ? m_glMonitor->contentItem() : m_workspace->rootObject(), QCursor::pos());
}

std::shared_ptr<EffectStackModel> Monitor::faceEffectStack()
{
    // The boxes come from the timeline clip under the playhead (see
    // updateFaceOverlay), so the effect goes on that clip.
    if (m_faceOverlayTimelineCid > -1 && pCore->window()->getCurrentTimeline() && pCore->window()->getCurrentTimeline()->model()) {
        return pCore->window()->getCurrentTimeline()->model()->getClipEffectStackModel(m_faceOverlayTimelineCid);
    }
    return nullptr;
}

void Monitor::applyPluginFaceEffect(int index, const PluginManifest &plugin, const PluginEffect &effect)
{
    const QVariantList faces = m_glMonitor->getControllerProxy()->detectedFaces();
    if (index < 0 || index >= faces.size() || m_faceOverlayBinId.isEmpty()) {
        return;
    }
    std::shared_ptr<EffectStackModel> stack = faceEffectStack();
    if (stack == nullptr) {
        return;
    }
    const bool wholeSet = effect.id.isEmpty();
    QString results;
    if (wholeSet || PluginEffects::needsFace(plugin, effect)) {
        // The effect (or the region it works inside) declared where the face
        // goes: fill it with the same track Hide Face uses, so it follows the
        // picked face instead of standing on a static rectangle.
        const QRectF face = faces.at(index).toRectF();
        results = FaceEffect::buildTrackerResults(m_faceOverlayBinId, m_faceOverlaySourcePos, m_faceOverlayClipIn, face, pCore->getCurrentFrameSize());
        if (results.isEmpty()) {
            pCore->displayMessage(i18n("No face track for this clip — run face detection first"), ErrorMessage);
            return;
        }
    }
    const bool applied = wholeSet ? PluginEffects::applyAll(stack, plugin, results) : PluginEffects::apply(stack, plugin, effect, results);
    if (applied) {
        pCore->displayMessage(i18n("%1 applied to the face — set it up in the effect stack", wholeSet ? plugin.name() : effect.name),
                              InformationMessage);
        refreshMonitor(true);
    }
}

void Monitor::applyFaceEffect(int index)
{
    const QVariantList faces = m_glMonitor->getControllerProxy()->detectedFaces();
    if (index < 0 || index >= faces.size() || m_faceOverlayBinId.isEmpty()) {
        return;
    }
    const QRectF face = faces.at(index).toRectF();
    const QSize profile = pCore->getCurrentFrameSize();
    // Shared approved logic (also used by the scripting/MCP entry point).
    const QString results =
        FaceEffect::buildTrackerResults(m_faceOverlayBinId, m_faceOverlaySourcePos, m_faceOverlayClipIn, face, profile);
    if (results.isEmpty()) {
        return;
    }
    std::shared_ptr<EffectStackModel> stack = faceEffectStack();
    if (stack == nullptr) {
        return;
    }
    // The Motion Tracker effect applies blur/pixelate/fill along an animated
    // rect; pre-filling `results` from the face data means no analysis pass.
    // The plain pixelate/blur effects stay available as generic effects —
    // this entry point only adds the face-driven variant.
    stringMap params;
    params.insert(QStringLiteral("results"), results);
    // pixelate by default; the type dropdown in the effect stack switches it
    params.insert(QStringLiteral("blur_type"), QStringLiteral("2"));
    params.insert(QStringLiteral("blur"), QString::number(FaceEffect::autoStrength(face, profile)));
    params.insert(QStringLiteral("shape_width"), QStringLiteral("0"));
    if (stack->appendEffect(QStringLiteral("opencv.tracker"), true, params)) {
        pCore->displayMessage(i18n("Face effect applied — tune strength or remove it in the effect stack"), InformationMessage);
        refreshMonitor(true);
    }
}

void Monitor::refreshIcons()
{
    QList<QAction *> allMenus = this->findChildren<QAction *>();
    for (int i = 0; i < allMenus.count(); i++) {
        QAction *m = allMenus.at(i);
        QIcon ic = m->icon();
        if (ic.isNull() || ic.name().isEmpty()) {
            continue;
        }
        QIcon newIcon = QIcon::fromTheme(ic.name());
        m->setIcon(newIcon);
    }
    QList<KDualAction *> allButtons = this->findChildren<KDualAction *>();
    for (int i = 0; i < allButtons.count(); i++) {
        KDualAction *m = allButtons.at(i);
        QIcon ic = m->activeIcon();
        if (ic.isNull() || ic.name().isEmpty()) {
            continue;
        }
        QIcon newIcon = QIcon::fromTheme(ic.name());
        m->setActiveIcon(newIcon);
        ic = m->inactiveIcon();
        if (ic.isNull() || ic.name().isEmpty()) {
            continue;
        }
        newIcon = QIcon::fromTheme(ic.name());
        m->setInactiveIcon(newIcon);
    }
}

QAction *Monitor::recAction()
{
    if (m_recManager) {
        return m_recManager->recAction();
    }
    return nullptr;
}

void Monitor::slotLockMonitor(bool lock)
{
    m_monitorManager->lockMonitor(m_id, lock);
}

void Monitor::setupMenu(MenuModel *goMenu, MenuModel *overlayMenu, QAction *playZone, QAction *playZoneFromCursor, QAction *loopZone, MenuModel *markerMenu,
                        QAction *loopClip)
{
    // XMLGUI recreates its own branches when toolbars are saved. Keep our
    // actions and their shortcut assignments alive across that operation.
    const bool initialSetup = !m_contextMenu;
    if (initialSetup) {
        m_contextMenu = new MenuModel(this);
        m_contextMenu->addMenu(m_playMenu);
        m_contextMenu->addMenu(m_markerMenu);
    }
    if (goMenu) {
        m_contextMenu->insertAction(m_markerMenu->menuAction(), goMenu->menuAction());
    }
    if (markerMenu) {
        m_contextMenu->insertAction(m_markerMenu->menuAction(), markerMenu->menuAction());
        m_editMarker = pCore->commands().action(QStringLiteral("edit_marker"));
    }
    if (!initialSetup) {
        m_contextMenu->addMenu(overlayMenu);
        return;
    }

    auto *quality = m_configMenu->addMenu(i18n("Preview Resolution"));
    for (const auto &scale : {"no", "1", "2", "4", "8", "16"}) {
        quality->addAction(pCore->commands().action(QStringLiteral("scale_%1_preview").arg(QLatin1String(scale))));
    }
    m_playMenu->addAction(playZone);
    m_playMenu->addAction(playZoneFromCursor);
    m_playMenu->addAction(loopZone);
    if (loopClip) {
        m_loopClipAction = loopClip;
        m_playMenu->addAction(loopClip);
    }

    if (m_id == Wunjo::ClipMonitor) {
        auto *extractZone = new QAction(QIcon::fromTheme(QStringLiteral("document-new")), i18n("Extract Zone"), this);
        connect(extractZone, &QAction::triggered, this, &Monitor::slotExtractCurrentZone);
        // Ensure the action can have a shortcut
        pCore->commands().add(QStringLiteral("extract_zone"), extractZone, {}, QStringLiteral("monitor"));
        m_configMenu->addAction(extractZone);
        m_contextMenu->addAction(extractZone);

        auto *createZoneMarker = new QAction(QIcon::fromTheme(QStringLiteral("bookmark-new")), i18n("Create Marker from Zone"), this);
        connect(createZoneMarker, &QAction::triggered, this, &Monitor::slotCreateRangeMarkerFromZone);
        m_configMenu->addAction(createZoneMarker);
        m_contextMenu->addAction(createZoneMarker);

        auto *createZoneMarkerQuick = new QAction(QIcon::fromTheme(QStringLiteral("bookmark-new")), i18n("Create Marker from Zone Quickly"), this);
        connect(createZoneMarkerQuick, &QAction::triggered, this, &Monitor::slotCreateRangeMarkerFromZoneQuick);
        m_configMenu->addAction(createZoneMarkerQuick);
        m_contextMenu->addAction(createZoneMarkerQuick);

        m_contextMenu->addAction(m_monitorManager->getAction(QStringLiteral("insert_project_tree")));
    }
    m_contextMenu->addAction(m_monitorManager->getAction(QStringLiteral("extract_frame")));
    m_contextMenu->addAction(m_monitorManager->getAction(QStringLiteral("extract_frame_to_project")));
    m_contextMenu->addAction(m_monitorManager->getAction(QStringLiteral("extract_frame_to_clipboard")));
    m_contextMenu->addAction(m_monitorManager->getAction(QStringLiteral("add_project_note")));

    m_contextMenu->addAction(m_markIn);
    m_contextMenu->addAction(m_markOut);
    QAction *setThumbFrame =
        m_contextMenu->addAction(QIcon::fromTheme(QStringLiteral("document-new")), i18n("Set current image as thumbnail"));
    connect(setThumbFrame, &QAction::triggered, this, &Monitor::slotSetThumbFrame);
    m_configMenu->addAction(setThumbFrame);
    if (m_id == Wunjo::ProjectMonitor) {
        m_contextMenu->addAction(m_monitorManager->getAction(QStringLiteral("monitor_multitrack")));

        auto *createZoneMarker = new QAction(QIcon::fromTheme(QStringLiteral("bookmark-new")), i18n("Create Marker from Zone..."), this);
        connect(createZoneMarker, &QAction::triggered, this, &Monitor::slotCreateRangeMarkerFromZone);
        m_configMenu->addAction(createZoneMarker);
        m_contextMenu->addAction(createZoneMarker);

        auto *createZoneMarkerQuick = new QAction(QIcon::fromTheme(QStringLiteral("bookmark-new")), i18n("Create Marker from Zone Quickly"), this);
        connect(createZoneMarkerQuick, &QAction::triggered, this, &Monitor::slotCreateRangeMarkerFromZoneQuick);
        m_configMenu->addAction(createZoneMarkerQuick);
        m_contextMenu->addAction(createZoneMarkerQuick);
    } else if (m_id == Wunjo::ClipMonitor) {
        // TODO: remove icon check ones we require KF > 6.1
        QString waveformIconName = QIcon::hasThemeIcon(QStringLiteral("waveform")) ? QStringLiteral("waveform") : QStringLiteral("wunjo-show-audiothumb");
        QAction *alwaysShowAudio = new QAction(QIcon::fromTheme(waveformIconName), i18n("Always show audio thumbnails"), this);
        alwaysShowAudio->setCheckable(true);
        connect(alwaysShowAudio, &QAction::triggered, this, &WunjoSettings::setAlwaysShowMonitorAudio);
        alwaysShowAudio->setChecked(WunjoSettings::alwaysShowMonitorAudio());
        m_contextMenu->addAction(alwaysShowAudio);
        m_configMenu->addAction(alwaysShowAudio);
    }

    if (overlayMenu) {
        m_contextMenu->addMenu(overlayMenu);
    }

    m_configMenu->addAction(m_monitorManager->getAction("mlt_scrub"));

    QAction *switchAudioMonitor = new QAction(i18n("Show Audio Levels"), this);
    connect(switchAudioMonitor, &QAction::triggered, this, &Monitor::slotSwitchAudioMonitor);
    m_configMenu->addAction(switchAudioMonitor);
    switchAudioMonitor->setCheckable(true);
    switchAudioMonitor->setChecked((WunjoSettings::monitoraudio() & m_id) != 0);

    if (m_id == Wunjo::ClipMonitor) {
        QAction *recordTimecode = new QAction(i18n("Show Source Timecode"), this);
        recordTimecode->setCheckable(true);
        connect(recordTimecode, &QAction::triggered, this, &Monitor::slotSwitchRecTimecode);
        recordTimecode->setChecked(WunjoSettings::rectimecode());
        m_configMenu->addAction(recordTimecode);
    }

}

void Monitor::slotGoToMarker(QAction *action)
{
    int pos = action->data().toInt();
    slotSeek(pos);
}

void Monitor::slotForceSize(QAction *a)
{
    int resizeType = a->data().toInt();
    int profileWidth = 320;
    int profileHeight = 200;
    if (resizeType > 0) {
        // calculate size
        QRect r = QApplication::primaryScreen()->geometry();
        profileHeight = m_glMonitor->profileSize().height() * resizeType / 100;
        profileWidth = int(pCore->getCurrentProfile()->dar() * profileHeight);
        if (profileWidth > r.width() * 0.8 || profileHeight > r.height() * 0.7) {
            // reset action to free resize
            const QList<QAction *> list = m_forceSize->actions();
            for (QAction *ac : list) {
                if (ac->data().toInt() == m_forceSizeFactor) {
                    m_forceSize->setCurrentAction(ac);
                    break;
                }
            }
            warningMessage(i18n("Your screen resolution is not sufficient for this action"));
            return;
        }
    }
    m_workspace->rootObject()->setProperty("fixedSize", resizeType > 0);
    switch (resizeType) {
    case 100:
    case 50:
        // resize full size
        m_glMonitor->setFixedImageSize(QSize(profileWidth, profileHeight));
        profileHeight += m_glMonitor->m_displayRulerHeight;
        profileHeight += qCeil(m_controls->rootObject()->height());
        setWorkspaceMinimum(QSize(profileWidth, profileHeight));
        break;
    default:
        // Free resize
        m_glMonitor->setFixedImageSize(QSize());
        setWorkspaceMinimum(QSize(profileWidth, profileHeight + qCeil(m_controls->rootObject()->height()) + m_glMonitor->getControllerProxy()->rulerHeight()));
        break;
    }
    m_forceSizeFactor = resizeType;
}

void Monitor::setWorkspaceMinimum(const QSize &size)
{
    if (auto *dock = EditorWorkspace::dock(m_workspace)) {
        dock->setMinimumSize(size);
    }
}

void Monitor::buildBackgroundedProducer(int pos)
{
    if (m_controller == nullptr) {
        return;
    }
    auto producer = m_controller->sequenceProducer(m_activeSequence);
    int maxDuration = 0;
    if (m_controller->clipType() == ClipType::Timeline) {
        maxDuration = producer->get_playtime() - 2;
    } else {
        maxDuration = int(m_controller->sequenceFrameDuration(m_activeSequence) - 1);
    }
    m_toolbar->setMaximum(maxDuration);
    m_toolbar->setOption("duration", qMax(0, maxDuration + 1));
    if (auto *root = m_glMonitor->rootObject()) {
        root->setProperty("sourceSize", m_controller->hasVideo() ? m_controller->frameSize() : QSize());
    }
    m_glMonitor->setRulerInfo(maxDuration, m_controller->getFilteredMarkerModel());
    QPoint oldZone = m_glMonitor->getControllerProxy()->zone();
    if (oldZone.y() > maxDuration + 1) {
        m_glMonitor->getControllerProxy()->setZone(oldZone.x(), maxDuration + 1, true);
        Q_EMIT zoneDurationChanged();
    }
    if (!m_openMutex.tryLock()) {
        return;
    }
    if (WunjoSettings::monitor_background() == "black" || m_controller->clipType() == ClipType::Audio) {
        // No compositing required
        m_glMonitor->setProducer(producer, isActive(), pos);
    } else {
        // Add background compositing
        Mlt::Tractor trac(pCore->getProjectProfile());
        // Pass the clipId that is used to check identity in some places
        trac.set("wunjo:id", m_controller->clipId().toLatin1().constData());
        QString color = QStringLiteral("color:%1").arg(WunjoSettings::monitor_background());
        std::shared_ptr<Mlt::Producer> bg(new Mlt::Producer(pCore->getProjectProfile(), color.toUtf8().constData()));
        bg->set("length", maxDuration + 1);
        bg->set("out", maxDuration);
        bg->set("mlt_image_format", "rgba");
        trac.set_track(*bg.get(), 0);
        trac.set_track(*producer.get(), 1);
        QString composite = TransitionsRepository::get()->getCompositingTransition();
        std::unique_ptr<Mlt::Transition> transition = TransitionsRepository::get()->getTransition(composite);
        transition->set("always_active", 1);
        transition->set_tracks(0, 1);
        trac.plant_transition(*transition.get(), 0, 1);
        m_glMonitor->setProducer(std::make_shared<Mlt::Producer>(trac), isActive(), pos);
    }
    m_openMutex.unlock();
}

void Monitor::updateMarkers()
{
    if (m_markerMenu) {
        // Fill guide menu
        m_markerMenu->clear();
        std::shared_ptr<MarkerListModel> model;
        if (m_id == Wunjo::ClipMonitor && m_controller) {
            model = m_controller->getMarkerModel();
        } else if (m_id == Wunjo::ProjectMonitor && pCore->currentDoc()) {
            model = pCore->currentDoc()->getGuideModel(pCore->currentTimelineId());
        }
        if (model) {
            QList<CommentedTime> markersList = model->getAllMarkers();
            for (const CommentedTime &mkr : std::as_const(markersList)) {
                QString label = pCore->timecode().getTimecode(mkr.time()) + QLatin1Char(' ') + mkr.comment();
                QAction *a = new QAction(label, m_markerMenu);
                a->setData(mkr.time().frames(pCore->getCurrentFps()));
                m_markerMenu->addAction(a);
            }
        }
        m_markerMenu->setEnabled(!m_markerMenu->isEmpty());
    }
}

void Monitor::updateDocumentUuid()
{
    m_glMonitor->rootObject()->setProperty("documentId", pCore->currentDoc()->uuid());
}

void Monitor::slotSeekToPreviousSnap()
{
    if (m_controller) {
        m_glMonitor->getControllerProxy()->setPosition(getSnapForPos(true).frames(pCore->getCurrentFps()));
    }
}

void Monitor::slotSeekToNextSnap()
{
    if (m_controller) {
        m_glMonitor->getControllerProxy()->setPosition(getSnapForPos(false).frames(pCore->getCurrentFps()));
    }
}

int Monitor::position()
{
    return m_glMonitor->getControllerProxy()->getPosition();
}

QImage Monitor::projectFrame(const QUuid &sequence)
{
    if (m_id != Wunjo::ProjectMonitor || sequence.isNull() || m_displayedUuid != sequence || maskMode() != MaskModeType::MaskNone) {
        return {};
    }
    // Use the frame already on screen, without the QML controls or a producer seek.
    return m_glMonitor->image();
}

GenTime Monitor::getSnapForPos(bool previous)
{
    int frame = previous ? m_snaps->getPreviousPoint(m_glMonitor->getCurrentPos()) : m_snaps->getNextPoint(m_glMonitor->getCurrentPos());
    return {frame, pCore->getCurrentFps()};
}

void Monitor::slotLoadClipZone(const QPoint &zone)
{
    m_glMonitor->getControllerProxy()->setZone(zone.x(), zone.y(), false);
    Q_EMIT zoneDurationChanged();
    checkOverlay();
}

void Monitor::slotSetZoneStart()
{
    if (m_qmlManager->sceneType() == SceneType::MonitorSceneAutoMask) {
        // Don't allow changing in/out when in mask mode
        pCore->displayMessage(i18n("Cannot change zone when creating a mask"), InformationMessage);
        return;
    }
    QPoint oldZone = m_glMonitor->getControllerProxy()->zone();
    int currentIn = m_glMonitor->getCurrentPos();
    int updatedZoneOut = -1;
    if (currentIn > oldZone.y()) {
        updatedZoneOut = qMin(m_glMonitor->duration() - 1, currentIn + (oldZone.y() - oldZone.x()));
    }

    Fun undo_zone = [this, oldZone, updatedZoneOut]() {
        m_glMonitor->getControllerProxy()->setZoneIn(oldZone.x());
        if (updatedZoneOut > -1) {
            m_glMonitor->getControllerProxy()->setZoneOut(oldZone.y());
        }
        Q_EMIT zoneDurationChanged();
        checkOverlay();
        return true;
    };
    Fun redo_zone = [this, currentIn, updatedZoneOut]() {
        if (updatedZoneOut > -1) {
            m_glMonitor->getControllerProxy()->setZoneOut(updatedZoneOut);
        }
        m_glMonitor->getControllerProxy()->setZoneIn(currentIn);
        Q_EMIT zoneDurationChanged();
        checkOverlay();
        return true;
    };
    redo_zone();
    pCore->pushUndo(undo_zone, redo_zone, i18n("Set Zone"));
}

void Monitor::slotSetZoneEnd()
{
    if (m_qmlManager->sceneType() == SceneType::MonitorSceneAutoMask) {
        // Don't allow changing in/out when in mask mode
        pCore->displayMessage(i18n("Cannot change zone when creating a mask"), InformationMessage);
        return;
    }
    QPoint oldZone = m_glMonitor->getControllerProxy()->zone();
    int currentOut = m_glMonitor->getCurrentPos() + 1;
    int updatedZoneIn = -1;
    if (currentOut < oldZone.x()) {
        updatedZoneIn = qMax(0, currentOut - (oldZone.y() - oldZone.x()));
    }
    Fun undo_zone = [this, oldZone, updatedZoneIn]() {
        m_glMonitor->getControllerProxy()->setZoneOut(oldZone.y());
        if (updatedZoneIn > -1) {
            m_glMonitor->getControllerProxy()->setZoneIn(oldZone.x());
        }
        Q_EMIT zoneDurationChanged();
        checkOverlay();
        return true;
    };

    Fun redo_zone = [this, currentOut, updatedZoneIn]() {
        if (updatedZoneIn > -1) {
            m_glMonitor->getControllerProxy()->setZoneIn(updatedZoneIn);
        }
        m_glMonitor->getControllerProxy()->setZoneOut(currentOut);
        Q_EMIT zoneDurationChanged();
        checkOverlay();
        return true;
    };
    redo_zone();
    pCore->pushUndo(undo_zone, redo_zone, i18n("Set Zone"));
}

void Monitor::slotSetZone(const QPoint zone)
{
    if (m_qmlManager->sceneType() == SceneType::MonitorSceneAutoMask) {
        // Don't allow changing in/out when in mask mode
        pCore->displayMessage(i18n("Cannot change zone when creating a mask"), InformationMessage);
        return;
    }
    m_glMonitor->getControllerProxy()->setZone(zone.x(), zone.y(), true);
}

void Monitor::slotShowMenu(const QPoint pos)
{
    slotActivateMonitor();
    if (m_contextMenu) {
        updateMarkers();
        QuickMenu::popup(m_contextMenu, m_glMonitor->isTopLevel() ? m_glMonitor->contentItem() : m_workspace->rootObject(), pos);
    }
}

void Monitor::adjustScrollBars(float horizontal, float vertical)
{
    QMetaObject::invokeMethod(m_workspace->rootObject(), "changeZoom", Q_ARG(double, double(m_glMonitor->zoom())),
                              Q_ARG(double, double(horizontal)), Q_ARG(double, double(vertical)));
}

void Monitor::setZoom(float zoomRatio)
{
    Q_UNUSED(zoomRatio)
    QMetaObject::invokeMethod(m_workspace->rootObject(), "setZoom", Q_ARG(double, double(m_glMonitor->zoom())));
}

bool Monitor::monitorIsFullScreen(bool considerMirror) const
{
    return (m_glMonitor->visibility() == QWindow::FullScreen) || (considerMirror && m_monitorMirror);
}

const QScreen *Monitor::getScreenForFullscreen(bool *multipleScreens)
{
    const QList<QScreen *> screens = qApp->screens();
    if (screens.count() == 1) {
        *multipleScreens = false;
        return screens.constFirst();
    }
    *multipleScreens = true;
    QString requestedMonitor = WunjoSettings::fullscreen_monitor();
    if (m_id == Wunjo::ProjectMonitor) {
        if (!WunjoSettings::project_monitor_fullscreen().isEmpty()) {
            requestedMonitor = WunjoSettings::project_monitor_fullscreen();
        }
    } else {
        if (!WunjoSettings::clip_monitor_fullscreen().isEmpty()) {
            requestedMonitor = WunjoSettings::clip_monitor_fullscreen();
        }
    }
    int ix = -1;
    if (!requestedMonitor.isEmpty()) {
        // If the platform does not provide screen serial number, use indexes
        for (auto screen : screens) {
            ix++;
            QString screenId = QStringLiteral("%1:%2").arg(QString::number(ix), screen->serialNumber());
            bool match = requestedMonitor == screenId;
            // Check if monitor's index changed
            if (!match && !screen->serialNumber().isEmpty()) {
                match = requestedMonitor.section(QLatin1Char(':'), 1) == screen->serialNumber();
            }
            if (match) {
                if (m_id == Wunjo::ProjectMonitor) {
                    WunjoSettings::setProject_monitor_fullscreen(screenId);
                } else {
                    WunjoSettings::setClip_monitor_fullscreen(screenId);
                }
                return screen;
            }
        }
    }

    ix = 0;
    for (auto screen : screens) {
        // Autodetect second monitor
        QRect screenRect = screen->geometry();
        if (screenRect.contains(pCore->window()->editorWindow()->geometry().center())) {
            // This is our current monitor, but we have at least 2 and want to find a different one
            ix++;
            continue;
        }
        QString screenId = QStringLiteral("%1:%2").arg(QString::number(ix), screen->serialNumber());
        if (screens.count() > 2) {
            // We have 3 monitors, use each
            if (m_id == Wunjo::ProjectMonitor) {
                if (WunjoSettings::clip_monitor_fullscreen().isEmpty()) {
                    WunjoSettings::setProject_monitor_fullscreen(screenId);
                } else {
                    if (WunjoSettings::clip_monitor_fullscreen() == screenId) {
                        continue;
                    }
                }
            } else {
                if (WunjoSettings::project_monitor_fullscreen().isEmpty()) {
                    WunjoSettings::setClip_monitor_fullscreen(screenId);
                } else {
                    if (WunjoSettings::project_monitor_fullscreen() == screenId) {
                        continue;
                    }
                }
            }
        } else {
            // Move monitor widget to the second screen (one screen for Wunjo, the other one for the Monitor widget)
            if (m_id == Wunjo::ProjectMonitor) {
                WunjoSettings::setProject_monitor_fullscreen(screenId);
            } else {
                WunjoSettings::setClip_monitor_fullscreen(screenId);
            }
        }
        return screen;
    }
    *multipleScreens = false;
    return screens.constFirst();
}

void Monitor::destroyFullscreenMirror()
{
    delete m_monitorMirror;
    m_monitorMirror = nullptr;
}

void Monitor::createFullscreenMirror()
{
    if (m_monitorMirror) {
        return;
    }
    bool multipleScreens = false;
    const QScreen *screen = getScreenForFullscreen(&multipleScreens);
    if (!multipleScreens || !screen) {
        return;
    }
    m_monitorMirror = createVideoView(m_id);
    m_monitorMirror->setGeometry(screen->geometry());
    m_monitorMirror->refreshZoom = true;
    m_monitorMirror->resetAspect();
    m_monitorMirror->switchRuler(false);
    m_monitorMirror->enableMouseTimer(true);
    connect(m_monitorMirror, &VideoWidget::switchFullScreen, this, &Monitor::slotSwitchFullScreen);
    connect(m_monitorMirror, &VideoWidget::monitorPlay, m_playAction, &QAction::trigger);
    connect(this, &Monitor::profileUpdated, m_monitorMirror, &VideoWidget::resetAspect, Qt::QueuedConnection);
    connect(m_monitorMirror, &VideoWidget::passKeyEvent, this, &Monitor::passKeyPress);
    connect(m_glMonitor, &VideoWidget::frameDisplayed, m_monitorMirror, &VideoWidget::onFrameDisplayed, Qt::QueuedConnection);
    m_monitorMirror->showFullScreen();
    m_glMonitor->requestRefresh();
}

void Monitor::slotSwitchFullScreen(bool minimizeOnly)
{
    m_glMonitor->refreshZoom = true;
    if (!monitorIsFullScreen() && !minimizeOnly) {
        // Make monitor fullscreen
        bool multipleScreen = false;
        const QScreen *screen = getScreenForFullscreen(&multipleScreen);
        if (WunjoSettings::mirrorMonitorOnFullscreen() && multipleScreen) {
            createFullscreenMirror();
        } else {
            m_workspace->rootObject()->setProperty("fullscreen", true);
            m_glMonitor->setGeometry(screen->geometry());
            m_glMonitor->showFullScreen();
            m_glMonitor->enableMouseTimer(true);
        }
        fixFocus();
    } else {
        // Restore normal size
        if ((m_glMonitor->visibility() == QWindow::FullScreen)) {
            m_glMonitor->hide();
            m_glMonitor->setWindowState(Qt::WindowNoState);
            m_glMonitor->enableMouseTimer(false);
            m_workspace->rootObject()->setProperty("fullscreen", false);
        }
        destroyFullscreenMirror();
        if (m_id == Wunjo::ProjectMonitor) {
            WunjoSettings::setProject_monitor_fullscreen(QString());
        } else {
            WunjoSettings::setClip_monitor_fullscreen(QString());
        }
        fixFocus();
    }
}

void Monitor::fixFocus()
{
    if (m_glMonitor->visibility() == QWindow::FullScreen) {
        m_glMonitor->requestActivate();
    } else {
        m_workspace->focusPanel();
    }
}

void Monitor::slotStartDrag()
{
    if (m_id == Wunjo::ProjectMonitor || m_controller == nullptr || !m_activeSequence.isNull()) {
        // dragging is only allowed for clip monitor
        return;
    }
    auto *drag = new QDrag(this);
    auto *mimeData = new QMimeData;
    const QString dragType = m_glMonitor->getControllerProxy()->dragType();
    QByteArray prodData = dragType.toLatin1();
    QPoint p = m_glMonitor->getControllerProxy()->zone();
    if (p.x() == -1 || p.y() == -1) {
        prodData = m_controller->AbstractProjectItem::clipId().toUtf8();
    } else {
        QStringList list;
        list.append(m_controller->AbstractProjectItem::clipId());
        list.append(QString::number(p.x()));
        list.append(QString::number(p.y() - 1));
        prodData.append(list.join(QLatin1Char('/')).toUtf8());
    }
    mimeData->setData(QStringLiteral("text/producerslist"), prodData);
    mimeData->setData(QStringLiteral("text/dragid"), QUuid::createUuid().toByteArray());
    drag->setMimeData(mimeData);
    if (dragType.isEmpty()) {
        int size = QApplication::style()->pixelMetric(QStyle::PM_SmallIconSize) * 4;
        drag->setPixmap(m_controller->thumbnail(size, size));
    } else {
        if (dragType == QLatin1String("A")) {
            drag->setPixmap(QIcon::fromTheme("audio-volume-medium").pixmap(32, 32));
        } else {
            drag->setPixmap(QIcon::fromTheme("wunjo-show-video").pixmap(32, 32));
        }
    }
    drag->exec(Qt::CopyAction);
    Q_EMIT pCore->processDragEnd();
}

void Monitor::slotMouseSeek(int eventDelta, uint modifiers)
{
    if ((modifiers & Qt::ControlModifier) != 0u) {
        // Ctrl wheel zooms monitor
        if (eventDelta == 0) {
            return;
        }
        m_glMonitor->slotZoom(eventDelta > 0);
        return;
    } else if ((modifiers & Qt::ShiftModifier) != 0u) {
        // Shift wheel seeks one second
        int delta = qRound(pCore->getCurrentFps());
        if (eventDelta > 0) {
            delta = -delta;
        }
        delta = qBound(0, m_glMonitor->getCurrentPos() + delta, m_glMonitor->duration() - 1);
        m_glMonitor->getControllerProxy()->setPosition(delta);
    } else if ((modifiers & Qt::AltModifier) != 0u) {
        if (eventDelta >= 0) {
            Q_EMIT seekToPreviousSnap();
        } else {
            Q_EMIT seekToNextSnap();
        }
    } else {
        if (eventDelta >= 0) {
            slotRewindOneFrame();
        } else {
            slotForwardOneFrame();
        }
    }
}

void Monitor::slotSetThumbFrame()
{
    pCore->setDocumentModified();
    if (m_controller == nullptr) {
        // This is a sequence thumbnail
        pCore->bin()->setSequenceThumbnail(pCore->currentTimelineId(), m_glMonitor->getCurrentPos());
        return;
    }
    m_controller->setThumbFrame(m_glMonitor->getCurrentPos());
}

void Monitor::slotExtractCurrentZone()
{
    if (m_controller == nullptr) {
        return;
    }
    CutTask::start(ObjectId(WunjoObjectType::BinClip, m_controller->clipId().toInt(), QUuid()), getZoneStart(), getZoneEnd(), this);
}

std::shared_ptr<ProjectClip> Monitor::currentController() const
{
    return m_controller;
}

void Monitor::slotExtractCurrentFrame(QString frameName, bool addToProject, bool toClipboard)
{
    if (m_playAction->isActive()) {
        // Pause playing
        switchPlay(false);
    }
    if (toClipboard) {
        // Disable preview scaling if any
        int previewScale = WunjoSettings::previewScaling();
        if (previewScale > 0) {
            WunjoSettings::setPreviewScaling(0);
            m_glMonitor->updateScaling();
        }
        QStringList proxiedClips;
        QMap<QString, QString> existingProxies;
        if (m_id == Wunjo::ProjectMonitor) {
            // Check if we have proxied clips at position
            proxiedClips = pCore->window()->getCurrentTimeline()->model()->getProxiesAt(m_glMonitor->getCurrentPos());
            // Temporarily disable proxy on those clips
            if (!proxiedClips.isEmpty()) {
                existingProxies = pCore->currentDoc()->proxyClipsById(proxiedClips, false);
            }
        }
        disconnect(m_glMonitor, &VideoWidget::analyseFrame, this, &Monitor::frameUpdated);
        bool analysisStatus = m_glMonitor->sendFrameForAnalysis;
        m_glMonitor->sendFrameForAnalysis = true;
        if (m_captureConnection) {
            QObject::disconnect(m_captureConnection);
        }
        m_captureConnection =
            connect(m_glMonitor, &VideoWidget::analyseFrame, this, [this, proxiedClips, existingProxies, analysisStatus, previewScale](const QImage &img) {
                m_glMonitor->sendFrameForAnalysis = analysisStatus;
                m_glMonitor->releaseAnalyse();
                if (pCore->getCurrentSar() != 1.) {
                    QImage scaled = img.scaled(pCore->getCurrentFrameDisplaySize());
                    QApplication::clipboard()->setImage(scaled);
                } else {
                    QApplication::clipboard()->setImage(img);
                }
                if (previewScale > 0) {
                    WunjoSettings::setPreviewScaling(previewScale);
                    m_glMonitor->updateScaling();
                }
                // Re-enable proxy on those clips
                if (!proxiedClips.isEmpty()) {
                    pCore->currentDoc()->proxyClipsById(proxiedClips, true, existingProxies);
                }
                QObject::disconnect(m_captureConnection);
                connect(m_glMonitor, &VideoWidget::analyseFrame, this, &Monitor::frameUpdated);
            });
        if (proxiedClips.isEmpty()) {
            // If there is a proxy, replacing it in timeline will trigger the monitor once replaced
            refreshMonitor();
        }
        return;
    }
    if (QFileInfo(frameName).fileName().isEmpty()) {
        // convenience: when extracting an image to be added to the project,
        // suggest a suitable image file name. In the project monitor, this
        // suggestion bases on the project file name; in the clip monitor,
        // the suggestion bases on the clip file name currently shown.
        // Finally, the frame number is added to this suggestion, prefixed
        // with "-f", so we get something like clip-f#.png.
        QString suggestedImageName =
            QFileInfo(currentController() ? currentController()->clipName()
                                          : pCore->currentDoc()->url().isValid() ? pCore->currentDoc()->url().fileName() : i18n("untitled"))
                .completeBaseName() +
            QStringLiteral("-f") + QString::number(m_glMonitor->getCurrentPos()).rightJustified(6, QLatin1Char('0')) + QStringLiteral(".png");
        frameName = QFileInfo(frameName, suggestedImageName).fileName();
    }

    QString framesFolder = KRecentDirs::dir(QStringLiteral(":WunjoFramesFolder"));
    framesFolder = pCore->currentDoc()->extractFrameFolder(framesFolder);
    if (framesFolder.isEmpty()) {
        framesFolder = QStandardPaths::writableLocation(QStandardPaths::PicturesLocation);
    }
    const bool showSource = m_id == Wunjo::ClipMonitor && m_controller && m_controller->clipType() != ClipType::Text
        && m_controller->getFrameSize() != pCore->getCurrentFrameSize();
    const auto title = addToProject ? i18nc("@title:window", "Save Image to Project") : i18nc("@title:window", "Save Image");
    MediaPicker picker({{QStringLiteral("title"), title}, {QStringLiteral("folder"), framesFolder}, {QStringLiteral("name"), frameName}, {QStringLiteral("extensions"), QStringList{QStringLiteral("png")}},
                        {QStringLiteral("filters"), QStringList{i18n("PNG Image (*.png)")}}, {QStringLiteral("saving"), true},
                        {QStringLiteral("showSource"), showSource}, {QStringLiteral("source"), WunjoSettings::exportframe_usingsourceres()}});
    if (picker.run(m_workspace->ownerWindow())) {
        const QString selectedFile = picker.result()->value(QStringLiteral("path")).toString();
        const bool useSourceResolution = showSource && picker.result()->value(QStringLiteral("source")).toBool();
        if (!selectedFile.isEmpty()) {
            if (showSource) {
                WunjoSettings::setExportframe_usingsourceres(useSourceResolution);
            }
            KRecentDirs::add(QStringLiteral(":WunjoFramesFolder"), QUrl::fromLocalFile(selectedFile).adjusted(QUrl::RemoveFilename).toLocalFile());
            // check if we are using a proxy
            if ((m_controller != nullptr) && !m_controller->getProducerProperty(QStringLiteral("wunjo:proxy")).isEmpty() &&
                m_controller->getProducerProperty(QStringLiteral("wunjo:proxy")) != QLatin1String("-")) {
                // Clip monitor, using proxy. Use original clip url to get frame
                QTemporaryFile src(QDir::temp().absoluteFilePath(QStringLiteral("XXXXXX.mlt")));
                if (src.open()) {
                    src.setAutoRemove(false);
                    m_controller->cloneProducerToFile(src.fileName());
                    const QStringList pathInfo = {src.fileName(), selectedFile, pCore->bin()->getCurrentFolder()};
                    (void)QtConcurrent::run(&MonitorProxy::extractFrameToFile, m_glMonitor->getControllerProxy(), m_glMonitor->getCurrentPos(), pathInfo,
                                            addToProject, useSourceResolution);
                } else {
                    // TODO: warn user, cannot open tmp file
                    qDebug() << "Could not create temporary file";
                }
                return;
            } else {
                if (m_id == Wunjo::ProjectMonitor) {
                    // Disable monitor preview scaling if any
                    int previewScale = WunjoSettings::previewScaling();
                    if (previewScale > 0) {
                        WunjoSettings::setPreviewScaling(0);
                        m_glMonitor->updateScaling();
                    }
                    // Check if we have proxied clips at position
                    QStringList proxiedClips = pCore->window()->getCurrentTimeline()->model()->getProxiesAt(m_glMonitor->getCurrentPos());
                    // Temporarily disable proxy on those clips
                    QMap<QString, QString> existingProxies;
                    if (!proxiedClips.isEmpty()) {
                        existingProxies = pCore->currentDoc()->proxyClipsById(proxiedClips, false);
                    }
                    disconnect(m_glMonitor, &VideoWidget::analyseFrame, this, &Monitor::frameUpdated);
                    bool analysisStatus = m_glMonitor->sendFrameForAnalysis;
                    m_glMonitor->sendFrameForAnalysis = true;
                    if (m_captureConnection) {
                        QObject::disconnect(m_captureConnection);
                    }
                    m_captureConnection =
                        connect(m_glMonitor, &VideoWidget::analyseFrame, this,
                                [this, proxiedClips, selectedFile, existingProxies, addToProject, analysisStatus, previewScale](const QImage &img) {
                                    m_glMonitor->sendFrameForAnalysis = analysisStatus;
                                    m_glMonitor->releaseAnalyse();
                                    if (pCore->getCurrentSar() != 1.) {
                                        QImage scaled = img.scaled(pCore->getCurrentFrameDisplaySize());
                                        scaled.save(selectedFile);
                                    } else {
                                        img.save(selectedFile);
                                    }
                                    if (previewScale > 0) {
                                        WunjoSettings::setPreviewScaling(previewScale);
                                        m_glMonitor->updateScaling();
                                    }
                                    // Re-enable proxy on those clips
                                    if (!proxiedClips.isEmpty()) {
                                        pCore->currentDoc()->proxyClipsById(proxiedClips, true, existingProxies);
                                    }
                                    QObject::disconnect(m_captureConnection);
                                    connect(m_glMonitor, &VideoWidget::analyseFrame, this, &Monitor::frameUpdated);
                                    KRecentDirs::add(QStringLiteral(":WunjoFramesFolder"),
                                                     QUrl::fromLocalFile(selectedFile).adjusted(QUrl::RemoveFilename).toLocalFile());
                                    if (addToProject) {
                                        QString folderInfo = pCore->bin()->getCurrentFolder();
                                        QMetaObject::invokeMethod(pCore->bin(), "droppedUrls", Qt::QueuedConnection,
                                                                  Q_ARG(QList<QUrl>, {QUrl::fromLocalFile(selectedFile)}), Q_ARG(QString, folderInfo));
                                    }
                                });
                    if (proxiedClips.isEmpty()) {
                        // If there is a proxy, replacing it in timeline will trigger the monitor once replaced
                        refreshMonitor();
                    }
                    return;
                } else {
                    QStringList pathInfo;
                    if (useSourceResolution) {
                        // Create a producer with the original clip
                        QTemporaryFile src(QDir::temp().absoluteFilePath(QStringLiteral("XXXXXX.mlt")));
                        if (src.open()) {
                            src.setAutoRemove(false);
                            m_controller->cloneProducerToFile(src.fileName());
                            pathInfo = QStringList({src.fileName(), selectedFile, pCore->bin()->getCurrentFolder()});
                        }
                    } else {
                        pathInfo = QStringList({QString(), selectedFile, pCore->bin()->getCurrentFolder()});
                    }
                    (void)QtConcurrent::run(&MonitorProxy::extractFrameToFile, m_glMonitor->getControllerProxy(), m_glMonitor->getCurrentPos(), pathInfo,
                                            addToProject, useSourceResolution);
                }
            }
        }
    }
}

void Monitor::setTimePos(const QString &pos)
{
    slotSeek(pCore->timecode().getFrameCount(pos));
}

void Monitor::slotSeek()
{
    slotSeek(m_toolbar->frame());
}

void Monitor::slotSeek(int pos)
{
    if (!slotActivateMonitor()) {
        return;
    }
    m_glMonitor->getControllerProxy()->setPosition(pos);
    Q_EMIT m_monitorManager->cleanMixer();
}

void Monitor::checkOverlay(int pos)
{
    if (m_qmlManager->sceneType() != SceneType::MonitorSceneDefault) {
        // we are not in main view, ignore
        return;
    }
    QString overlayText;
    QColor color;
    if (pos == -1) {
        pos = m_toolbar->frame();
    }

    if (m_markerModel) {
        int mid = m_markerModel->markerIdAtFrame(pos);
        if (mid > -1) {
            CommentedTime marker = m_markerModel->markerById(mid);
            overlayText = marker.comment();
            color = pCore->markerTypes.value(marker.markerType()).color;
        }
    }
    m_glMonitor->getControllerProxy()->setMarker(overlayText, color);
}

int Monitor::getZoneStart()
{
    return m_glMonitor->getControllerProxy()->zoneIn();
}

int Monitor::getZoneEnd()
{
    return m_glMonitor->getControllerProxy()->zoneOut();
}

void Monitor::slotZoneStart()
{
    if (!slotActivateMonitor()) {
        return;
    }
    m_glMonitor->getControllerProxy()->setPosition(m_glMonitor->getControllerProxy()->zoneIn());
}

void Monitor::slotZoneEnd()
{
    if (!slotActivateMonitor()) {
        return;
    }
    m_glMonitor->getControllerProxy()->setPosition(m_glMonitor->getControllerProxy()->zoneOut());
}

void Monitor::slotRewind(double speed)
{
    if (!slotActivateMonitor() || m_trimmingbar->rootObject()->isVisible()) {
        return;
    }
    if (qFuzzyIsNull(speed)) {
        double currentspeed = m_glMonitor->playSpeed();
        if (currentspeed > -1) {
            m_glMonitor->purgeCache();
            speed = -1;
            m_speedIndex = 0;
        } else {
            m_speedIndex++;
            if (m_speedIndex > 5) {
                m_speedIndex = 0;
            }
            speed = -MonitorManager::speedArray[m_speedIndex];
        }
    }
    updatePlayAction(true);
    m_glMonitor->switchPlay(true, speed);
}

void Monitor::slotForward(double speed, bool allowNormalPlay)
{
    if (!slotActivateMonitor() || m_trimmingbar->rootObject()->isVisible()) {
        return;
    }
    if (qFuzzyIsNull(speed)) {
        double currentspeed = m_glMonitor->playSpeed();
        if (currentspeed < 1) {
            m_speedIndex = 0;
            if (allowNormalPlay) {
                m_glMonitor->purgeCache();
                updatePlayAction(true);
                m_glMonitor->switchPlay(true);
                return;
            }
        } else {
            m_speedIndex++;
        }
        if (m_speedIndex > 5) {
            m_speedIndex = 0;
        }
        speed = MonitorManager::speedArray[m_speedIndex];
    }
    updatePlayAction(true);
    m_glMonitor->switchPlay(true, speed);
}

void Monitor::slotRewindOneFrame(int diff)
{
    if (!slotActivateMonitor()) {
        return;
    }
    m_glMonitor->getControllerProxy()->setPosition(qMax(0, m_glMonitor->getCurrentPos() - diff));
}

void Monitor::slotForwardOneFrame(int diff)
{
    if (!slotActivateMonitor()) {
        return;
    }
    if (m_id == Wunjo::ClipMonitor) {
        m_glMonitor->getControllerProxy()->setPosition(qMin(m_glMonitor->duration() - 1, m_glMonitor->getCurrentPos() + diff));
    } else {
        m_glMonitor->getControllerProxy()->setPosition(m_glMonitor->getCurrentPos() + diff);
    }
}

void Monitor::adjustRulerSize(int length, const std::shared_ptr<MarkerSortModel> &markerModel)
{
    if (m_controller != nullptr) {
        m_glMonitor->setRulerInfo(length);
    } else {
        m_glMonitor->setRulerInfo(length, markerModel);
    }
    m_toolbar->setMaximum(INT_MAX);
    m_toolbar->setOption("duration", qMax(0, length + 1));

    if (markerModel) {
        QAbstractItemModel *sourceModel = markerModel->sourceModel();
        if (sourceModel) {
            connect(sourceModel, SIGNAL(dataChanged(QModelIndex, QModelIndex, QVector<int>)), this, SLOT(checkOverlay()));
            connect(sourceModel, SIGNAL(rowsInserted(QModelIndex, int, int)), this, SLOT(checkOverlay()));
            connect(sourceModel, SIGNAL(rowsRemoved(QModelIndex, int, int)), this, SLOT(checkOverlay()));
        }
    } else {
        // Project simply changed length, update display
        Q_EMIT durationChanged(length);
    }
}

void Monitor::stop()
{
    updatePlayAction(false);
    m_glMonitor->pause();
}

void Monitor::mute(bool mute)
{
    // TODO: we should set the "audio_off" property to 1 to mute the consumer instead of changing volume
    m_glMonitor->setVolume(mute ? 0 : WunjoSettings::volume() / 100.0);
}

void Monitor::start()
{
    if (!monitorVisible() || !isActive()) {
        return;
    }
    m_glMonitor->startConsumer();
}

void Monitor::slotRefreshMonitor(bool visible)
{
    if (visible && monitorVisible()) {
        if (slotActivateMonitor()) {
            start();
        }
    }
}

void Monitor::forceMonitorRefresh()
{
    if (!slotTemporaryActivateMonitor()) {
        return;
    }
    m_glMonitor->refresh();
}

void Monitor::refreshMonitor(bool directUpdate, bool slowRefresh)
{
    if (!m_glMonitor->isReady() || isPlaying()) {
        return;
    }
    if (isActive()) {
        if (directUpdate) {
            m_glMonitor->refresh();
        } else {
            m_glMonitor->requestRefresh(slowRefresh);
        }
    } else if (monitorVisible()) {
        // Monitor was not active. Check if the other one is visible to re-activate it afterwards
        bool otherMonitorVisible = m_id == Wunjo::ClipMonitor ? m_monitorManager->projectMonitorVisible() : m_monitorManager->clipMonitorVisible();
        slotActivateMonitor();
        if (isActive()) {
            m_glMonitor->refresh();
            // Monitor was not active, so we activate it, refresh and activate the other monitor once done
            QObject::disconnect(m_switchConnection);
            m_switchConnection = connect(m_glMonitor, &VideoWidget::frameDisplayed, this, [this, otherMonitorVisible]() {
                m_monitorManager->activateMonitor(m_id == Wunjo::ClipMonitor ? Wunjo::ProjectMonitor : Wunjo::ClipMonitor, otherMonitorVisible);
                QObject::disconnect(m_switchConnection);
            });
        }
    }
}

bool Monitor::monitorVisible() const
{
    return (m_glMonitor->visibility() == QWindow::FullScreen) || m_workspace->isVisible() && m_glMonitor->isVisible();
}

void Monitor::refreshMonitorIfActive(bool directUpdate)
{
    if (!m_glMonitor->isReady() || !isActive()) {
        return;
    }
    if (directUpdate) {
        m_glMonitor->refresh();
    } else {
        m_glMonitor->requestRefresh();
    }
}

void Monitor::pause()
{
    if (!m_playAction->isActive() || !slotActivateMonitor()) {
        return;
    }
    switchPlay(false);
}

void Monitor::switchPlay(bool play)
{
    if (m_trimmingbar->rootObject()->isVisible()) {
        return;
    }
    m_speedIndex = 0;
    if (!play) {
        m_droppedTimer.stop();
    }
    if (!WunjoSettings::autoscroll()) {
        Q_EMIT pCore->autoScrollChanged();
    }
    if (!m_glMonitor->switchPlay(play)) {
        play = false;
    }
    m_playAction->setActive(play);
}

void Monitor::updatePlayAction(bool play)
{
    m_playAction->setActive(play);
    if (!play) {
        m_droppedTimer.stop();
    }
    if (!WunjoSettings::autoscroll()) {
        Q_EMIT pCore->autoScrollChanged();
    }
}

void Monitor::slotSwitchPlay()
{
    if (!slotActivateMonitor() || m_trimmingbar->rootObject()->isVisible()) {
        return;
    }
    if (!WunjoSettings::autoscroll()) {
        Q_EMIT pCore->autoScrollChanged();
    }
    m_speedIndex = 0;
    bool play = m_playAction->isActive();
    switch (pCore->getAudioDevice()->recordStatus()) {
    case MediaCapture::RecordRecording: {
        int recState = pCore->getAudioDevice()->recordState();
        if (recState == QMediaRecorder::RecordingState) {
            if (!play) {
                pCore->getAudioDevice()->pauseRecording();
            }
        } else if (recState == QMediaRecorder::PausedState && play) {
            pCore->getAudioDevice()->resumeRecording();
        }
        break;
    }
    case MediaCapture::RecordShowingCountDown:
        return;
    case MediaCapture::RecordMonitoring:
        // Play as normal
    default:
        break;
    }
    if (play) {
        m_startPlaybackPos = position();
    }
    if (!m_glMonitor->switchPlay(play)) {
        play = false;
        m_playAction->setActive(false);
    }
    if (!play && WunjoSettings::rewindOnStop()) {
        // Update proxy position immediately so the playhead moves before the
        // async frame from MLT arrives. Without this, positionFromConsumer()
        // in the !playing branch never emits positionChanged (it only fires
        // seekFinished when m_position already equals the arrived frame pos).
        m_glMonitor->getControllerProxy()->setCursorPosition(m_startPlaybackPos);
        m_glMonitor->requestSeek(m_startPlaybackPos, true);
    }
    bool showDropped = false;
    if (m_id == Wunjo::ClipMonitor) {
        showDropped = WunjoSettings::displayClipMonitorInfo() & Monitor::PlaybackFpsOverlay;
    } else if (m_id == Wunjo::ProjectMonitor) {
        showDropped = WunjoSettings::displayProjectMonitorInfo() & Monitor::PlaybackFpsOverlay;
    }
    if (showDropped) {
        m_glMonitor->resetDrops();
        if (play) {
            m_droppedTimer.start();
        } else {
            m_droppedTimer.stop();
        }
    } else {
        m_droppedTimer.stop();
    }
    if (m_playAction->isActive()) {
        m_preventSleepTimer.start();
    } else {
        if (!m_preventSleepTimer.isActive()) {
            updatePowerManagement();
        } else {
            m_preventSleepTimer.stop();
        }
    }
}

void Monitor::slotPlay()
{
    m_playAction->trigger();
}

bool Monitor::isPlaying() const
{
    return m_playAction->isActive();
}

void Monitor::resetPlayOrLoopZone(const QString &binId)
{
    if (activeClipId() == binId) {
        m_glMonitor->resetZoneMode();
    }
}

void Monitor::slotPlayZone(bool startFromIn)
{
    if (!slotActivateMonitor()) {
        return;
    }
    bool ok = m_glMonitor->playZone(startFromIn, false);
    if (ok) {
        updatePlayAction(true);
    }
}

void Monitor::slotLoopZone()
{
    if (!slotActivateMonitor()) {
        return;
    }
    bool ok = m_glMonitor->playZone(true, true);
    if (ok) {
        updatePlayAction(true);
    }
}

void Monitor::slotLoopClip(std::pair<int, int> inOut)
{
    if (!slotActivateMonitor()) {
        return;
    }
    bool ok = m_glMonitor->loopClip(inOut);
    if (ok) {
        updatePlayAction(true);
    }
}

void Monitor::updateClipProducer(const std::shared_ptr<Mlt::Producer> &prod)
{
    QMutexLocker lock(&m_openMutex);
    if (m_glMonitor->setProducer(prod, isActive(), -1)) {
        prod->set_speed(1.0);
    }
}

void Monitor::updateClipProducer(const QString &playlist)
{
    Q_UNUSED(playlist)
    // TODO
    // Mlt::Producer *prod = new Mlt::Producer(*m_glMonitor->profile(), playlist.toUtf8().constData());
    // m_glMonitor->setProducer(prod, isActive(), render->seekFramePosition());
    m_glMonitor->switchPlay(true);
}

bool Monitor::slotOpenClip(const std::shared_ptr<ProjectClip> &controller, int in, int out, const QUuid &sequenceUuid)
{
    m_activeSequence = QUuid();
    if (controller != nullptr && pCore->currentDoc() && pCore->currentDoc()->closing) {
        // Don't display a clip if we are closing
        return false;
    }
    if (m_qmlManager->sceneType() == SceneType::MonitorSceneAutoMask && maskMode() != MaskModeType::MaskNone) {
        if (Prompt::confirm(m_workspace->ownerWindow(), i18n("Exit Mask Mode ?")) != Prompt::Primary) {
            return false;
        }
        abortPreviewMask(false);
        Q_EMIT disablePreviewMask();
    }
    m_activeControllerId.clear();
    if (m_controller) {
        m_glMonitor->resetZoneMode();
        // store last audiothumb zoom / position
        double zoomFactor = m_glMonitor->getControllerProxy()->timeZoomFactor();
        if (zoomFactor != 1.) {
            double zoomStart = m_glMonitor->getControllerProxy()->timeZoomOffset();
            m_controller->setProducerProperty(QStringLiteral("wunjo:thumbZoomFactor"), zoomFactor);
            m_controller->setProducerProperty(QStringLiteral("wunjo:thumbZoomStart"), zoomStart);
        } else {
            m_controller->resetProducerProperty(QStringLiteral("wunjo:thumbZoomFactor"));
            m_controller->resetProducerProperty(QStringLiteral("wunjo:thumbZoomStart"));
        }
        m_controller->setProducerProperty(QStringLiteral("wunjo:monitorPosition"), position());
        disconnect(m_controller.get(), &ProjectClip::audioThumbReady, this, &Monitor::prepareAudioThumb);
        disconnect(m_controller->getMarkerModel().get(), SIGNAL(dataChanged(const QModelIndex &, const QModelIndex &, const QVector<int> &)), this,
                   SLOT(checkOverlay()));
        disconnect(m_controller->getMarkerModel().get(), SIGNAL(rowsInserted(const QModelIndex &, int, int)), this, SLOT(checkOverlay()));
        disconnect(m_controller->getMarkerModel().get(), SIGNAL(rowsRemoved(const QModelIndex &, int, int)), this, SLOT(checkOverlay()));
        if (m_controller->hasLimitedDuration()) {
            disconnect(m_controller.get(), &ProjectClip::boundsChanged, m_glMonitor->getControllerProxy(), &MonitorProxy::updateClipBounds);
            disconnect(m_controller.get(), &ProjectClip::registeredClipChanged, m_controller.get(), &ProjectClip::checkClipBounds);
        }
    } else if (controller == nullptr) {
        // Nothing to do
        pCore->taskManager.displayedClip = -1;
        m_displayedUuid = QUuid();
        m_dirty = false;
        return true;
    }
    disconnect(this, &Monitor::seekPosition, this, &Monitor::seekRemap);
    m_controller = controller;
    // Ensure no frame stays in the scope's queue
    m_toolbar->setOption("levels", QVariantList{});
    m_workspace->rootObject()->setProperty("stillImage", m_controller && m_controller->clipType() == ClipType::Image);
    m_workspace->rootObject()->setProperty("allowZoom", m_controller && m_controller->clipType() != ClipType::Audio);
    m_glMonitor->getControllerProxy()->setAudioStream(QString());
    m_snaps.reset(new SnapModel());
    m_glMonitor->getControllerProxy()->resetZone();
    m_glMonitor->getControllerProxy()->clearJobsProgress();
    if (m_controller == nullptr) {
        // We had another clip displayed, reset
        pCore->taskManager.displayedClip = -1;
        m_markerModel = nullptr;
        loadQmlScene(SceneType::MonitorSceneDefault);
        m_glMonitor->setProducer(nullptr, isActive(), -1);
        m_glMonitor->getControllerProxy()->setAudioThumb();
        m_glMonitor->getControllerProxy()->resetTimeZoom();
        m_audioLevels->audioChannels = 0;
        m_toolbar->setMaximum(0);
        m_toolbar->setOption("duration", 0);
        if (auto *root = m_glMonitor->rootObject()) {
            root->setProperty("sourceSize", QSize());
        }
        m_glMonitor->setRulerInfo(0, nullptr);
        m_glMonitor->getControllerProxy()->setClipProperties(-1, ClipType::Unknown, false, QString(), true);
    refreshFaceDetection();
        pCore->guidesList()->setClipMarkerModel(nullptr);
        // m_audioChannels->menuAction()->setVisible(false);
        m_streamAction->setVisible(false);
        checkOverlay();
        if (pCore->currentDoc()->closing) {
            return false;
        }
        if (monitorVisible()) {
            slotActivateMonitor();
        }
        return true;
    } else {
        pCore->taskManager.displayedClip = m_controller->clipId().toInt();
        if (m_controller->clipType() == ClipType::Timeline) {
            if (m_displayedUuid != m_controller->getSequenceUuid()) {
                m_dirty = false;
                m_displayedUuid = m_controller->getSequenceUuid();
            }
        } else {
            m_dirty = false;
            m_displayedUuid = QUuid();
        }
        m_markerModel = m_controller->getMarkerModel();
        m_activeSequence = sequenceUuid;
        if (pCore->currentRemap(m_controller->clipId())) {
            connect(this, &Monitor::seekPosition, this, &Monitor::seekRemap, Qt::UniqueConnection);
        }
        ClipType::ProducerType type = m_controller->clipType();
        if (type == ClipType::AV || type == ClipType::Video || type == ClipType::SlideShow) {
            m_glMonitor->rootObject()->setProperty(
                "baseThumbPath", QStringLiteral("image://thumbnail/%1/%2/#").arg(m_controller->clipId(), pCore->currentDoc()->uuid().toString()));
        } else {
            m_glMonitor->rootObject()->setProperty("baseThumbPath", QString());
        }
        m_audioChannels->clear();
        if (m_controller->audioInfo()) {
            QMap<int, QString> audioStreamsInfo = m_controller->audioStreams();
            if (audioStreamsInfo.size() > 1) {
                // Multi stream clip
                QMapIterator<int, QString> i(audioStreamsInfo);
                QMap<int, QString> activeStreams = m_controller->activeStreams();
                if (activeStreams.size() > 1) {
                    m_glMonitor->getControllerProxy()->setAudioStream(i18np("%1 audio stream", "%1 audio streams", activeStreams.size()));
                    // TODO: Mix audio channels
                } else if (!activeStreams.isEmpty()) {
                    m_glMonitor->getControllerProxy()->setAudioStream(activeStreams.first());
                }
                QAction *ac;
                while (i.hasNext()) {
                    i.next();
                    ac = m_audioChannels->addAction(i.value());
                    ac->setData(i.key());
                    ac->setCheckable(true);
                    if (activeStreams.contains(i.key())) {
                        ac->setChecked(true);
                    }
                }
                ac = m_audioChannels->addAction(i18n("Merge all streams"));
                ac->setData(INT_MAX);
                ac->setCheckable(true);
                if (activeStreams.contains(INT_MAX)) {
                    ac->setChecked(true);
                }
                m_streamAction->setVisible(true);
            } else {
                m_streamAction->setVisible(false);
            }
        } else {
            m_streamAction->setVisible(false);
            // m_audioChannels->menuAction()->setVisible(false);
        }
        connect(m_controller.get(), &ProjectClip::audioThumbReady, this, &Monitor::prepareAudioThumb);
        if (m_controller->hasLimitedDuration()) {
            connect(m_controller.get(), &ProjectClip::boundsChanged, m_glMonitor->getControllerProxy(), &MonitorProxy::updateClipBounds);
            connect(m_controller.get(), &ProjectClip::registeredClipChanged, m_controller.get(), &ProjectClip::checkClipBounds);
        }
        connect(m_controller->getMarkerModel().get(), SIGNAL(dataChanged(QModelIndex, QModelIndex, QVector<int>)), this, SLOT(checkOverlay()));
        connect(m_controller->getMarkerModel().get(), SIGNAL(rowsInserted(QModelIndex, int, int)), this, SLOT(checkOverlay()));
        connect(m_controller->getMarkerModel().get(), SIGNAL(rowsRemoved(QModelIndex, int, int)), this, SLOT(checkOverlay()));

        if (m_recManager->toolbar()->isVisible()) {
            // we are in record mode, don't display clip
            return false;
        }
        if (WunjoSettings::rectimecode()) {
            m_toolbar->setOffset(qMax(0, m_controller->getStartTimecode()));
        }
        if (m_controller->statusReady()) {
            int seekPos = in;
            double audioScale = m_controller->getProducerDoubleProperty(QStringLiteral("wunjo:thumbZoomFactor"));
            if (in == out && in == -1) {
                // Only apply on bin clip, not sub clips
                int lastPosition = m_controller->getProducerIntProperty(QStringLiteral("wunjo:monitorPosition"));
                if (lastPosition > 0 && lastPosition != m_controller->originalProducer()->position()) {
                    seekPos = lastPosition;
                    m_controller->originalProducer()->seek(lastPosition);
                }
                if (audioScale > 0. && audioScale != 1.) {
                    double audioStart = m_controller->getProducerDoubleProperty(QStringLiteral("wunjo:thumbZoomStart"));
                    m_glMonitor->getControllerProxy()->resetTimeZoom();
                    m_glMonitor->getControllerProxy()->setTimeZoomFactor(audioScale);
                    m_glMonitor->getControllerProxy()->setTimeZoomOffset(audioStart);
                } else {
                    m_glMonitor->getControllerProxy()->resetTimeZoom();
                }
            } else {
                m_glMonitor->getControllerProxy()->resetTimeZoom();
            }
            pCore->guidesList()->setClipMarkerModel(m_controller);
            loadQmlScene(SceneType::MonitorSceneDefault);
            updateMarkers();
            connect(m_glMonitor->getControllerProxy(), &MonitorProxy::addSnap, this, &Monitor::addSnapPoint, Qt::DirectConnection);
            connect(m_glMonitor->getControllerProxy(), &MonitorProxy::removeSnap, this, &Monitor::removeSnapPoint, Qt::DirectConnection);
            if (out == -1) {
                m_glMonitor->getControllerProxy()->setZone(m_controller->zone(), false);
            } else {
                m_glMonitor->getControllerProxy()->setZone(in, out, false);
            }
            m_snaps->addPoint(int(m_controller->frameDuration() - 1));
            // Loading new clip / zone, stop if playing
            if (m_playAction->isActive()) {
                updatePlayAction(false);
            }
            m_audioLevels->audioChannels = m_controller->audioInfo() ? m_controller->audioInfo()->channels() : 0;
            m_controller->getMarkerModel()->registerSnapModel(m_snaps);
            m_glMonitor->getControllerProxy()->setClipProperties(m_controller->clipId().toInt(), m_controller->clipType(), m_controller->hasAudioAndVideo(),
                                                                 m_controller->clipName(), m_controller->audioSynced());
            refreshFaceDetection();
            if (!m_controller->hasVideo() || WunjoSettings::displayClipMonitorInfo() & Monitor::AudioWaveformOverlay) {
                if (m_audioLevels->audioChannels == 0 || !m_controller->hasAudio()) {
                    qDebug() << "=======\n\nSETTING AUDIO DATA IN MONITOR EMPTY!!!";
                    m_glMonitor->getControllerProxy()->setAudioThumb();
                } else {
                    QList<int> streamIndexes = m_controller->activeStreams().keys();
                    qDebug() << "=======\n\nSETTING AUDIO DATA IN MONITOR NOT EMPTY!!!";
                    if (streamIndexes.count() == 1 && streamIndexes.at(0) == INT_MAX) {
                        // Display all streams
                        streamIndexes = m_controller->audioStreams().keys();
                    }
                    m_glMonitor->getControllerProxy()->setAudioThumb(streamIndexes, m_controller->activeStreamChannels());
                }
            }
            buildBackgroundedProducer(seekPos);
            m_activeControllerId = m_controller->binId();
            if (monitorVisible() && !m_monitorManager->projectMonitor()->isPlaying()) {
                slotActivateMonitor();
            }
        } else {
            qDebug() << "*************** CONTROLLER NOT READY";
        }
        // hasEffects =  m_controller->hasEffects();
    }
    if (isActive()) {
        start();
    }
    checkOverlay();
    return true;
}

void Monitor::loadZone(int in, int out)
{
    m_glMonitor->getControllerProxy()->setZone({in, out}, false);
}

void Monitor::reloadActiveStream()
{
    if (m_controller) {
        QList<QAction *> acts = m_audioChannels->actions();
        QSignalBlocker bk(m_audioChannels);
        QList<int> activeStreams = m_controller->activeStreams().keys();
        QMap<int, QString> streams = m_controller->audioStreams();
        qDebug() << "==== REFRESHING MONITOR STREAMS: " << activeStreams;
        if (activeStreams.size() > 1) {
            m_glMonitor->getControllerProxy()->setAudioStream(i18np("%1 audio stream", "%1 audio streams", activeStreams.size()));
            // TODO: Mix audio channels
        } else if (!activeStreams.isEmpty()) {
            m_glMonitor->getControllerProxy()->setAudioStream(m_controller->activeStreams().first());
        } else {
            m_glMonitor->getControllerProxy()->setAudioStream(QString());
        }
        prepareAudioThumb();
        for (auto ac : std::as_const(acts)) {
            int val = ac->data().toInt();
            if (streams.contains(val)) {
                // Update stream name in case of renaming
                ac->setText(streams.value(val));
            }
            if (activeStreams.contains(val)) {
                ac->setChecked(true);
            } else {
                ac->setChecked(false);
            }
        }
    }
}

const QString Monitor::activeClipId(bool withSequence)
{
    if (m_controller) {
        if (withSequence && !m_activeSequence.isNull()) {
            QString id = m_controller->clipId();
            id.append(m_activeSequence.toString());
            return id;
        }
        return m_controller->clipId();
    }
    return QString();
}

void Monitor::slotPreviewResource(const QString &path, const QString &title)
{
    if (isPlaying()) {
        stop();
    }
    QApplication::processEvents();
    slotOpenClip(nullptr);
    m_streamAction->setVisible(false);
    // TODO: direct loading of the producer blocks UI, we should use a task to load the producer
    m_markerModel = nullptr;
    m_glMonitor->setProducer(path);
    m_toolbar->setMaximum(m_glMonitor->producer()->get_length() - 1);
    m_toolbar->setOption("duration", m_glMonitor->producer()->get_length());
    m_glMonitor->getControllerProxy()->setClipProperties(-1, ClipType::Unknown, false, title, true);
    refreshFaceDetection();
    m_glMonitor->setRulerInfo(m_glMonitor->producer()->get_length() - 1);
    loadQmlScene(SceneType::MonitorSceneDefault);
    checkOverlay();
    slotStart();
    switchPlay(true);
}

void Monitor::resetProfile()
{
    m_glMonitor->reloadProfile();
    m_glMonitor->rootObject()->setProperty("framesize", QRect(0, 0, m_glMonitor->profileSize().width(), m_glMonitor->profileSize().height()));
    Q_EMIT profileUpdated();
    // Update drop frame info
    m_qmlManager->setProperty(QStringLiteral("dropped"), false);
    m_qmlManager->setProperty(QStringLiteral("fps"), QString::number(pCore->getCurrentFps(), 'f', 2));
}

void Monitor::resetConsumer(bool fullReset)
{
    m_glMonitor->resetConsumer(fullReset);
}

void Monitor::updateClipZone(const QPoint zone)
{
    if (m_controller == nullptr) {
        return;
    }
    m_controller->setZone(zone);
}

void Monitor::restart()
{
    m_glMonitor->restart();
}

void Monitor::switchMonitorInfo(int code)
{
    int currentOverlay;
    if (m_id == Wunjo::ClipMonitor) {
        currentOverlay = WunjoSettings::displayClipMonitorInfo();
        currentOverlay ^= code;
        WunjoSettings::setDisplayClipMonitorInfo(currentOverlay);
    } else {
        currentOverlay = WunjoSettings::displayProjectMonitorInfo();
        currentOverlay ^= code;
        WunjoSettings::setDisplayProjectMonitorInfo(currentOverlay);
    }
    updateQmlDisplay(currentOverlay);
    if (code == Monitor::InfoOverlay) {
        // Hide/show ruler
        m_glMonitor->switchRuler(currentOverlay & Monitor::InfoOverlay);
    }
}

void Monitor::slotEditMarker()
{
    if (m_editMarker) {
        m_editMarker->trigger();
    }
}

void Monitor::updateTimecodeFormat()
{
    m_glMonitor->rootObject()->setProperty("timecode", m_toolbar->displayText());
}

QPoint Monitor::getZoneInfo() const
{
    return m_glMonitor->getControllerProxy()->zone();
}

void Monitor::enableEffectScene(bool enable)
{
    WunjoSettings::setShowOnMonitorScene(enable);
    SceneType::MonitorSceneType sceneType = enable ? m_lastMonitorSceneType : SceneType::MonitorSceneDefault;
    if (enable) {
        connect(this, &Monitor::sceneChanged, this, [this]() {
            Q_EMIT updateScene();
            disconnect(this, &Monitor::sceneChanged, this, nullptr);
        });
    }
    slotShowEffectScene(sceneType, true);
}

void Monitor::slotShowEffectScene(SceneType::MonitorSceneType sceneType, bool temporary, const QVariant &sceneData)
{
    if (m_trimmingbar->rootObject()->isVisible()) {
        return;
    }
    if (sceneType == SceneType::MonitorSceneNone) {
        // We just want to revert to normal scene
        if (m_qmlManager->sceneType() == SceneType::MonitorSceneSplit || m_qmlManager->sceneType() == SceneType::MonitorSceneDefault) {
            // Ok, nothing to do
            return;
        }
        sceneType = SceneType::MonitorSceneDefault;
    } else if (m_qmlManager->sceneType() == SceneType::MonitorSplitTrack) {
        // Don't show another scene type if multitrack mode is active
        loadQmlScene(SceneType::MonitorSplitTrack, sceneData);
        return;
    }
    if (!temporary) {
        m_lastMonitorSceneType = sceneType;
    }
    if (sceneType == SceneType::MonitorSceneDefault || WunjoSettings::showOnMonitorScene()) {
        loadQmlScene(sceneType, sceneData);
    }
}

void Monitor::setUpEffectGeometry(const QVariantList &list, const QVariantList &types, const QVariantList &keyframes, const QRect &box)
{
    QQuickItem *root = m_glMonitor->rootObject();
    if (!root) {
        return;
    }
    if (m_qmlManager->sceneType() == SceneType::MonitorSceneAutoMask) {
        QVariantList boxPoints;
        if (!box.isNull()) {
            const QSize frameSize = pCore->getCurrentFrameSize();
            boxPoints << double(box.x()) / frameSize.width() << double(box.y()) / frameSize.height() << double(box.width()) / frameSize.width()
                      << double(box.height()) / frameSize.height();
        }
        QMetaObject::invokeMethod(root, "updateRect", Q_ARG(QVariant, keyframes), Q_ARG(QVariant, boxPoints));
        QMetaObject::invokeMethod(root, "updatePoints", Q_ARG(QVariant, keyframes), Q_ARG(QVariant, types), Q_ARG(QVariant, list));
    } else if (m_qmlManager->sceneType() != SceneType::MonitorSceneDefault && (!list.isEmpty() || m_qmlManager->sceneType() == SceneType::MonitorSceneRoto)) {
        QMetaObject::invokeMethod(root, "updatePoints", Q_ARG(QVariant, types), Q_ARG(QVariant, list));
    }
}

void Monitor::setUpEffectGeometry(const QRect &r, const QVariantList &list, const QVariantList &types, const QVariantList &keyframes, const QRect &box)
{
    QQuickItem *root = m_glMonitor->rootObject();
    if (!root) {
        return;
    }
    setUpEffectGeometry(list, types, keyframes, box);
    root->setProperty("framesize", r);
}

void Monitor::setEffectSceneProperty(const QString &name, const QVariant &value)
{
    QQuickItem *root = m_glMonitor->rootObject();
    if (!root) {
        return;
    }
    root->setProperty(name.toUtf8().constData(), value);
}

void Monitor::setEffectKeyframe(bool enable, bool outside)
{
    if (m_nextSceneType != SceneType::MonitorSceneNone) {
        // The scene is still loading, postpone
        // If another keyframe call is pending, discard it to only keep the last one
        QObject::disconnect(m_glMonitor, &QQuickView::statusChanged, this, nullptr);
        connect(m_glMonitor, &QQuickView::statusChanged, this, [this, enable, outside]() {
            m_glMonitor->getControllerProxy()->setIsKeyframe(enable);
            m_glMonitor->getControllerProxy()->setCursorOutsideEffect(outside);
            QObject::disconnect(m_glMonitor, &QQuickView::statusChanged, this, nullptr);
        });
        return;
    }
    m_glMonitor->getControllerProxy()->setIsKeyframe(enable);
    m_glMonitor->getControllerProxy()->setCursorOutsideEffect(outside);
}

bool Monitor::effectSceneDisplayed(SceneType::MonitorSceneType effectType)
{
    return m_qmlManager->sceneType() == effectType;
}

void Monitor::slotSetVolume(int volume)
{
    WunjoSettings::setVolume(volume);
    m_glMonitor->setVolume(volume / 100.0);
}

void Monitor::sendFrameForAnalysis(bool analyse)
{
    m_glMonitor->sendFrameForAnalysis = analyse;
}

void Monitor::updateAudioForAnalysis()
{
    m_glMonitor->updateAudioForAnalysis();
}

void Monitor::onFrameDisplayed(const SharedFrame &frame)
{
    Q_EMIT m_monitorManager->frameDisplayed(frame);
    if (m_id == Wunjo::ProjectMonitor) {
        Q_EMIT pCore->updateMixerLevels(frame.get_position());
    }
    const bool wasPlaying = m_playAction->isActive();
    if (!m_glMonitor->checkFrameNumber(frame.get_position(), wasPlaying)) {
        updatePlayAction(false);
        if (wasPlaying && WunjoSettings::rewindOnStop() && frame.get_position() >= m_glMonitor->duration() - 2) {
            m_glMonitor->getControllerProxy()->setCursorPosition(m_startPlaybackPos);
            m_glMonitor->requestSeek(m_startPlaybackPos, true);
        }
    }
}

void Monitor::checkDrops()
{
    int dropped = m_glMonitor->droppedFrames();
    if (dropped == 0) {
        // No dropped frames since last check
        m_qmlManager->setProperty(QStringLiteral("dropped"), false);
        m_qmlManager->setProperty(QStringLiteral("fps"), QString::number(pCore->getCurrentFps(), 'f', 2));
    } else {
        m_glMonitor->resetDrops();
        dropped = int(pCore->getCurrentFps() - dropped);
        m_qmlManager->setProperty(QStringLiteral("dropped"), true);
        m_qmlManager->setProperty(QStringLiteral("fps"), QString::number(dropped, 'f', 2));
    }
}

void Monitor::reloadProducer(const QString &id)
{
    if (!m_controller) {
        return;
    }
    if (m_controller->AbstractProjectItem::clipId() == id) {
        slotOpenClip(m_controller);
    }
}

QString Monitor::getMarkerThumb(GenTime pos)
{
    if (!m_controller) {
        return QString();
    }
    if (!m_controller->getClipHash().isEmpty()) {
        bool ok = false;
        QDir dir = pCore->currentDoc()->getCacheDir(CacheThumbs, &ok);
        if (ok) {
            QString url = dir.absoluteFilePath(m_controller->getClipHash() + QLatin1Char('#') + QString::number(pos.frames(pCore->getCurrentFps())) +
                                               QStringLiteral(".png"));
            if (QFile::exists(url)) {
                return url;
            }
        }
    }
    return QString();
}

void Monitor::refreshPalette()
{
    QQuickItem *root = m_glMonitor->rootObject();
    if (root) {
        QMetaObject::invokeMethod(root, "updatePalette");
    }
}

void Monitor::gpuError()
{
    qCWarning(WUNJO_LOG) << " + + + + Error initializing Movit GLSL manager";
    warningMessage(i18n("Cannot initialize Movit's GLSL manager, please disable Movit"), -1);
}

void Monitor::warningMessage(const QString &text, int timeout, const QList<QAction *> &actions)
{
    QVariantList options;
    for (auto *action : actions) {
        options.append(QVariant::fromValue(action));
    }
    m_controls->rootObject()->setProperty("notice", QVariantMap{{QStringLiteral("text"), text},
                                                                {QStringLiteral("actions"), options},
                                                                {QStringLiteral("timeout"), timeout},
                                                                {QStringLiteral("closable"), true},
                                                                {QStringLiteral("warning"), true}});
}

void Monitor::activateSplit()
{
    loadQmlScene(SceneType::MonitorSceneSplit);
    if (isActive()) {
        m_glMonitor->requestRefresh();
    } else if (slotActivateMonitor()) {
        start();
    }
}

void Monitor::slotSwitchCompare(bool enable)
{
    if (m_id == Wunjo::ProjectMonitor) {
        if (enable) {
            if (m_qmlManager->sceneType() == SceneType::MonitorSceneSplit) {
                // Split scene is already active
                return;
            }
            m_splitEffect.reset(new Mlt::Filter(pCore->getProjectProfile(), "frei0r.alphagrad"));
            if ((m_splitEffect != nullptr) && m_splitEffect->is_valid()) {
                m_splitEffect->set("0", 0.5);    // 0 is the Clip left parameter
                m_splitEffect->set("1", 0);      // 1 is gradient width
                m_splitEffect->set("2", -0.747); // 2 is tilt
            } else {
                // frei0r.alphagrad is not available
                warningMessage(i18n("The alphagrad filter is required for that feature, please install frei0r and restart Wunjo"));
                return;
            }
            Q_EMIT createSplitOverlay(m_splitEffect);
            return;
        }
        // Delete temp track
        Q_EMIT removeSplitOverlay();
        m_splitEffect.reset();
        loadQmlScene(SceneType::MonitorSceneDefault);
        if (isActive()) {
            m_glMonitor->requestRefresh();
        } else if (slotActivateMonitor()) {
            start();
        }
        return;
    }
    if (m_controller == nullptr || !m_controller->hasEffects()) {
        // disable split effect
        if (m_controller) {
            pCore->displayMessage(i18n("Clip has no effects"), InformationMessage);
        } else {
            pCore->displayMessage(i18n("Select a clip in project bin to compare effect"), InformationMessage);
        }
        return;
    }
    if (enable) {
        if (m_qmlManager->sceneType() == SceneType::MonitorSceneSplit) {
            // Split scene is already active
            qDebug() << " . . . .. ALREADY ACTIVE";
            return;
        }
        buildSplitEffect(m_controller->masterProducer());
    } else if (m_splitEffect) {
        // TODO
        m_glMonitor->setProducer(m_controller->originalProducer(), isActive(), position());
        m_splitEffect.reset();
        m_splitProducer.reset();
        loadQmlScene(SceneType::MonitorSceneDefault);
    }
    slotActivateMonitor();
}

void Monitor::resetScene()
{
    loadQmlScene(SceneType::MonitorSceneDefault);
}

void Monitor::buildSplitEffect(Mlt::Producer *original)
{
    m_splitEffect.reset(new Mlt::Filter(pCore->getProjectProfile(), "frei0r.alphagrad"));
    if ((m_splitEffect != nullptr) && m_splitEffect->is_valid()) {
        m_splitEffect->set("0", 0.5);    // 0 is the Clip left parameter
        m_splitEffect->set("1", 0);      // 1 is gradient width
        m_splitEffect->set("2", -0.747); // 2 is tilt
    } else {
        // frei0r.alphagrad is not available
        pCore->displayMessage(i18n("The alphagrad filter is required for that feature, please install frei0r and restart Wunjo"), ErrorMessage);
        return;
    }
    QString splitTransition = TransitionsRepository::get()->getCompositingTransition();
    Mlt::Transition t(pCore->getProjectProfile(), splitTransition.toUtf8().constData());
    if (!t.is_valid()) {
        m_splitEffect.reset();
        pCore->displayMessage(i18n("The cairoblend transition is required for that feature, please install frei0r and restart Wunjo"), ErrorMessage);
        return;
    }
    Mlt::Tractor trac(pCore->getProjectProfile());
    std::shared_ptr<Mlt::Producer> clone = ProjectClip::cloneProducer(std::make_shared<Mlt::Producer>(original));
    // Delete all effects
    int ct = 0;
    Mlt::Filter *filter = clone->filter(ct);
    while (filter != nullptr) {
        QString ix = QString::fromLatin1(filter->get("wunjo_id"));
        if (!ix.isEmpty()) {
            if (clone->detach(*filter) == 0) {
            } else {
                ct++;
            }
        } else {
            ct++;
        }
        delete filter;
        filter = clone->filter(ct);
    }
    trac.set_track(*original, 0);
    trac.set_track(*clone.get(), 1);
    clone.get()->attach(*m_splitEffect.get());
    t.set("always_active", 1);
    trac.plant_transition(t, 0, 1);
    delete original;
    m_splitProducer = std::make_shared<Mlt::Producer>(trac.get_producer());
    m_glMonitor->setProducer(m_splitProducer, isActive(), position());
    m_toolbar->setOption("duration", int(m_controller->frameDuration()));
    m_glMonitor->setRulerInfo(int(m_controller->frameDuration()), m_controller->getFilteredMarkerModel());
    loadQmlScene(SceneType::MonitorSceneSplit);
}

QSize Monitor::profileSize() const
{
    return m_glMonitor->profileSize();
}

void Monitor::loadQmlScene(SceneType::MonitorSceneType type, const QVariant &sceneData, bool resetProperties)
{
    if (type == m_qmlManager->sceneType()) {
        if (sceneData.isNull() && !resetProperties) {
            if (type == SceneType::MonitorSceneRoto) {
                // Reset defined state when switching to a new undefined rotoscoping
                setUpEffectGeometry(QVariantList());
            }
            return;
        }
    } else {
        QQuickItem *root = m_glMonitor->rootObject();
        if (root) {
            if (m_nextSceneType != SceneType::MonitorSceneNone) {
                // Another scene change is already running
                m_nextSceneType = type;
                return;
            }
            m_nextSceneType = type;
            connect(root, &QObject::destroyed, this, [this, sceneData]() {
                m_qmlManager->blockSceneChange(false);
                if (m_qmlManager->setScene(m_id, m_nextSceneType, pCore->getCurrentFrameSize(), pCore->getCurrentDar(), m_glMonitor->m_maxProducerPosition)) {
                    // Perform scene change
                    loadQmlScene(m_nextSceneType, sceneData, true);
                    Q_EMIT sceneChanged(m_nextSceneType);
                }
                m_nextSceneType = SceneType::MonitorSceneNone;
            });
            m_qmlManager->blockSceneChange(true);
            root->deleteLater();
            m_qmlManager->clearSceneType();
            return;
        } else if (!m_qmlManager->setScene(m_id, type, pCore->getCurrentFrameSize(), pCore->getCurrentDar(), m_glMonitor->m_maxProducerPosition)) {
            return;
        }
    }

    // Ensure scalex, scaley and center are correctly updated
    m_glMonitor->refreshRect();
    bool sceneWithEdit = type == SceneType::MonitorSceneGeometry || type == SceneType::MonitorSceneCorners || type == SceneType::MonitorSceneRoto;
    if (!m_monitorManager->getAction(QStringLiteral("monitor_editmode"))->isChecked() && sceneWithEdit) {
        // User doesn't want effect scenes
        pCore->displayMessage(i18n("Enable edit mode in monitor to edit effect"), InformationMessage, 500);
        type = SceneType::MonitorSceneDefault;
    }

    if (m_glMonitor->zoom() != 1.) {
        m_glMonitor->setZoom(m_glMonitor->zoom(), true);
    }
    QQuickItem *root = m_glMonitor->rootObject();
    m_controls->rootObject()->setProperty("scene", QVariant::fromValue(root));
    if (m_id == Wunjo::ClipMonitor && type == SceneType::MonitorSceneAutoMask && root && pCore->currentDoc()) {
        // The clip scene owns the mask session. The project monitor displays
        // the same source frames without replacing the timeline producer.
        bool ok = false;
        const QDir frames = pCore->currentDoc()->getCacheDir(CacheMaskSource, &ok);
        if (auto *project = m_monitorManager->projectMonitor(); ok && project) {
            auto *controls = project->m_controls->rootObject();
            controls->setProperty("maskFrames", QUrl::fromLocalFile(frames.absolutePath() + QLatin1Char('/')));
            controls->setProperty("maskSource", QVariant::fromValue(root));
        }
    }
    if (type == SceneType::MonitorSceneDefault && m_id == Wunjo::ClipMonitor && root) {
        root->setProperty("workspace", QVariant::fromValue(m_workspace->rootObject()));
        root->setProperty("sourceSize", m_controller && m_controller->hasVideo() ? m_controller->frameSize() : QSize());
    }
    switch (type) {
    case SceneType::MonitorSceneSplit:
        QObject::connect(root, SIGNAL(qmlMoveSplit()), this, SLOT(slotAdjustEffectCompare()), Qt::UniqueConnection);
        break;
    case SceneType::MonitorSceneTrimming:
    case SceneType::MonitorSceneGeometry:
    case SceneType::MonitorSceneCorners:
    case SceneType::MonitorSceneRoto:
        break;
    case SceneType::MonitorSceneDefault:
        QObject::connect(root, SIGNAL(editCurrentMarker()), this, SLOT(slotEditInlineMarker()), Qt::UniqueConnection);
        m_qmlManager->setProperty(QStringLiteral("timecode"), m_toolbar->displayText());
        if (m_id == Wunjo::ClipMonitor) {
            qDebug() << ":::: UPDATING MONITOR DISPLAY INFO!!!!!!!!!!!!!!\nXXXXXXXXXXXXXXXXXXX\n";
            updateQmlDisplay(WunjoSettings::displayClipMonitorInfo());
        } else if (m_id == Wunjo::ProjectMonitor) {
            updateQmlDisplay(WunjoSettings::displayProjectMonitorInfo());
            QObject::connect(root, SIGNAL(startRecording(bool)), pCore.get(), SLOT(startRecording(bool)), Qt::UniqueConnection);
        }
        break;
    case SceneType::MonitorSplitTrack:
        m_qmlManager->setProperty(QStringLiteral("tracks"), sceneData);
        break;
    default:
        break;
    }
    m_qmlManager->setProperty(QStringLiteral("fps"), QString::number(pCore->getCurrentFps(), 'f', 2));
}

void Monitor::setQmlProperty(const QString &name, const QVariant &value)
{
    m_qmlManager->setProperty(name, value);
}

void Monitor::slotAdjustEffectCompare()
{
    double percent = 0.5;
    if (m_qmlManager->sceneType() == SceneType::MonitorSceneSplit) {
        // Adjust splitter pos
        QQuickItem *root = m_glMonitor->rootObject();
        percent = root->property("percentage").toDouble();
        // Store real frame percentage for resize events
        root->setProperty("realpercent", percent);
    }
    if (m_splitEffect) {
        m_splitEffect->set("0", 0.5 - (percent - 0.5) * .666);
    }
    m_glMonitor->refresh();
}

void Monitor::slotSwitchRec(bool enable)
{
    if (!m_recManager) {
        return;
    }
    if (enable) {
        m_toolbar->rootObject()->setVisible(false);
        m_recManager->toolbar()->setVisible(true);
    } else if (m_recManager->toolbar()->isVisible()) {
        m_recManager->stop();
        m_toolbar->rootObject()->setVisible(true);
        Q_EMIT refreshCurrentClip();
    }
}

void Monitor::slotSwitchTrimming(bool enable)
{
    if (!m_trimmingbar) {
        return;
    }
    if (enable) {
        loadQmlScene(SceneType::MonitorSceneTrimming);
        m_toolbar->rootObject()->setVisible(false);
        m_trimmingbar->rootObject()->setVisible(true);
        if (pCore->activeTool() == ToolType::RippleTool) {
            m_oneLess->setVisible(false);
            m_oneMore->setVisible(false);
            m_fiveLess->setVisible(false);
            m_fiveMore->setVisible(false);
        } else {
            m_oneLess->setVisible(true);
            m_oneMore->setVisible(true);
            m_fiveLess->setVisible(true);
            m_fiveMore->setVisible(true);
        }
        m_glMonitor->switchRuler(false);
    } else if (m_trimmingbar->rootObject()->isVisible()) {
        loadQmlScene(SceneType::MonitorSceneDefault);
        m_trimmingbar->rootObject()->setVisible(false);
        m_toolbar->rootObject()->setVisible(true);
        m_glMonitor->switchRuler(WunjoSettings::displayClipMonitorInfo() & Monitor::InfoOverlay);
    }
}

void Monitor::doKeyPressEvent(QKeyEvent *ev)
{
    if (ev->key() == Qt::Key_Escape && monitorIsFullScreen(true)) {
        slotSwitchFullScreen();
        ev->accept();
    } else if (m_glMonitor->visibility() == QWindow::FullScreen) {
        Q_EMIT passKeyPress(ev);
    }
}

void Monitor::slotEditInlineMarker()
{
    QQuickItem *root = m_glMonitor->rootObject();
    if (root) {
        std::shared_ptr<MarkerListModel> model;
        if (m_controller) {
            // We are editing a clip marker
            model = m_controller->getMarkerModel();
        } else {
            model = pCore->currentDoc()->getGuideModel(pCore->currentTimelineId());
        }
        QString newComment = root->property("markerText").toString();
        bool found = false;
        CommentedTime oldMarker = model->getMarker(m_toolbar->frame(), &found);
        if (!found || newComment == oldMarker.comment()) {
            // No change
            return;
        }
        model->editMarker(oldMarker.time(), oldMarker.time(), newComment, oldMarker.markerType());
    }
}

void Monitor::prepareAudioThumb()
{
    if (m_controller) {
        m_glMonitor->getControllerProxy()->setAudioThumb();
        if (!m_controller->audioStreams().isEmpty() && m_controller->hasAudio()) {
            QList<int> streamIndexes = m_controller->activeStreams().keys();
            if (streamIndexes.count() == 1 && streamIndexes.at(0) == INT_MAX) {
                // Display all streams
                streamIndexes = m_controller->audioStreams().keys();
            }
            m_glMonitor->getControllerProxy()->setAudioThumb(streamIndexes, m_controller->activeStreamChannels());
        }
    }
}

void Monitor::slotSwitchAudioMonitor()
{
    int currentOverlay = WunjoSettings::monitoraudio();
    currentOverlay ^= m_id;
    WunjoSettings::setMonitoraudio(currentOverlay);
    if ((WunjoSettings::monitoraudio() & m_id) != 0) {
        // We want to enable this audio monitor, so make monitor active
        slotActivateMonitor();
    }
    displayAudioMonitor(isActive());
}

void Monitor::updateGuidesList()
{
    if (m_id == Wunjo::ProjectMonitor) {
        if (pCore->currentDoc()) {
            const QUuid uuid = pCore->currentDoc()->activeUuid;
            if (!uuid.isNull()) {
                pCore->guidesList()->setModel(pCore->currentDoc()->getGuideModel(uuid), pCore->currentDoc()->getFilteredGuideModel(uuid));
            }
        }
    } else if (m_id == Wunjo::ClipMonitor) {
        pCore->guidesList()->setClipMarkerModel(m_controller);
    }
}

void Monitor::displayAudioMonitor(bool isActive)
{
    bool enable = isActive && ((WunjoSettings::monitoraudio() & m_id) != 0 || (m_id == Wunjo::ProjectMonitor && pCore->audioMixerVisible));
    if (enable) {
        connect(m_monitorManager, &MonitorManager::frameDisplayed, m_audioLevels, &MonitorAudioLevel::onNewFrame, Qt::UniqueConnection);
    } else {
        disconnect(m_monitorManager, &MonitorManager::frameDisplayed, m_audioLevels, &MonitorAudioLevel::onNewFrame);
    }
    m_toolbar->setOption("showMeter", (WunjoSettings::monitoraudio() & m_id) != 0);
    if (isActive && (m_glMonitor->visibility() == QWindow::FullScreen)) {
        // If both monitors are fullscreen, this is necessary to do the switch
        m_glMonitor->showFullScreen();
        m_glMonitor->requestActivate();
    }
}

void Monitor::updateQmlDisplay(int currentOverlay)
{
    if (!m_glMonitor->rootObject()) {
        return;
    }
    m_glMonitor->rootObject()->setVisible((currentOverlay & Monitor::InfoOverlay) != 0);
    m_glMonitor->rootObject()->setProperty("showMarkers", currentOverlay & Monitor::MarkersOverlay);
    bool showDropped = currentOverlay & Monitor::PlaybackFpsOverlay;
    m_glMonitor->rootObject()->setProperty("showFps", showDropped);
    m_glMonitor->rootObject()->setProperty("showTimecode", currentOverlay & Monitor::TimecodeOverlay);
    if (m_id == Wunjo::ClipMonitor) {
        m_glMonitor->rootObject()->setProperty("showAudiothumb", currentOverlay & Monitor::AudioWaveformOverlay);
        m_glMonitor->rootObject()->setProperty("showClipJobs", currentOverlay & Monitor::ClipJobsOverlay);
    }
    if (showDropped) {
        if (!m_droppedTimer.isActive() && m_playAction->isActive()) {
            m_glMonitor->resetDrops();
            m_droppedTimer.start();
        }
    } else {
        m_droppedTimer.stop();
    }
}

void Monitor::clearDisplay()
{
    m_glMonitor->clear();
}

void Monitor::panView(QPoint diff)
{
    QMetaObject::invokeMethod(m_workspace->rootObject(), "pan", Q_ARG(double, double(diff.x())), Q_ARG(double, double(diff.y())));
}

void Monitor::processSeek(int pos, bool noAudioScrub)
{
    if (!slotActivateMonitor()) {
        return;
    }
    if (WunjoSettings::pauseonseek() && m_playAction->isActive()) {
        pause();
    }
    m_glMonitor->requestSeek(pos, noAudioScrub);
    Q_EMIT m_monitorManager->cleanMixer();
}

void Monitor::requestSeek(int pos)
{
    m_glMonitor->getControllerProxy()->setPosition(pos);
}

void Monitor::requestSeekIfVisible(int pos)
{
    if (monitorVisible()) {
        requestSeek(pos);
    }
}

void Monitor::updateTimelineProducer()
{
    auto *document = pCore->currentDoc();
    if (locked || !document || document->isBusy()) {
        return;
    }
    const auto timeline = pCore->projectManager()->getTimeline();
    if (!timeline) {
        return;
    }
    const QUuid sequenceUuid = timeline->uuid();
    const int position = document->getSequenceProperty(sequenceUuid, QStringLiteral("position"), QStringLiteral("0")).toInt();
    setProducer(sequenceUuid, timeline->producer(), position);
}

void Monitor::setProducer(const QUuid uuid, std::shared_ptr<Mlt::Producer> producer, int pos)
{
    if (locked) {
        if (pos > -1) {
            m_glMonitor->getControllerProxy()->setPositionAdvanced(pos, true);
        }
        return;
    }
    m_audioLevels->audioChannels = pCore->audioChannels();
    if (producer) {
        m_markerModel = pCore->currentDoc()->getGuideModel(pCore->currentTimelineId());
    } else {
        m_markerModel.reset();
    }
    if (m_displayedUuid != uuid) {
        m_dirty = false;
        m_displayedUuid = uuid;
    }
    m_glMonitor->setProducer(std::move(producer), isActive(), pos);
}

void Monitor::reconfigure()
{
    m_glMonitor->reconfigure();
}

void Monitor::slotSeekPosition(int pos)
{
    Q_EMIT seekPosition(pos);
    m_toolbar->setFrame(pos);
    checkOverlay();
}

void Monitor::slotStart()
{
    if (!slotActivateMonitor()) {
        return;
    }
    m_glMonitor->switchPlay(false);
    m_glMonitor->getControllerProxy()->setPosition(0);
}

void Monitor::slotTrimmingPos(int pos, int offset, int frames1, int frames2)
{
    if (m_glMonitor->producer() != pCore->window()->getCurrentTimeline()->model()->producer().get()) {
        processSeek(pos);
    }
    QString tc(pCore->timecode().getDisplayTimecodeFromFrames(offset, WunjoSettings::frametimecode()));
    m_trimmingOffset->setText(tc);
    m_glMonitor->getControllerProxy()->setTrimmingTC1(frames1);
    m_glMonitor->getControllerProxy()->setTrimmingTC2(frames2);
}

void Monitor::slotTrimmingPos(int offset)
{
    offset = pCore->window()->getCurrentTimeline()->controller()->trimmingBoundOffset(offset);
    if (m_glMonitor->producer() != pCore->window()->getCurrentTimeline()->model()->producer().get()) {
        processSeek(m_glMonitor->producer()->position() + offset);
    }
    QString tc(pCore->timecode().getDisplayTimecodeFromFrames(offset, WunjoSettings::frametimecode()));
    m_trimmingOffset->setText(tc);

    m_glMonitor->getControllerProxy()->setTrimmingTC1(offset, true);
    m_glMonitor->getControllerProxy()->setTrimmingTC2(offset, true);
}

void Monitor::slotEnd()
{
    if (!slotActivateMonitor()) {
        return;
    }
    m_glMonitor->switchPlay(false);
    if (m_id == Wunjo::ClipMonitor) {
        m_glMonitor->getControllerProxy()->setPosition(m_glMonitor->duration() - 1);
    } else {
        m_glMonitor->getControllerProxy()->setPosition(pCore->projectDuration());
    }
}

void Monitor::addSnapPoint(int pos)
{
    m_snaps->addPoint(pos);
}

void Monitor::removeSnapPoint(int pos)
{
    m_snaps->removePoint(pos);
}

void Monitor::slotSetScreen(int screenIndex)
{
    Q_EMIT screenChanged(screenIndex);
}

void Monitor::slotZoomIn()
{
    m_glMonitor->slotZoom(true);
}

void Monitor::slotZoomOut()
{
    m_glMonitor->slotZoom(false);
}

void Monitor::slotZoomReset()
{
    m_glMonitor->slotZoomReset();
}

void Monitor::setConsumerProperty(const QString &name, const QString &value)
{
    m_glMonitor->setConsumerProperty(name, value);
}

void Monitor::purgeCache()
{
    m_glMonitor->purgeCache();
}

void Monitor::updateBgColor()
{
    m_glMonitor->setColor(WunjoSettings::window_background());
}

MonitorProxy *Monitor::getControllerProxy()
{
    return m_glMonitor->getControllerProxy();
}

void Monitor::updateMultiTrackView(int tid)
{
    QQuickItem *root = m_glMonitor->rootObject();
    if (root) {
        root->setProperty("activeTrack", tid);
    }
}

void Monitor::slotSwitchRecTimecode(bool enable)
{
    WunjoSettings::setRectimecode(enable);
    if (!enable) {
        m_toolbar->setOffset(0);
        return;
    }
    if (m_controller) {
        m_toolbar->setOffset(qMax(0, m_controller->getStartTimecode()));
    }
}

void Monitor::setTimecodeOffset(int offset)
{
    m_toolbar->setOffset(offset);
}

void Monitor::focusTimecode()
{
    m_toolbar->focusTimecode();
}

void Monitor::startCountDown()
{
    loadQmlScene(SceneType::MonitorSceneDefault);
    QQuickItem *root = m_glMonitor->rootObject();
    if (root) {
        QMetaObject::invokeMethod(root, "startCountdown");
    }
}

void Monitor::stopCountDown()
{
    QQuickItem *root = m_glMonitor->rootObject();
    if (root) {
        QMetaObject::invokeMethod(root, "stopCountdown");
    }
}

void Monitor::extractFrame(const QString &path)
{
    QStringList pathInfo = {QString(), path, QString()};
    m_glMonitor->getControllerProxy()->extractFrameToFile(m_glMonitor->getCurrentPos(), pathInfo, false, true);
}

const QStringList Monitor::getGPUInfo()
{
    return m_glMonitor->getGPUInfo();
}

void Monitor::markDirty(const QUuid uuid)
{
    if (m_displayedUuid == uuid && !uuid.isNull()) {
        m_dirty = true;
    } else {
        m_dirty = false;
    }
}

bool Monitor::isDirty() const
{
    return m_dirty;
}

void Monitor::addControlPoint(double x, double y, bool extend, bool exclude)
{
    QSize fSize = pCore->getCurrentFrameDisplaySize();
    int xPos = qRound(x * fSize.width());
    int yPos = qRound(y * fSize.height());
    int pos = position();
    Q_EMIT addMonitorControlPoint(pos, fSize, xPos, yPos, extend, exclude);
}

void Monitor::moveControlPoint(int ix, double x, double y)
{
    QSize fSize = pCore->getCurrentFrameDisplaySize();
    int xPos = qRound(x * fSize.width());
    int yPos = qRound(y * fSize.height());
    int pos = position();
    Q_EMIT moveMonitorControlPoint(ix, pos, fSize, xPos, yPos);
}

void Monitor::addControlRect(double x, double y, double width, double height, bool extend)
{
    QSize fSize = pCore->getCurrentFrameDisplaySize();
    QRect rect(qRound(x * fSize.width()), qRound(y * fSize.height()), qRound(width * fSize.width()), qRound(height * fSize.height()));
    int pos = position();
    Q_EMIT addMonitorControlRect(pos, fSize, rect, extend);
}

MaskModeType::MaskCreationMode Monitor::maskMode()
{
    return getControllerProxy()->maskMode();
}

void Monitor::previewMask(const QString &binId, const QString &maskFile, int in, int out, MaskModeType::MaskCreationMode maskMode)
{
    if (m_activeControllerId != binId) {
        return;
    }
    if (!m_controller) {
        pCore->displayMessage(i18n("No clip selected in Clip Monitor"), InformationMessage);
        return;
    }
    int pos = position();
    if (pos < in || (out > 0 && pos > out)) {
        pos = in;
    }
    if (QFile::exists(maskFile) && m_openMutex.tryLock()) {
        Mlt::Tractor trac(pCore->getProjectProfile());
        Mlt::Playlist maskPlaylist(pCore->getProjectProfile());
        const QString resource = QStringLiteral("avformat:%1").arg(maskFile);
        std::shared_ptr<Mlt::Producer> bg(new Mlt::Producer(pCore->getProjectProfile(), resource.toUtf8().constData()));
        m_maskInvert.reset(new Mlt::Filter(pCore->getProjectProfile(), "frei0r.alpha0ps"));
        if (m_maskInvert != nullptr && m_maskInvert->is_valid()) {
            m_maskInvert->set("5", 1); // 5 is the Invert parameter
            m_maskInvert->set("disable", 1);
        }
        bg->attach(*m_maskInvert.get());
        maskPlaylist.insert_at(in, bg.get(), 1);
        std::shared_ptr<Mlt::Producer> producer = m_controller->sequenceProducer(m_activeSequence);
        if (!producer) {
            pCore->displayMessage(i18n("Cannot get producer for Clip Monitor"), InformationMessage);
            m_openMutex.unlock();
            return;
        }
        trac.set_track(*producer.get(), 0);
        trac.set_track(maskPlaylist, 1);
        QString composite = TransitionsRepository::get()->getCompositingTransition();
        m_maskOpacity = TransitionsRepository::get()->getTransition(composite);
        m_maskOpacity->set_in_and_out(in, out);
        m_maskOpacity->set_tracks(0, 1);
        int opacity = getControllerProxy()->maskOpacity();
        const QString opacityString = QStringLiteral("0=0 0 100% 100% %1").arg(opacity / 100.);
        m_maskOpacity->set("rect", opacityString.toUtf8().constData());
        trac.plant_transition(*m_maskOpacity.get(), 0, 1);
        std::shared_ptr<Mlt::Producer> maskProducer = std::make_shared<Mlt::Producer>(trac);
        m_glMonitor->setProducer(maskProducer, isActive(), pos);
        m_openMutex.unlock();
    }
    // Set zone
    slotLoadClipZone(QPoint(in, out));
    getControllerProxy()->setMaskMode(maskMode);
    connect(m_glMonitor->getControllerProxy(), &MonitorProxy::refreshMask, this, &Monitor::updatePreviewMask);
    loadQmlScene(SceneType::MonitorSceneAutoMask);
}

void Monitor::abortPreviewMask(bool rebuildProducer)
{
    if (maskMode() == MaskModeType::MaskNone) {
        // We are not in mask mode, ignore
        return;
    }
    disconnect(m_glMonitor->getControllerProxy(), &MonitorProxy::refreshMask, this, &Monitor::updatePreviewMask);
    getControllerProxy()->setMaskMode(MaskModeType::MaskNone);
    if (rebuildProducer) {
        buildBackgroundedProducer(position());
        loadQmlScene(SceneType::MonitorSceneDefault);
    }
    m_maskOpacity.reset();
    m_maskInvert.reset();
}

void Monitor::updatePreviewMask()
{
    if (!m_maskOpacity) {
        return;
    }
    m_maskInvert->set("disable", !getControllerProxy()->maskInverted());
    int opacity = getControllerProxy()->maskOpacity();
    const QString opacityString = QStringLiteral("0=0 0 100% 100% %1").arg(opacity / 100.);
    m_maskOpacity->set("rect", opacityString.toUtf8().constData());
    refreshMonitor();
}

void Monitor::applyTimecodeDisplayStyling()
{
    bool isActive = m_monitorManager->isActive(m_id);
    m_toolbar->setOption("activeMonitor", isActive);
    Q_EMIT getControllerProxy() -> activeMonitorChanged();
}

void Monitor::updatePowerManagement()
{
    if (m_playAction->isActive()) {
        pCore->window()->mPowerInterface.setPreventDim(true);
    } else {
        pCore->window()->mPowerInterface.setPreventDim(false);
    }
}

void Monitor::slotCreateRangeMarkerFromZone()
{
    if (!slotActivateMonitor()) {
        return;
    }

    QPoint currentZone = m_glMonitor->getControllerProxy()->zone();
    if (currentZone.x() < 0 || currentZone.y() <= 0 || currentZone.x() >= currentZone.y()) {
        pCore->displayMessage(i18n("No valid zone defined. Please set in/out points first."), ErrorMessage);
        return;
    }

    // Create a temporary marker for the dialog
    GenTime startPos(currentZone.x(), pCore->getCurrentFps());
    GenTime duration(currentZone.y() - currentZone.x(), pCore->getCurrentFps());
    CommentedTime tempMarker(startPos, QString(), WunjoSettings::default_marker_type(), duration);

    // Show marker dialog to get user input
    MarkerDialog dialog(nullptr, tempMarker, i18n("Create Range Marker from Zone"), MarkerDialog::Mode::Zone, m_workspace->ownerWindow());

    if (dialog.exec()) {
        const auto &newMarker = dialog.marker();
        bool success = m_glMonitor->getControllerProxy()->createRangeMarkerFromZone(newMarker.comment(), newMarker.markerType());
        if (success) {
            dialog.rememberDefaultCategory();
            pCore->displayMessage(i18n("Range marker created from zone"), InformationMessage);
        } else {
            pCore->displayMessage(i18n("Failed to create range marker from zone"), ErrorMessage);
        }
    }
}

void Monitor::slotCreateRangeMarkerFromZoneQuick()
{
    if (!slotActivateMonitor()) {
        return;
    }

    QPoint currentZone = m_glMonitor->getControllerProxy()->zone();
    if (currentZone.x() < 0 || currentZone.y() <= 0 || currentZone.x() >= currentZone.y()) {
        pCore->displayMessage(i18n("No valid zone defined. Please set in/out points first."), ErrorMessage);
        return;
    }

    bool success = m_glMonitor->getControllerProxy()->createRangeMarkerFromZone();
    if (success) {
        pCore->displayMessage(i18n("Range marker created from zone"), InformationMessage);
    } else {
        pCore->displayMessage(i18n("Failed to create range marker from zone"), ErrorMessage);
    }
}

void Monitor::markAudioDirty(bool dirty)
{
    m_glMonitor->getControllerProxy()->setAudioSynced(!dirty);
}

void Monitor::rebuildAudio(int cid)
{
    if (cid == m_controller->clipId().toInt()) {
        m_controller->discardAudioThumb(true);
    }
}
