/*
    SPDX-FileCopyrightText: 2007 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "layouts/editorcommands.h"
#include "widgets/quickmenu.h"
#include "dialogs/taskprogress.h"
#include "mainwindow.h"
#include "dialogs/userprompt.h"
#include "assets/assetpanel.hpp"
#include "widgets/stackquickview.hpp"
#include "audiomixer/mixermanager.hpp"
#include "bin/clipcreator.hpp"
#include "bin/generators/generators.h"
#include "bin/mediabrowser.h"
#include "bin/model/subtitlemodel.hpp"
#include "bin/projectclip.h"
#include "bin/projectfolder.h"
#include "bin/projectitemmodel.h"
#include "ai/facedatastore.h"
#include "jobs/facedetecttask.h"
#include "chat/chatwidget.h"
#include "core.h"
#include "dialogs/exportguidesdialog.h"
#include "dialogs/markerdialog.h"
#include "theme.h"
#include "dialogs/clipcreationdialog.h"
#include "project/dialogs/clipjobsettings.h"
#include "dialogs/renderwidget.h"
#include "dialogs/settings/wunjosettingsdialog.h"
#include "dialogs/subtitleedit.h"
#include "dialogs/wizard.h"
#include "doc/docundostack.hpp"
#include "doc/wunjodoc.h"
#include "effects/effectbasket.h"
#include "assets/assetlist/model/assettreemodel.hpp"
#include "effects/effectlist/view/effectlistwidget.hpp"
#include "effects/effectsrepository.hpp"
#include "effects/effectstack/model/effectstackmodel.hpp"
#include "jobs/customjobtask.h"
#include "jobs/scenesplittask.h"
#include "jobs/speedtask.h"
#include "jobs/stabilizetask.h"
#include "jobs/transcodetask.h"
#include "layouts/editorshell.h"
#include <QQuickWindow>
#include "wunjosettings.h"
#include <QShortcut>
#include "layouts/layoutmanagement.h"
#include "library/librarywidget.h"
#include "render/renderserver.h"


// #include "wunjo_debug.h"

#include "dialogs/textbasededit.h"
#include "dialogs/timeremap.h"
#include "monitor/editortoolbar.h"
#include "filefilter.h"
#include "lib/localeHandling.h"
#include "mltcontroller/clipcontroller.h"
#include "monitor/monitor.h"
#include "monitor/monitormanager.h"
#include "plugins/pluginmanager.h"
#include "scripting/scriptingserver.h"
#include "monitor/scopes/audiographspectrum.h"
#include "onlineresources/resourceservice.hpp"
#include "plugins/spendguard.h"
#include "onlineresources/resourcewidget.hpp"
#include "profiles/profilemodel.hpp"
#include "profiles/profilerepository.hpp"
#include "project/dialogs/transcodesession.h"
#include "project/dialogs/archivecontroller.h"
#include "project/dialogs/projectdialog.h"
#include "project/dialogs/guideslist.h"
#include "project/dialogs/projectsettings.h"
#include "project/dialogs/cachemanager.h"
#include "project/dialogs/projectcache.h"
#include "project/projectmanager.h"
#include "scopes/scopemanager.h"
#include "timeline2/view/timelinecontroller.h"
#include "timeline2/view/timelinetabs.hpp"
#include "timeline2/view/timelinewidget.h"
#include "transitions/transitionlist/view/transitionlistwidget.hpp"
#include "transitions/transitionsrepository.hpp"
#include "layouts/workspacepanels.h"
#include "motion/motionworkspace.h"
#include "scene3d/sceneworkspace.h"
#include "widgets/quickpanel.h"
#include "statusmessages.h"
#include "utils/qstringutils.h"
#include "widgets/rendertask.h"
#include <config-wunjo.h>

#ifdef USE_JOGSHUTTLE
#include "jogshuttle/jogmanager.h"
#endif

#include <kddockwidgets/Config.h>
#include <kddockwidgets/core/FloatingWindow.h>
#include <kddockwidgets/core/MainWindow.h>

#include <KAboutData>
#include <KActionCollection>
#include <KColorScheme>
#include <KCoreAddons>
#include <KDualAction>
#include "layouts/commandlayout.h"
#include "layouts/commandfile.h"
#include "layouts/commandsettings.h"
#include "layouts/editordialogs.h"
#include <QSessionManager>
#include <KIconEffect>
#include <KIconLoader>
#include <KIconTheme>
#include <KLocalizedString>
#include <KNotification>
#include <KRecentDirs>

#include <KStandardAction>

#include <KConfigGroup>
#include <QApplication>
#include <QStyle>
#include <QAction>
#include <QClipboard>
#include <QCollator>
#include <QDesktopServices>
#include "project/dialogs/filepicker.h"
#include <QFontDatabase>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QActionGroup>
#include "widgets/menumodel.h"
#include <QPixmap>
#include <QPixmapCache>
#include <QEventLoop>
#include <QQuickView>
#include "widgets/quickpanel.h"
#include <QScreen>
#include <QStandardPaths>
#include <QTimer>
#include <QUndoGroup>
#include <QtConcurrent/QtConcurrentRun>

static const char version[] = WUNJO_VERSION;
namespace Mlt {
class Producer;
}

QMap<QString, QImage> MainWindow::m_lumacache;
QMap<QString, QStringList> MainWindow::m_lumaFiles;
KIO::filesize_t m_totalCacheSize = 0;
int m_totalCacheJobs = 0;

static void reloadEffectMenu(const AssetTreeModel &tree, MenuModel *effectsMenu, KActionCategory *effectActions)
{
    effectsMenu->clear();
    for (int row = 0; row < tree.rowCount(); ++row) {
        const auto category = tree.index(row, 0);
        const int count = tree.rowCount(category);
        if (count == 0) {
            continue;
        }
        auto *menu = effectsMenu->addMenu(category.data(AssetTreeModel::NameRole).toString());
        for (int i = 0; i < count; ++i) {
            const auto effect = tree.index(i, 0, category);
            const auto id = effect.data(AssetTreeModel::IdRole).toString();
            auto *action = menu->addAction(i18n(effect.data(AssetTreeModel::NameRole).toString().toUtf8().constData()));
            action->setData(id);
            effectActions->addAction(QStringLiteral("effect_") + id, action);
        }
    }
}

KActionCollection *MainWindow::actionCollection() const
{
    return m_commands.actionCollection();
}

MainWindow::MainWindow(EditorCommands &commands)
    : QObject(nullptr)
    , m_commands(commands)
    , m_activeTool(ToolType::SelectTool)
    , m_mousePosition(0)
    , m_effectBasket(nullptr)
{
    auto *find = new QAction(i18nd("kxmlgui6", "Find Action…"), this);
    m_commands.add(QStringLiteral("open_kcommand_bar"), find, QKeySequence(Qt::CTRL | Qt::ALT | Qt::Key_I));
    auto flags = KDDockWidgets::Config::self().flags();
    flags |= KDDockWidgets::Config::Flag_HideTitleBarWhenTabsVisible;
    flags |= KDDockWidgets::Config::Flag_AllowReorderTabs;
    flags |= KDDockWidgets::Config::Flag_TitleBarShowAutoHide;

    KDDockWidgets::Config::self().setFlags(flags);
    KDDockWidgets::Core::FloatingWindow::s_windowFlagsOverride = Qt::Tool;

    // Keep the default spacing equal to the separator thickness. A smaller
    // gap lets splitters cover the edges and hit targets of both neighbours.
    EditorShell::configureDocks();
    if (WunjoSettings::tabposition() == 1) {
        KDDockWidgets::Config::self().setTabsAtBottom(true);
    }
    m_shell = new EditorShell(this);
    connect(editorWindow(), &QWindow::windowStateChanged, this, [](Qt::WindowState state) {
        if (state == Qt::WindowMinimized && pCore->monitorManager()) {
            pCore->monitorManager()->pauseActiveMonitor();
        }
    });
#if QT_CONFIG(sessionmanager)
    connect(qApp, &QGuiApplication::saveStateRequest, this, [this](QSessionManager &session) {
        m_shell->saveGeometry();
        if (auto *doc = pCore->currentDoc(); doc && doc->url().isLocalFile()) {
            session.setRestartCommand({QCoreApplication::applicationFilePath(), doc->url().toLocalFile()});
        }
    });
#endif
    mainDockWindow = m_shell->area();
}

QWindow *MainWindow::editorWindow() const
{
    return m_shell->window();
}

MenuModel *MainWindow::commandMenu(const QString &name) const
{
    return m_layout ? m_layout->menu(name) : nullptr;
}

void MainWindow::setWindowTitle(const QString &title)
{
    auto caption = title;
    const auto *document = pCore->currentDoc();
    caption.replace(QStringLiteral("[*]"), document && document->isModified() ? QStringLiteral("*") : QString());
    editorWindow()->setTitle(caption);
}

void MainWindow::plugActionList(const QString &name, const QList<QAction *> &actions)
{
    m_layout->setList(name, actions);
}

void MainWindow::unplugActionList(const QString &name)
{
    m_layout->setList(name, {});
}

void MainWindow::showEditor()
{
    editorWindow()->show();
}

void MainWindow::init()
{
    // Handle communication with the renderer app
    new RenderServer(this);

    // The scripting API the assistant drives the editor through: every
    // Q_SCRIPTABLE slot of this window, served over a local socket. This was
    // D-Bus, which exists on Linux and not on the other two platforms the
    // application is going to; the socket is the same set of methods reached
    // the same way, and the render process already talks to us over one.
    m_scriptingServer = new ScriptingServer(this, this);
    m_scriptingServer->start();


    QString defaultProfile = WunjoSettings::default_profile();

    pCore->setCurrentProfile(defaultProfile.isEmpty() ? ProjectManager::getDefaultProjectFormat() : defaultProfile);
    m_commandStack = new QUndoGroup();

    // If using a custom profile, make sure the file exists or fallback to default
    QString currentProfilePath = pCore->getCurrentProfile()->path();
    if (currentProfilePath.startsWith(QLatin1Char('/')) && !QFile::exists(currentProfilePath)) {
        Prompt::error(editorWindow(), i18n("Cannot find your default profile, switching to ATSC 1080p 25"));
        pCore->setCurrentProfile(QStringLiteral("atsc_1080p_25"));
        WunjoSettings::setDefault_profile(QStringLiteral("atsc_1080p_25"));
    }

    // Disable movit until it's stable
    m_gpuAllowed = false;
    WunjoSettings::setGpu_accel(false);

    // m_gpuAllowed = EffectsRepository::get()->hasInternalEffect(QStringLiteral("glsl.manager"));
    mainDockWindow->show();

    connect(m_shell->window(), SIGNAL(escapePressed()), this, SLOT(slotRemoveFocus()));

    setupActions();
    auto *layoutManager = new LayoutManagement(this);
    connect(pCore.get(), &Core::loadLayoutById, layoutManager, &LayoutManagement::slotLoadLayoutById, Qt::DirectConnection);
    connect(pCore.get(), &Core::loadLayoutFromData, layoutManager, &LayoutManagement::slotLoadLayoutFromData, Qt::DirectConnection);
    connect(pCore.get(), &Core::adjustLayoutToDar, layoutManager, &LayoutManagement::adjustLayoutToDar, Qt::DirectConnection);
    pCore->buildDocks();

    m_clipMonitor = new Monitor(Wunjo::ClipMonitor, pCore->monitorManager(), this);
    connect(m_clipMonitor, &Monitor::addMarker, this, &MainWindow::slotAddMarkerGuideQuickly);
    connect(m_clipMonitor, &Monitor::addMarker, this, &MainWindow::slotAddMarkerWithCategory);
    connect(m_clipMonitor, &Monitor::deleteMarker, this, &MainWindow::slotDeleteClipMarker);
    connect(m_clipMonitor, &Monitor::seekToPreviousSnap, this, &MainWindow::slotSnapRewind);
    connect(m_clipMonitor, &Monitor::seekToNextSnap, this, &MainWindow::slotSnapForward);
    connect(m_clipMonitor, &Monitor::passKeyPress, this, &MainWindow::triggerKey);

    m_projectMonitor = new Monitor(Wunjo::ProjectMonitor, pCore->monitorManager(), this);
    connect(m_projectMonitor, &Monitor::passKeyPress, this, &MainWindow::triggerKey);
    connect(m_projectMonitor, &Monitor::addMarker, this, &MainWindow::slotAddMarkerGuideQuickly);
    connect(m_projectMonitor, &Monitor::addMarker, this, &MainWindow::slotAddMarkerWithCategory);
    connect(m_projectMonitor, &Monitor::deleteMarker, this, &MainWindow::slotDeleteGuide);
    connect(m_projectMonitor, &Monitor::seekToPreviousSnap, this, &MainWindow::slotSnapRewind);
    connect(m_projectMonitor, &Monitor::seekToNextSnap, this, &MainWindow::slotSnapForward);
    connect(m_loopClip, &QAction::triggered, this, [&]() {
        std::pair<int, int> inOut = getCurrentTimeline()->controller()->selectionInOut();
        m_projectMonitor->slotLoopClip(inOut);
    });
    editorWindow()->installEventFilter(this);
    pCore->monitorManager()->initMonitors(m_clipMonitor, m_projectMonitor);

    m_timelineTabs = new TimelineTabs(EditorWorkspace::panelParent(this));
    auto *toolbarSlot = m_timelineTabs->rootObject()->findChild<QQuickItem *>(QStringLiteral("timelineToolbar"));
    auto *timelineTools = new EditorToolBar(toolbarSlot);
    timelineTools->setOption("sequenceTabs", QVariant::fromValue(m_timelineTabs));
    connect(m_timelineTabs->rootObject(), SIGNAL(toolbarMenuRequested(QPointF)), this, SLOT(showTimelineToolbarMenu(QPointF)));

    const QSize firstWindowSize(mainDockWindow->width(), mainDockWindow->height());
    m_timelineDock = addDock(i18n("Timeline"), QStringLiteral("timeline"), EditorWorkspace::surface(m_timelineTabs), KDDockWidgets::Location_OnBottom, nullptr);

    // Project bin
    m_projectBinDock = addDock(i18n("Project Bin"), QStringLiteral("project_bin"), EditorWorkspace::surface(pCore->bin()), KDDockWidgets::Location_OnTop, m_timelineDock);

    auto dockLib = addDock(i18n("Library"), QStringLiteral("library"), EditorWorkspace::surface(pCore->library()), KDDockWidgets::Location_OnRight);
    dockLib->close();

    auto dockSubs = addDock(i18n("Subtitles"), QStringLiteral("subtitles"), EditorWorkspace::surface(pCore->subtitleWidget()), KDDockWidgets::Location_OnRight);
    dockSubs->close();

    auto dockText = addDock(i18n("Speech Editor"), QStringLiteral("textedit"), EditorWorkspace::surface(pCore->textEditWidget()), KDDockWidgets::Location_OnRight);
    dockText->close();

    auto dockRemap = addDock(i18n("Time Remapping"), QStringLiteral("timeremap"), EditorWorkspace::surface(pCore->timeRemapWidget()), KDDockWidgets::Location_OnRight);
    dockRemap->close();

    connect(pCore.get(), &Core::remapClip, this, [&, dockRemap](int id) {
        if (id > -1) {
            dockRemap->open();
            dockRemap->setAsCurrentTab();
        }
        pCore->timeRemapWidget()->selectedClip(id, pCore->currentTimelineId());
    });

    auto dockGuides = addDock(i18n("Markers"), QStringLiteral("markers"), EditorWorkspace::surface(pCore->guidesList()), KDDockWidgets::Location_OnRight);
    dockGuides->close();

    // Audio record action
    QAction *recAudio = new QAction(QIcon::fromTheme(QStringLiteral("media-record")), i18n("Record"), this);
    m_commands.add(QStringLiteral("audio_record"), recAudio, Qt::Key_R);
    connect(recAudio, &QAction::triggered, [&]() {
        if (pCore->isMediaMonitoring() || pCore->isMediaCapturing()) {
            getCurrentTimeline()->controller()->switchRecording();
        } else {
            pCore->displayMessage(i18n("Enable audio monitoring from the Mixer to record"), ErrorMessage);
        }
    });

    // Screengrab record action
    QAction *recAction = m_clipMonitor->recAction();
    m_commands.add(QStringLiteral("screengrab_record"), recAction);
    QAction *recConfig = new QAction(QIcon::fromTheme(QStringLiteral("configure")), i18n("Configure Recording"), this);
    auto *grabWidget = WorkspacePanels::screenGrab(EditorWorkspace::panelParent(this), *recAction, *recConfig);
    connect(grabWidget->rootObject(), SIGNAL(selectScreen(int)), m_clipMonitor, SLOT(slotSetScreen(int)));
    connect(recConfig, &QAction::triggered, [&]() { Q_EMIT pCore->showConfigDialog(Wunjo::PageCapture, 0); });
    auto screenGrabDock = addDock(i18n("Screen Grab"), QStringLiteral("screengrab"), EditorWorkspace::surface(grabWidget));
    screenGrabDock->close();

    // Sequence actions
    QAction *nextSequence = new QAction(QIcon::fromTheme(QStringLiteral("go-next")), i18n("Switch to next Sequence"), this);
    m_commands.add(QStringLiteral("sequence_next"), nextSequence, QKeySequence::NextChild);
    connect(nextSequence, &QAction::triggered, m_timelineTabs, &TimelineTabs::slotNextSequence);

    QAction *prevSequence = new QAction(QIcon::fromTheme(QStringLiteral("go-previous")), i18n("Switch to previous Sequence"), this);
    m_commands.add(QStringLiteral("sequence_previous"), prevSequence, QKeySequence::PreviousChild);
    connect(prevSequence, &QAction::triggered, m_timelineTabs, &TimelineTabs::slotPreviousSequence);

    // Audio spectrum scope
    m_audioSpectrum = new AudioGraphSpectrum(pCore->monitorManager(), EditorWorkspace::panelParent(this));
    auto spectrumDock = addDock(i18n("Audio Spectrum"), QStringLiteral("audiospectrum"), EditorWorkspace::surface(m_audioSpectrum));
    connect(spectrumDock, &EditorDock::isOpenChanged, this, [&](bool visible) { m_audioSpectrum->dockVisible(visible); });
    spectrumDock->close();

    // Add monitors here to keep them at the right of the window
    auto *clipSurface = EditorWorkspace::surface(m_clipMonitor->workspace());
    auto *projectSurface = EditorWorkspace::surface(m_projectMonitor->workspace());
    m_clipMonitorDock = addDock(i18n("Clip Monitor"), QStringLiteral("clipmonitor"), clipSurface, KDDockWidgets::Location_OnRight, m_projectBinDock);
    auto *binPanel = pCore->bin()->rootObject();
    binPanel->setProperty("monitor", QVariant::fromValue(m_clipMonitor->workspace()->rootObject()));
    binPanel->setProperty("expandCommand", QVariant::fromValue(m_commands.action(QStringLiteral("raise_clipmonitor"))));
    m_projectMonitorDock = addDock(i18n("Project Monitor"), QStringLiteral("projectmonitor"), projectSurface, KDDockWidgets::Location_OnRight, m_clipMonitorDock);

    m_clipMonitorDock->addDockWidgetAsTab(dockLib);
    pCore->bin()->buildPropertiesDock(m_clipMonitorDock);
    m_projectMonitorDock->addDockWidgetAsTab(dockText);
    // Notes widget
    pCore->projectManager()->buildNotesWidget(m_projectMonitorDock);
    // Raise monitors
    m_clipMonitorDock->setAsCurrentTab();
    m_projectMonitorDock->setAsCurrentTab();

    // Media browser widget
    auto clipDockWidget = addDock(i18n("Media Browser"), QStringLiteral("media_browser"), EditorWorkspace::surface(pCore->mediaBrowser()));
    clipDockWidget->close();

    // Online resources widget
    m_resourceService = new ResourceService(this);
    connect(m_resourceService, &ResourceService::addLicenseInfo, this, &MainWindow::slotAddTextNote);
    m_onlineResources = new ResourceWidget(EditorWorkspace::panelParent(this));
    m_onlineResources->setService(m_resourceService);
    m_onlineResourcesDock = addDock(i18n("Online Resources"), QStringLiteral("onlineresources"), EditorWorkspace::surface(m_onlineResources));
    m_onlineResourcesDock->close();
    connect(m_onlineResources, &ResourceWidget::previewClip, this, [&](const QString &path, const QString &title) {
        m_clipMonitor->slotPreviewResource(path, title);
        m_clipMonitorDock->open();
        m_clipMonitorDock->setAsCurrentTab();
    });

    connect(m_onlineResources, &ResourceWidget::addClip, this, &MainWindow::slotAddProjectClip);
    connect(m_onlineResources, &ResourceWidget::addLicenseInfo, this, &MainWindow::slotAddTextNote);

    const QSize stackSize(firstWindowSize.width() * 0.3, 0);
    m_effectStackDock = addDock(i18n("Effect/Composition Stack"), QStringLiteral("effect_stack"), EditorWorkspace::surface(new StackQuickView(m_assetPanel, EditorWorkspace::panelParent(this))),
                                KDDockWidgets::Location_OnRight, m_timelineDock, stackSize);
    connect(pCore.get(), &Core::requestShowBinEffectStack, m_assetPanel, &AssetPanel::showEffectStack, Qt::QueuedConnection);
    connect(m_assetPanel, &AssetPanel::doSplitEffect, m_projectMonitor, &Monitor::slotSwitchCompare);
    connect(m_assetPanel, &AssetPanel::doSplitBinEffect, m_clipMonitor, &Monitor::slotSwitchCompare);
    connect(m_assetPanel, &AssetPanel::switchCurrentComposition, this,
            [&](int cid, const QString &compositionId) { getCurrentTimeline()->model()->switchComposition(cid, compositionId); });
    connect(pCore->bin(), &Bin::updateTabName, m_timelineTabs, &TimelineTabs::renameTab);
    connect(m_timelineTabs, &TimelineTabs::showMixModel, this, [&](int cid, std::shared_ptr<AssetParameterModel> model, bool refreshOnly) {
        m_assetPanel->showMix(cid, model, refreshOnly);
        if (m_effectStackDock->asDockWidgetController()->isTabbed() && m_effectStackDock->parent() == m_timelineDock->parent()) {
            // Don't raise if tabbed with timeline
            return;
        }
        if (WunjoSettings::raisepropsmixes()) {
            m_effectStackDock->setAsCurrentTab();
        }
    });
    connect(m_timelineTabs, &TimelineTabs::showTransitionModel, this, [&](int tid, std::shared_ptr<AssetParameterModel> model) {
        m_assetPanel->showTransition(tid, model);
        if (m_effectStackDock->asDockWidgetController()->isTabbed() && m_effectStackDock->parent() == m_timelineDock->parent()) {
            // Don't raise if tabbed with timeline
            return;
        }
        if (WunjoSettings::raisepropscompositions()) {
            m_effectStackDock->setAsCurrentTab();
        }
    });
    connect(m_timelineTabs, &TimelineTabs::showItemEffectStack, this,
            [&](const QString &clipName, std::shared_ptr<EffectStackModel> model, QSize size, bool showKeyframes) {
                if (model == nullptr && m_assetPanel->effectStackOwner().type == WunjoObjectType::BinClip) {
                    // Effect stask is currently displaying a bin clip, do nothing
                    return;
                }
                m_assetPanel->showEffectStack(clipName, model, size, showKeyframes);
                if (m_effectStackDock->asDockWidgetController()->isTabbed() && m_effectStackDock->parent() == m_timelineDock->parent()) {
                    // Don't raise if tabbed with timeline
                    return;
                }
                bool isClip = model && model->getOwnerId().type == WunjoObjectType::TimelineClip;
                bool isTrack = model && model->getOwnerId().type == WunjoObjectType::TimelineTrack;
                // Keep contextual chat commands on screen for ordinary clip selection.
                if (isClip && m_chatWidget && m_chatWidget->rootObject()->property("inspecting").toBool()) {
                    return;
                }
                if ((isClip && WunjoSettings::raisepropsclips()) || (isTrack && WunjoSettings::raisepropstracks())) {
                    m_effectStackDock->setAsCurrentTab();
                }
            });

    connect(m_timelineTabs, &TimelineTabs::updateAssetPosition, m_assetPanel, &AssetPanel::updateAssetPosition);

    connect(m_timelineTabs, &TimelineTabs::showSubtitle, this, [&, dockSubs](int id) {
        if (id > -1) {
            dockSubs->open();
            dockSubs->setAsCurrentTab();
        }
        pCore->subtitleWidget()->setActiveSubtitle(id);
    });

    connect(pCore.get(), &Core::finalizeRecording, this, [this](const QUuid uuid, const QString &filename) {
        auto timeline = getTimeline(uuid);
        if (timeline) {
            timeline->controller()->finishRecording(filename);
        }
    });

    connect(m_timelineTabs, &TimelineTabs::updateZoom, this, &MainWindow::updateZoomSlider);
    connect(this, &MainWindow::clearAssetPanel, m_assetPanel, &AssetPanel::clearAssetPanel, Qt::DirectConnection);
    connect(this, &MainWindow::assetPanelWarning, m_assetPanel, &AssetPanel::assetPanelWarning);
    connect(m_assetPanel, &AssetPanel::seekToPos, this, [this](int pos) {
        ObjectId oId = m_assetPanel->effectStackOwner();
        switch (oId.type) {
        case WunjoObjectType::TimelineTrack:
        case WunjoObjectType::TimelineClip:
        case WunjoObjectType::TimelineComposition:
        case WunjoObjectType::Master:
        case WunjoObjectType::TimelineMix:
            m_projectMonitor->requestSeek(pos);
            break;
        case WunjoObjectType::BinClip:
            m_clipMonitor->requestSeek(pos);
            break;
        default:
            qDebug() << "ERROR unhandled object type";
            break;
        }
    });

    // Assets filter options
    QAction *includeList = new QAction(QIcon::fromTheme(QStringLiteral("games-solve")), i18n("Only show reviewed items"), this);
    includeList->setCheckable(true);
    includeList->setChecked(WunjoSettings::enableAssetsIncludeList());
    // 10 bit support
    QAction *tenBit = new QAction(QIcon::fromTheme(QStringLiteral("colormanagement")), i18n("Only show 10 bit compatible items"), this);
    tenBit->setCheckable(true);
    tenBit->setChecked(WunjoSettings::tenbitpipeline());

    m_effectList2 = new EffectListWidget(includeList, tenBit, this);
    connect(m_effectList2, &EffectListWidget::activateAsset, pCore->projectManager(), &ProjectManager::activateAsset);
    connect(m_assetPanel, &AssetPanel::reloadEffect, m_effectList2, &EffectListWidget::reloadCustomEffect);
    // Installing or removing a plugin adds or drops the effects it brings
    connect(&PluginManager::instance(), &PluginManager::pluginEffectsChanged, this, &MainWindow::slotUpdatePluginEffects);
    // Wait until the plugin has added its entire set and released the model lock.
    // Only the active effect should surface, never an intermediate helper or a stale clip.
    connect(&PluginManager::instance(), &PluginManager::clipEffectAdded, this, [this](const QPersistentModelIndex &effect) {
        const auto *stack = qobject_cast<const EffectStackModel *>(effect.model());
        if (!effect.isValid() || !stack || stack->getActiveEffect() != effect.row() || !pCore->currentDoc() || pCore->currentDoc()->closing) {
            return;
        }
        const auto owner = stack->getOwnerId();
        auto *timeline = getCurrentTimeline();
        if (!timeline || timeline->getUuid() != owner.uuid || !timeline->model()->isClip(owner.itemId)
            || timeline->model()->getClipEffectStackModel(owner.itemId).get() != stack) {
            return;
        }
        timeline->controller()->showAsset(owner.itemId);
        if (m_assetPanel->revealPluginEffect(owner, effect.row())) {
            m_effectStackDock->open();
            m_effectStackDock->setAsCurrentTab();
        }
    }, Qt::QueuedConnection);
    m_effectListDock = addDock(i18n("Effects"), QStringLiteral("effect_list"), EditorWorkspace::surface(new StackQuickView(m_effectList2, EditorWorkspace::panelParent(this))),
                               KDDockWidgets::Location_None, m_projectBinDock);

    m_compositionList = new TransitionListWidget(includeList, tenBit, this);
    m_compositionListDock = addDock(i18n("Compositions"), QStringLiteral("transition_list"), EditorWorkspace::surface(new StackQuickView(m_compositionList, EditorWorkspace::panelParent(this))),
                                    KDDockWidgets::Location_None, m_projectBinDock);

    // Clear history action
    QAction *cleanHistory = new QAction(QIcon::fromTheme(QStringLiteral("edit-clear-history")), i18n("Clear Undo History"), this);
    m_commands.add(QStringLiteral("clear_undo_history"), cleanHistory);
    connect(cleanHistory, &QAction::triggered, this, [this]() {
        if (Prompt::confirm(editorWindow(), i18n("This will clear all undo history, you will not be able to undo any previous action.")) !=
            Prompt::Primary) {
            return;
        }
        QList<QUndoStack *> stacks = m_commandStack->stacks();
        for (auto &s : stacks) {
            s->clear();
        }
    });

    auto *undoView = WorkspacePanels::undoHistory(EditorWorkspace::panelParent(this), *m_commandStack, *cleanHistory);
    m_undoViewDock = addDock(i18n("Undo History"), QStringLiteral("undo_history"), EditorWorkspace::surface(undoView), KDDockWidgets::Location_None, m_projectBinDock);

    // Assistant chat (UI skeleton; the Claude/MCP backend plugs in later)
    m_chatWidget = new ChatWidget(EditorWorkspace::panelParent(this));
    m_chatWidget->rootObject()->setProperty("projectMonitor", QVariant::fromValue(m_projectMonitor->workspace()->rootObject()));
    m_chatWidget->rootObject()->setProperty("binPanel", QVariant::fromValue(binPanel));
    m_assetPanel->setField("effectList", QVariant::fromValue(m_commands.action(QStringLiteral("raise_effect_list"))));
    m_spendGuard = new SpendGuard(editorWindow());
    m_chatWidget->setSpendGuard(m_spendGuard);
    m_chatDock = addDock(i18n("Chat"), QStringLiteral("chat"), EditorWorkspace::surface(m_chatWidget), KDDockWidgets::Location_None, m_projectBinDock);

    const auto addWorkspacePanel = [this, layoutManager](const QString &id, const QString &title) {
        auto *surface = static_cast<QQuickItem *>(EditorWorkspace::panelParent(this));
        surface->setClip(true);
        if (id == QLatin1String("scene3d_preview")) {
            m_scenePanel = new QuickPanel(Core::sharedQmlEngine(), surface);
            m_scenePanel->loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("ScenePanel"));
        } else {
            m_motionSurfaces.insert(id, QVariant::fromValue(surface));
        }
        auto *dock = addDock(title, id, surface, KDDockWidgets::Location_None, m_projectBinDock);
        dock->close();
        // Older layouts do not list these docks. KDDockWidgets would float
        // those missing panels on restore. Explicitly listed docks reopen.
        connect(layoutManager, &LayoutManagement::aboutToRestore, dock, [dock] { dock->close(); });
    };
    addWorkspacePanel(QStringLiteral("scene3d_preview"), i18n("3D Scene"));
    addWorkspacePanel(QStringLiteral("motion_scenes"), i18n("Motion Compositions"));
    addWorkspacePanel(QStringLiteral("motion_files"), i18n("Motion Files"));
    addWorkspacePanel(QStringLiteral("motion_preview"), i18n("Motion Preview"));
    addWorkspacePanel(QStringLiteral("motion_code"), i18n("Motion Code"));
    addWorkspacePanel(QStringLiteral("motion_parameters"), i18n("Motion Parameters"));
    const auto updateChatLayout = [this, layoutManager] {
        auto *chat = m_chatWidget->rootObject();
        const auto layout = layoutManager->property("currentLayout").toString();
        if (auto *doc = pCore->currentDoc()) {
            if (auto *workspace = doc->findChild<MotionWorkspace *>(Qt::FindDirectChildrenOnly)) {
                workspace->setEditing(layout == QStringLiteral("editing"));
            }
        }
        pCore->bin()->rootObject()->setProperty("sceneMode", layout == QStringLiteral("scene3d"));
        const bool creationLayout = layout == QStringLiteral("motion") || layout == QStringLiteral("scene3d");
        chat->setProperty("workspaceMode", creationLayout ? layout : QString());
    };
    connect(layoutManager, &LayoutManagement::currentLayoutChanged, m_chatWidget, updateChatLayout);
    updateChatLayout();

    connect(m_commandStack, &QUndoGroup::cleanChanged, [this, cleanHistory](bool isClean) {
        m_saveAction->setDisabled(isClean);
        cleanHistory->setDisabled(isClean);
    });

    // Switch title bars
    auto switchAction = new QAction(i18n("Show Title Bars"), this);
    switchAction->setCheckable(true);
    switchAction->setChecked(WunjoSettings::showtitlebars());
    m_commands.add(QStringLiteral("show_titlebars"), switchAction);
    connect(switchAction, &QAction::triggered, this, [](bool checked) {
        WunjoSettings::setShowtitlebars(checked);
        Q_EMIT pCore->hideBars(!checked);
    });
    connect(pCore.get(), &Core::switchTitleBars, this, [switchAction]() { switchAction->trigger(); });

    // [Wunjo] Theme menu — replaces the framework application-style (Breeze/Fusion)
    // chooser. Two brand themes (dark default / light) + a primary accent color,
    // all driving WunjoTheme. Occupies the "styles_menu" slot in the Settings menu.
    auto *themeMenu = new MenuModel(i18n("Theme"), this);
    themeMenu->menuAction()->setIcon(QIcon::fromTheme(QStringLiteral("color-picker")));
    auto *themeGroup = new QActionGroup(this);
    QAction *darkAction = themeMenu->addAction(i18n("Dark (default)"));
    QAction *lightAction = themeMenu->addAction(i18n("Light"));
    for (QAction *a : {darkAction, lightAction}) {
        a->setCheckable(true);
        a->setActionGroup(themeGroup);
    }
    darkAction->setChecked(WunjoTheme::instance()->isDark());
    lightAction->setChecked(!WunjoTheme::instance()->isDark());
    connect(darkAction, &QAction::triggered, this, []() { WunjoTheme::instance()->setDark(true); });
    connect(lightAction, &QAction::triggered, this, []() { WunjoTheme::instance()->setDark(false); });
    connect(WunjoTheme::instance(), &WunjoTheme::themeChanged, this, [darkAction, lightAction](bool dark) {
        darkAction->setChecked(dark);
        lightAction->setChecked(!dark);
    });

    themeMenu->addSeparator();
    MenuModel *colorMenu = themeMenu->addMenu(i18n("Primary Color"));
    struct ThemeSwatch
    {
        const char *name;
        QColor color;
    };
    const QList<ThemeSwatch> themeSwatches = {
        {"Mint", QColor(0xC8, 0xED, 0xD2)},  {"Blue", QColor(0x3B, 0x82, 0xF6)},  {"Purple", QColor(0x8B, 0x5C, 0xF6)},
        {"Pink", QColor(0xEC, 0x48, 0x99)},  {"Green", QColor(0x12, 0xAA, 0x61)}, {"Orange", QColor(0xF9, 0x73, 0x16)},
        {"Red", QColor(0xFF, 0x30, 0x49)},
    };
    for (const ThemeSwatch &s : themeSwatches) {
        QPixmap pix(16, 16);
        pix.fill(s.color);
        QAction *act = colorMenu->addAction(QIcon(pix), QString::fromLatin1(s.name));
        act->setProperty("swatch", s.color);
        const QColor c = s.color;
        connect(act, &QAction::triggered, this, [c]() { WunjoTheme::instance()->setAccent(c); });
    }
    colorMenu->addSeparator();
    QAction *customColor = colorMenu->addAction(i18n("Custom…"));
    connect(customColor, &QAction::triggered, this, [this]() {
        const QColor c = FilePicker::color(i18n("Primary Color"), WunjoTheme::instance()->accent());
        if (c.isValid()) {
            WunjoTheme::instance()->setAccent(c);
        }
    });

    m_commands.add(QStringLiteral("styles_menu"), themeMenu->menuAction());
    actionCollection()->setShortcutsConfigurable(themeMenu->menuAction(), false);

    m_mixerDock = addDock(i18n("Audio Mixer"), QStringLiteral("mixer"), EditorWorkspace::surface(pCore->mixer()), KDDockWidgets::Location_None, m_effectStackDock);
    actionCollection()->action(QStringLiteral("mixer"))->setWhatsThis(xi18nc("@info:whatsthis", "Toggles the audio mixer panel/widget."));
    QAction *showMixer = new QAction(QIcon::fromTheme(QStringLiteral("view-media-equalizer")), i18n("Audio Mixer"), this);
    showMixer->setCheckable(true);
    m_commands.add(QStringLiteral("audiomixer_button"), showMixer);
    connect(m_mixerDock, &EditorDock::isOpenChanged, this, [&, showMixer](bool visible) {
        pCore->mixer()->connectMixer(visible);
        pCore->audioMixerVisible = visible;
        m_projectMonitor->displayAudioMonitor(m_projectMonitor->isActive());
        showMixer->setChecked(visible);
    });
    connect(showMixer, &QAction::triggered, this, [&]() {
        if (pCore->mixer()->isVisible()) {
            m_mixerDock->close();
        } else {
            m_mixerDock->open();
            m_mixerDock->setAsCurrentTab();
        }
    });

    // Close non-general docks for the initial layout
    // only show important ones
    m_mixerDock->close();
    m_projectBinDock->setAsCurrentTab();

    readOptions();
    if (WunjoSettings::lastCacheCheck().isNull()) {
        // Define a date for first check
        WunjoSettings::setLastCacheCheck(QDateTime::currentDateTime());
    }

    // Build effects menu
    m_effectsMenu = new MenuModel(i18n("Add Effect"), this);
    m_effectActions = new KActionCategory(i18n("Effects"), actionCollection());
    reloadEffectMenu(m_effectList2->effectTree(), m_effectsMenu, m_effectActions);


    m_scopesManager = new ScopeManager(this);

    m_extraActions = new KActionCollection(static_cast<QObject *>(this));

    // Create Effect Basket (dropdown list of favorites)
    m_effectBasket = new EffectBasket(this);
    connect(m_effectBasket, &EffectBasket::activateAsset, pCore->projectManager(), &ProjectManager::activateAsset);
    connect(m_effectList2, &EffectListWidget::reloadFavorites, m_effectBasket, &EffectBasket::slotReloadBasket);
    auto *favorites = new QAction(QIcon::fromTheme(QStringLiteral("favorite")), i18n("Favorite Effects"), this);
    favorites->setWhatsThis(xi18nc("@info:whatsthis", "Click to show a list of favorite effects. Double-click on an effect to add it to the selected clip."));
    m_commands.add(QStringLiteral("favorite_effects"), favorites);
    connect(favorites, &QAction::triggered, this, [this]() {
        QuickMenu::showFavorites(m_timelineTabs->rootObject(), m_effectBasket, QCursor::pos());
    });

    auto registerTask = [this](const QString &id, const QString &title, const QString &icon, int maximum) {
        auto *action = new QAction(this);
        action->setText(title);
        action->setIcon(QIcon::fromTheme(icon));
        auto *task = new RenderTask(action, maximum);
        m_commands.add(id, action);
        return task;
    };
    auto *timelineRender = registerTask(QStringLiteral("project_render_button"),
                                        i18nc("@intoolbar the name of the action to place an export/render button in a toolbar", "Render Button"),
                                        QStringLiteral("wunjo-render"), 100);
    auto *timelinePreview = registerTask(QStringLiteral("timeline_preview_button"), i18n("Timeline Preview"), QStringLiteral("preview-render-on"), 1000);
    connect(this, &MainWindow::setRenderProgress, timelineRender, &RenderTask::setProgress);
    connect(this, &MainWindow::setPreviewProgress, timelinePreview, &RenderTask::setProgress);

    auto *status = KStandardAction::showStatusbar(this, [this](bool visible) {
        m_shell->setStatusVisible(visible);
        KSharedConfig::openConfig()->group("MainWindow").writeEntry("StatusBar", visible ? "Enabled" : "Disabled");
    }, actionCollection());
    status->setChecked(KSharedConfig::openConfig()->group("MainWindow").readEntry("StatusBar", QString()) != QLatin1String("Disabled"));
    m_shell->setStatusVisible(status->isChecked());
    KStandardAction::configureToolbars(this, &MainWindow::slotEditToolbars, actionCollection());
    KStandardAction::helpContents(this, &MainWindow::appHelpActivated, actionCollection());
    KStandardAction::whatsThis(this, [this] { EditorDialogs::contextHelp(editorWindow()); }, actionCollection());
    KStandardAction::reportBug(this, [] { QDesktopServices::openUrl(QUrl(KAboutData::applicationData().bugAddress())); }, actionCollection());
    KStandardAction::aboutApp(this, [this] { EditorDialogs::about(editorWindow(), false); }, actionCollection());
    KStandardAction::aboutKDE(this, [this] { EditorDialogs::about(editorWindow(), true); }, actionCollection());
    m_layout = new CommandLayout(m_commands, this);
    // Remove secondary cut shortcut conflicting with extract action
    QAction *officialCut = actionCollection()->action(KStandardAction::name(KStandardAction::Cut));
    QList<QKeySequence> cutShortcuts = officialCut->shortcuts();
    if (cutShortcuts.size() > 1) {
        if (cutShortcuts.at(1) == QKeySequence(Qt::SHIFT | Qt::Key_Delete)) {
            cutShortcuts.takeLast();
            officialCut->setShortcuts(cutShortcuts);
        }
    }

    // The default About entry uses the
    // window icon — the launcher tile, mint on near-black, next to a column of
    // monochrome menu icons. Give it the mark the About dialog shows, in the ink
    // of the current theme.
    if (QAction *aboutApp = actionCollection()->action(KStandardAction::name(KStandardAction::AboutApp))) {
        const auto applyAboutIcon = [aboutApp]() {
            aboutApp->setIcon(QIcon(WunjoTheme::instance()->isDark() ? QStringLiteral(":/pics/logo-mark-white.svg")
                                                                     : QStringLiteral(":/pics/logo-mark-black.svg")));
        };
        applyAboutIcon();
        connect(WunjoTheme::instance(), &WunjoTheme::themeChanged, this, applyAboutIcon);
    }

    // The language is chosen in Settings > Appearance, which main() applies at
    // start. KDE's own "Configure Language…" writes a different file that the
    // application setting then overrides, so two places would disagree.
    if (QAction *langAction = actionCollection()->action(QStringLiteral("switch_application_language"))) {
        langAction->setVisible(false);
    }

    // Only start saving config once all GUI setup is done.
    connect(pCore.get(), &Core::GUISetupDone, this, &MainWindow::finishUiSetup, Qt::DirectConnection);

    LocaleHandling::resetLocale();

    buildDynamicActions();
    loadClipActions();
    loadContainerActions();

    // Timeline composition menu
    auto *compositionMenu = new MenuModel(this);
    compositionMenu->addAction(actionCollection()->action(QStringLiteral("edit_item_duration")));
    compositionMenu->addAction(actionCollection()->action(QStringLiteral("edit_copy")));
    compositionMenu->addAction(actionCollection()->action(QStringLiteral("delete_timeline_clip")));

    // Timeline main menu
    auto *timelineMenu = new MenuModel(this);
    timelineMenu->addAction(actionCollection()->action(QStringLiteral("edit_paste")));
    timelineMenu->addAction(actionCollection()->action(QStringLiteral("insert_space")));
    timelineMenu->addAction(actionCollection()->action(QStringLiteral("delete_space")));
    timelineMenu->addAction(actionCollection()->action(QStringLiteral("delete_space_all_tracks")));
    timelineMenu->addAction(actionCollection()->action(QStringLiteral("add_sequence_marker")));
    timelineMenu->addAction(actionCollection()->action(QStringLiteral("edit_sequence_marker")));
    MenuModel *identifyGapsTimelineMenu = new MenuModel(i18n("Identify Gaps"), this);
    QAction *gapsAllTracksTimeline = new QAction(i18n("All Tracks"), this);
    connect(gapsAllTracksTimeline, &QAction::triggered, this, &MainWindow::slotAddMarkersAtGaps);
    identifyGapsTimelineMenu->addAction(gapsAllTracksTimeline);
    QAction *gapsActiveTrackTimeline = new QAction(i18n("Selected Track"), this);
    connect(gapsActiveTrackTimeline, &QAction::triggered, this, &MainWindow::slotAddMarkersAtGapsOnTrack);
    identifyGapsTimelineMenu->addAction(gapsActiveTrackTimeline);
    timelineMenu->addMenu(identifyGapsTimelineMenu);
    MenuModel *guideMenu = new MenuModel(i18n("Go to Marker…"), this);
    timelineMenu->addMenu(guideMenu);

    // Timeline ruler menu
    auto *timelineRulerMenu = new MenuModel(this);
    timelineRulerMenu->addAction(actionCollection()->action(QStringLiteral("add_sequence_marker")));
    timelineRulerMenu->addAction(actionCollection()->action(QStringLiteral("edit_sequence_marker")));
    timelineRulerMenu->addAction(actionCollection()->action(QStringLiteral("lock_guides")));
    timelineRulerMenu->addAction(actionCollection()->action(QStringLiteral("export_guides")));
    timelineRulerMenu->addMenu(guideMenu);
    timelineRulerMenu->addAction(actionCollection()->action(QStringLiteral("mark_in")));
    timelineRulerMenu->addAction(actionCollection()->action(QStringLiteral("mark_out")));
    timelineRulerMenu->addAction(actionCollection()->action(QStringLiteral("select_timeline_zone")));

    auto *createZoneMarker = new QAction(QIcon::fromTheme(QStringLiteral("bookmark-new")), i18n("Create Marker from Zone"), this);
    connect(createZoneMarker, &QAction::triggered, this, &MainWindow::slotCreateRangeMarkerFromZone);
    timelineRulerMenu->addAction(createZoneMarker);

    auto *createZoneMarkerQuick = new QAction(QIcon::fromTheme(QStringLiteral("bookmark-new")), i18n("Create Marker from Zone Quickly"), this);
    connect(createZoneMarkerQuick, &QAction::triggered, this, &MainWindow::slotCreateRangeMarkerFromZoneQuick);
    timelineRulerMenu->addAction(createZoneMarkerQuick);

    timelineRulerMenu->addAction(actionCollection()->action(QStringLiteral("add_project_note")));
    timelineRulerMenu->addAction(actionCollection()->action(QStringLiteral("add_subtitle")));

    // Timeline subtitle menu
    auto *timelineSubtitleMenu = new MenuModel(this);
    timelineSubtitleMenu->addAction(actionCollection()->action(QStringLiteral("edit_copy")));
    timelineSubtitleMenu->addAction(actionCollection()->action(QStringLiteral("delete_subtitle_clip")));

    // Timeline headers menu
    auto *timelineHeadersMenu = new MenuModel(this);
    timelineHeadersMenu->addAction(actionCollection()->action(QStringLiteral("insert_track")));
    timelineHeadersMenu->addAction(actionCollection()->action(QStringLiteral("delete_track")));
    timelineHeadersMenu->addAction(actionCollection()->action(QStringLiteral("move_track_up")));
    timelineHeadersMenu->addAction(actionCollection()->action(QStringLiteral("move_track_down")));
    timelineHeadersMenu->addAction(actionCollection()->action(QStringLiteral("fit_all_tracks")));
    timelineHeadersMenu->addAction(actionCollection()->action(QStringLiteral("show_track_record")));
    connect(timelineHeadersMenu, &MenuModel::aboutToShow, this, [this]() {
        auto moveUp = actionCollection()->action(QStringLiteral("move_track_up"));
        auto moveDown = actionCollection()->action(QStringLiteral("move_track_down"));
        auto timeline = getCurrentTimeline();
        if (!timeline || !timeline->controller()) {
            if (moveUp) {
                moveUp->setEnabled(false);
            }
            if (moveDown) {
                moveDown->setEnabled(false);
            }
            return;
        }
        if (moveUp) {
            moveUp->setEnabled(timeline->controller()->canMoveTrackUp());
        }
        if (moveDown) {
            moveDown->setEnabled(timeline->controller()->canMoveTrackDown());
        }
    });

    QAction *separate_channels = new QAction(QIcon(), i18n("Separate Channels"), this);
    separate_channels->setCheckable(true);
    separate_channels->setChecked(WunjoSettings::displayallchannels());
    separate_channels->setData("separate_channels");
    connect(separate_channels, &QAction::triggered, this, &MainWindow::slotSeparateAudioChannel);
    timelineHeadersMenu->addAction(separate_channels);

    QAction *normalize_channels = new QAction(QIcon(), i18n("Normalize Audio Thumbnails"), this);
    normalize_channels->setCheckable(true);
    normalize_channels->setChecked(WunjoSettings::normalizechannels());
    normalize_channels->setData("normalize_channels");
    connect(normalize_channels, &QAction::triggered, this, &MainWindow::slotNormalizeAudioChannel);
    timelineHeadersMenu->addAction(normalize_channels);

    // Identify Gaps submenu
    MenuModel *identifyGapsMenu = new MenuModel(i18n("Identify Gaps"), this);
    QAction *gapsAllTracks = new QAction(i18n("All Tracks"), this);
    connect(gapsAllTracks, &QAction::triggered, this, &MainWindow::slotAddMarkersAtGaps);
    identifyGapsMenu->addAction(gapsAllTracks);
    QAction *gapsSelectedTrack = new QAction(i18n("Selected Track"), this);
    connect(gapsSelectedTrack, &QAction::triggered, this, &MainWindow::slotAddMarkersAtGapsOnTrack);
    identifyGapsMenu->addAction(gapsSelectedTrack);
    timelineHeadersMenu->addMenu(identifyGapsMenu);

    MenuModel *thumbsMenu = new MenuModel(i18n("Thumbnails"), this);
    auto *thumbGroup = new QActionGroup(this);
    QAction *inFrame = new QAction(i18n("In Frame"), thumbGroup);
    inFrame->setData(QStringLiteral("2"));
    inFrame->setCheckable(true);
    thumbsMenu->addAction(inFrame);
    QAction *inOutFrame = new QAction(i18n("In/Out Frames"), thumbGroup);
    inOutFrame->setData(QStringLiteral("0"));
    inOutFrame->setCheckable(true);
    thumbsMenu->addAction(inOutFrame);
    QAction *allFrame = new QAction(i18n("All Frames"), thumbGroup);
    allFrame->setData(QStringLiteral("1"));
    allFrame->setCheckable(true);
    thumbsMenu->addAction(allFrame);
    QAction *noFrame = new QAction(i18n("No Thumbnails"), thumbGroup);
    noFrame->setData(QStringLiteral("3"));
    noFrame->setCheckable(true);
    thumbsMenu->addAction(noFrame);
    for (auto &bin : m_binWidgets) {
        bin->setupGeneratorMenu();
    }

    connect(pCore->monitorManager(), &MonitorManager::updateOverlayInfos, this, &MainWindow::slotUpdateMonitorOverlays);

    connect(m_effectsMenu, &MenuModel::triggered, this, &MainWindow::slotAddEffect);
    connect(thumbsMenu, &MenuModel::triggered, this, [this](QAction *action) {
        getCurrentTimeline()->controller()->setActiveTrackProperty(QStringLiteral("wunjo:thumbs_format"), action->data().toString());
    });
    slotConnectMonitors();

    QAction *prevRender = actionCollection()->action(QStringLiteral("prerender_timeline_zone"));
    QAction *stopPrevRender = actionCollection()->action(QStringLiteral("stop_prerender_timeline"));

    // Automatic timeline preview action
    QAction *proxyRender = new QAction(i18n("Preview Using Proxy Clips"), this);
    proxyRender->setCheckable(true);
    proxyRender->setChecked(WunjoSettings::proxypreview());
    connect(proxyRender, &QAction::triggered, this, [&](bool checked) { WunjoSettings::setProxypreview(checked); });

    // Automatic timeline preview action
    QAction *autoRender = new QAction(QIcon::fromTheme(QStringLiteral("view-refresh")), i18n("Automatic Preview"), this);
    autoRender->setCheckable(true);
    autoRender->setChecked(WunjoSettings::autopreview());
    connect(autoRender, &QAction::triggered, this, &MainWindow::slotToggleAutoPreview);
    timelinePreview->configure(prevRender, stopPrevRender,
                               {stopPrevRender, actionCollection()->action(QStringLiteral("set_render_timeline_zone")),
                                actionCollection()->action(QStringLiteral("unset_render_timeline_zone")),
                                actionCollection()->action(QStringLiteral("clear_render_timeline_zone")), proxyRender, autoRender, nullptr,
                                actionCollection()->action(QStringLiteral("disable_preview")), actionCollection()->action(QStringLiteral("manage_cache"))});

    QAction *showRender = actionCollection()->action(QStringLiteral("project_render"));
    timelineRender->configure(showRender, showRender, {showRender, actionCollection()->action(QStringLiteral("stop_project_render"))});
    m_layout->bindTimeline(timelineTools);
    m_layout->bindMain(m_shell->mainToolbar());
    // Populate encoding profiles
    KConfig conf(QStringLiteral("encodingprofiles.rc"), KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    if (WunjoSettings::grab_parameters().isEmpty() || WunjoSettings::grab_extension().isEmpty()) {
        KConfigGroup group(&conf, "screengrab");
        QMap<QString, QString> values = group.entryMap();
        QMapIterator<QString, QString> i(values);
        if (i.hasNext()) {
            i.next();
            QString grabstring = i.value();
            WunjoSettings::setGrab_parameters(grabstring.section(QLatin1Char(';'), 0, 0));
            WunjoSettings::setGrab_extension(grabstring.section(QLatin1Char(';'), 1, 1));
        }
    }
    if (WunjoSettings::decklink_parameters().isEmpty() || WunjoSettings::decklink_extension().isEmpty()) {
        KConfigGroup group(&conf, "decklink");
        QMap<QString, QString> values = group.entryMap();
        QMapIterator<QString, QString> i(values);
        if (i.hasNext()) {
            i.next();
            QString decklinkstring = i.value();
            WunjoSettings::setDecklink_parameters(decklinkstring.section(QLatin1Char(';'), 0, 0));
            WunjoSettings::setDecklink_extension(decklinkstring.section(QLatin1Char(';'), 1, 1));
        }
    }
    if (!QDir(WunjoSettings::currenttmpfolder()).isReadable())
        WunjoSettings::setCurrenttmpfolder(QStandardPaths::writableLocation(QStandardPaths::TempLocation));

#ifdef USE_JOGSHUTTLE
    new JogManager(this);
#endif
    m_timelineTabs->setTimelineMenu(compositionMenu, timelineMenu, guideMenu, timelineRulerMenu, actionCollection()->action(QStringLiteral("edit_clip_marker")),
                                    timelineHeadersMenu, thumbsMenu, timelineSubtitleMenu, m_binWidgets.first()->addClipMenu(m_timelineTabs));
    m_scopesManager->slotCheckActiveScopes();
    connect(qApp, &QGuiApplication::applicationStateChanged, this, [&](Qt::ApplicationState state) {
        if (state == Qt::ApplicationActive && getCurrentTimeline()) {
            getCurrentTimeline()->regainFocus();
        }
    });
    connect(this, &MainWindow::removeBinDock, this, &MainWindow::slotRemoveBinDock);

    QAction *const showMenuBarAction = actionCollection()->action(KStandardAction::name(KStandardAction::ShowMenubar));
    showMenuBarAction->setChecked(KSharedConfig::openConfig()->group("MainWindow").readEntry("MenuBar", QString()) != QLatin1String("Disabled"));
    KStandardAction::hamburgerMenu(this, [this]() { m_shell->openMenu(); }, actionCollection());
    CommandFile::apply(m_commands);
    pCore->mediaBrowser()->detectShortcutConflicts();
    m_shell->bindActions(layoutManager, m_layout->headings(),
                         {m_buttonMouseZoomOnPlayhead, m_buttonTimelineTags, m_buttonVideoThumbs, m_buttonAudioThumbs, m_buttonShowMarkers,
                          m_buttonHideClipOverlays, m_buttonSnap, m_buttonFitZoom, m_zoomOut, m_zoomIn});
    m_shell->setMenuVisible(showMenuBarAction->isChecked());
    m_loadingDialog = new TaskProgress(this, editorWindow(), i18nc("@title:window", "Loading Project"));
    if (!WunjoSettings::showtitlebars()) {
        Q_EMIT pCore->hideBars(true);
    }

}

void MainWindow::finishUiSetup()
{
    pCore->restoreLayout();
    // the layout may have put the Online Resources tab on screen; only showing
    // it after this point loads a plugin's list
    QTimer::singleShot(0, m_onlineResources, &ResourceWidget::started);
    Q_EMIT pCore->closeSplash();
    QObject::disconnect(pCore.get(), &Core::GUISetupDone, this, nullptr);
    // This should connect only after splash is done
    connect(pCore.get(), &Core::loadingMessageNewStage, m_loadingDialog, &TaskProgress::start);
    connect(pCore.get(), &Core::loadingMessageIncrease, m_loadingDialog, &TaskProgress::advance);
    connect(pCore.get(), &Core::loadingMessageHide, m_loadingDialog, &TaskProgress::finish);
}

void MainWindow::loadBins(QStringList binInfo)
{
    // Delete all secondary bins
    while (m_binWidgets.size() > 1) {
        int ix = 0;
        auto bin = m_binWidgets.at(ix);
        if (bin->isMainBin()) {
            ix = 1;
            bin = m_binWidgets.at(ix);
        }
        auto toDelete = EditorWorkspace::dock(bin);
        m_binWidgets.takeAt(ix);
        delete toDelete;
    }

    // Create missing bins
    Bin *mainBin = nullptr;
    if (!m_binWidgets.isEmpty()) {
        // Main bin still there
        mainBin = m_binWidgets.first();
    }

    QStringList existingNames;
    for (const QString &info : binInfo) {
        if (mainBin && info.startsWith("project_bin:")) {
            // Main Bin, don't recreate
            continue;
        }
        auto bin = new Bin(pCore->projectItemModel(), this, false);
        addBin(bin, QString(), false, info.section(QLatin1Char(':'), 0, 0));
    }
}

void MainWindow::loadContainerActions()
{
    // Redirect help entry to our own function
    // First delete the default help action
    QAction *officialHelp = actionCollection()->action(KStandardAction::name(KStandardAction::HelpContents));
    // Save and later restore any custom shortcuts
    QList<QKeySequence> helpShortcuts = officialHelp->shortcuts();
    actionCollection()->removeAction(officialHelp);
    // Now recreate our own
    KStandardAction::helpContents(this, &MainWindow::appHelpActivated, actionCollection());
    officialHelp = actionCollection()->action(KStandardAction::name(KStandardAction::HelpContents));
    officialHelp->setShortcuts(helpShortcuts);
    // Replug it in the Help menu
    MenuModel *helpMenu = commandMenu(QStringLiteral("help"));
    if (helpMenu) {
        QAction *whatsThis = actionCollection()->action(KStandardAction::name(KStandardAction::WhatsThis));
        helpMenu->insertAction(whatsThis, officialHelp);
        // Wunjo: retarget the standard KDE "Donate" entry to our community/Patreon page
        const QList<QAction *> helpActions = helpMenu->actions();
        for (QAction *a : helpActions) {
            if (a->objectName() == QLatin1String("help_donate")
                || QString(a->text()).remove(QLatin1Char('&')).contains(QStringLiteral("Donate"), Qt::CaseInsensitive)) {
                a->setText(i18n("Community"));
                disconnect(a, &QAction::triggered, nullptr, nullptr);
                connect(a, &QAction::triggered, this, []() {
                    QDesktopServices::openUrl(QUrl(QStringLiteral("https://www.patreon.com/wladradchenko")));
                });
                break;
            }
        }
    }

    // rebuild timeline clip menu
    m_timelineTabs->buildClipMenu();

    // Ensure the "Monitor Config" menu doesn't replace the settings dialog on Mac because of text heuristics
    auto *monitorConfig = commandMenu(QStringLiteral("monitor_config"));
    if (monitorConfig) {
        monitorConfig->menuAction()->setMenuRole(QAction::NoRole);
    }

    // Connect monitor overlay info menu.
    MenuModel *monitorOverlay = commandMenu(QStringLiteral("monitor_config_overlay"));
    if (monitorOverlay) {
        connect(monitorOverlay, &MenuModel::triggered, this, &MainWindow::slotSwitchMonitorOverlay);

        m_projectMonitor->setupMenu(commandMenu(QStringLiteral("monitor_go")), monitorOverlay, m_playZone,
                                    m_playZoneFromCursor, m_loopZone, nullptr, m_loopClip);
        m_clipMonitor->setupMenu(commandMenu(QStringLiteral("monitor_go")), monitorOverlay, m_playZone,
                                 m_playZoneFromCursor, m_loopZone, commandMenu(QStringLiteral("marker_menu")), nullptr);
    }

    MenuModel *clipInTimeline = commandMenu(QStringLiteral("clip_in_timeline"));
    clipInTimeline->menuAction()->setIcon(QIcon::fromTheme(QStringLiteral("go-jump")));

    MenuModel *addMenu = commandMenu(QStringLiteral("generators"));
    Generators::getGenerators(WunjoSettings::producerslist(), addMenu);
    connect(addMenu, &MenuModel::triggered, this, &MainWindow::buildGenerator);
}

QString MainWindow::scriptingSocketName() const
{
    return m_scriptingServer != nullptr ? m_scriptingServer->name() : QString();
}

MainWindow::~MainWindow()
{
    pCore->prepareShutdown();
    delete m_timelineTabs;
    if (m_audioSpectrum) {
        delete EditorWorkspace::surface(m_audioSpectrum);
    }
    if (m_projectMonitor) {
        m_projectMonitor->stop();
    }
    if (m_clipMonitor) {
        m_clipMonitor->stop();
    }
    // Core::mediaUnavailable.reset();
    delete m_projectMonitor;
    delete m_clipMonitor;
    delete m_effectList2;
    delete m_compositionList;
    delete m_loadingDialog;
    pCore->finishShutdown();
    qDeleteAll(m_transitions);
    Mlt::Factory::close();
}

// virtual
bool MainWindow::queryClose()
{
    if (m_renderWidget) {
        int waitingJobs = m_renderWidget->waitingJobsCount();
        int runningJobs = m_renderWidget->runningJobsCount();
        if (runningJobs > 0) {
            switch (Prompt::chooseOrCancel(editorWindow(),
                                           i18np("You have 1 rendering job running.\nWhat do you want to do with this job?",
                                                 "You have %1 rendering jobs running.\nWhat do you want to do with these jobs?", runningJobs),
                                           QString(), i18n("Continue rendering in the background"), i18n("Abort rendering"), i18n("Cancel"),
                                           QStringLiteral("warnOnRenderExit"))) {
            case Prompt::Primary:
                // create script with waiting jobs and start it
                if (waitingJobs > 0 && !m_renderWidget->startWaitingRenderJobs()) {
                    return false;
                }
                break;
            case Prompt::Secondary:
                // Abort the jobs
                Q_EMIT abortAllRenderJobs();
                break;
            default:
                return false;
            }
        } else if (waitingJobs > 0) {
            switch (Prompt::chooseOrCancel(editorWindow(),
                                           i18np("You have 1 rendering job waiting in the queue.\nWhat do you want to do with this job?",
                                                 "You have %1 rendering jobs waiting in the queue.\nWhat do you want to do with these jobs?", waitingJobs),
                                           QString(), i18n("Start them now"), i18n("Delete them"))) {
            case Prompt::Primary:
                // create script with waiting jobs and start it
                if (!m_renderWidget->startWaitingRenderJobs()) {
                    return false;
                }
                break;
            case Prompt::Secondary:
                // Don't do anything, jobs will be deleted
                break;
            default:
                return false;
            }
        }
    }
    KDDockWidgets::LayoutSaver dockLayout(KDDockWidgets::RestoreOption_AbsoluteFloatingDockWindows);
    WunjoSettings::setKdockLayout(QString(dockLayout.serializeLayout()));
    if (!pCore->projectManager()->closeCurrentDocument(true, true)) {
        return false;
    }
    saveOptions();
    m_windowClosing = true;
    m_shell->saveGeometry();
    return true;
}

void MainWindow::buildGenerator(QAction *action)
{
    Generators generator(action->data().toString());
    const auto url = generator.run(editorWindow());
    if (url.isValid() && !url.isEmpty()) {
        pCore->activeBin()->slotAddClipToProject(url);
    }
}

void MainWindow::slotReloadEffects(const QStringList &paths)
{
    for (const QString &p : paths) {
        EffectsRepository::get()->reloadCustom(p);
    }
    reloadEffectMenu(m_effectList2->effectTree(), m_effectsMenu, m_effectActions);
}

void MainWindow::slotUpdatePluginEffects(const QStringList &addedFiles, const QStringList &removedIds)
{
    for (const QString &id : removedIds) {
        m_effectList2->removePluginEffect(id);
    }
    for (const QString &path : addedFiles) {
        m_effectList2->reloadCustomEffect(path);
    }
    reloadEffectMenu(m_effectList2->effectTree(), m_effectsMenu, m_effectActions);
}

void MainWindow::configureNotifications()
{
    EditorDialogs::notifications(editorWindow());
}

void MainWindow::slotFullScreen()
{
    auto *window = editorWindow();
    if (actionCollection()->action(QStringLiteral("fullscreen"))->isChecked()) {
        window->setProperty("previousVisibility", int(window->visibility()));
        window->showFullScreen();
    } else if (window->property("previousVisibility").toInt() == QWindow::Maximized) {
        window->showMaximized();
    } else {
        window->showNormal();
    }
}

void MainWindow::slotConnectMonitors()
{
    // connect(m_projectList, SIGNAL(deleteProjectClips(QStringList,QMap<QString,QString>)), this,
    // SLOT(slotDeleteProjectClips(QStringList,QMap<QString,QString>)));
    connect(m_projectMonitor, &Monitor::createSplitOverlay, this, &MainWindow::createSplitOverlay, Qt::DirectConnection);
    connect(m_projectMonitor, &Monitor::removeSplitOverlay, this, &MainWindow::removeSplitOverlay, Qt::DirectConnection);
}

void MainWindow::createSplitOverlay(std::shared_ptr<Mlt::Filter> filter)
{
    if (m_assetPanel->effectStackOwner().type == WunjoObjectType::TimelineClip) {
        getCurrentTimeline()->controller()->createSplitOverlay(m_assetPanel->effectStackOwner().itemId, filter);
        m_projectMonitor->activateSplit();
    } else {
        pCore->displayMessage(i18n("Select a clip to compare effect"), ErrorMessage);
    }
}

void MainWindow::removeSplitOverlay()
{
    getCurrentTimeline()->controller()->removeSplitOverlay();
}

void MainWindow::setupActions()
{
    // create edit mode buttons
    // TODO: remove icon check ones we require KF > 6.1
    QString normalEditIconName =
        QIcon::hasThemeIcon(QStringLiteral("timeline-mode-normal")) ? QStringLiteral("timeline-mode-normal") : QStringLiteral("wunjo-normal-edit");
    m_normalEditTool = new QAction(QIcon::fromTheme(normalEditIconName), i18n("Normal Mode"), this);
    m_normalEditTool->setCheckable(true);
    m_normalEditTool->setChecked(true);

    // TODO: remove icon check ones we require KF > 6.1
    QString overwriteEditIconName =
        QIcon::hasThemeIcon(QStringLiteral("timeline-mode-overwrite")) ? QStringLiteral("timeline-mode-overwrite") : QStringLiteral("wunjo-overwrite-edit");
    m_overwriteEditTool = new QAction(QIcon::fromTheme(overwriteEditIconName), i18n("Overwrite Mode"), this);
    m_overwriteEditTool->setCheckable(true);
    m_overwriteEditTool->setChecked(false);

    // TODO: remove icon check ones we require KF > 6.1
    QString insertEditIconName =
        QIcon::hasThemeIcon(QStringLiteral("timeline-mode-insert")) ? QStringLiteral("timeline-mode-insert") : QStringLiteral("wunjo-insert-edit");
    m_insertEditTool = new QAction(QIcon::fromTheme(insertEditIconName), i18n("Insert Mode"), this);
    m_insertEditTool->setCheckable(true);
    m_insertEditTool->setChecked(false);

    KSelectAction *sceneMode = new KSelectAction(i18n("Timeline Edit Mode"), this);
    sceneMode->setWhatsThis(
        xi18nc("@info:whatsthis", "Switches between Normal, Overwrite and Insert Mode. Determines the default action when handling clips in the timeline."));
    sceneMode->addAction(m_normalEditTool);
    sceneMode->addAction(m_overwriteEditTool);
    sceneMode->addAction(m_insertEditTool);
    sceneMode->setCurrentItem(0);
    connect(sceneMode, &KSelectAction::actionTriggered, this, &MainWindow::slotChangeEdit);
    m_commands.add(QStringLiteral("timeline_mode"), sceneMode);
    actionCollection()->setShortcutsConfigurable(sceneMode, false);

    m_useTimelineZone = new KDualAction(i18n("Do not Use Timeline Zone for Insert"), i18n("Use Timeline Zone for Insert"), this);
    m_useTimelineZone->setWhatsThis(xi18nc("@info:whatsthis", "Toggles between using the timeline zone for inserting (on) or not (off)."));
    m_useTimelineZone->setActiveIcon(QIcon::fromTheme(QStringLiteral("timeline-use-zone-on")));
    m_useTimelineZone->setInactiveIcon(QIcon::fromTheme(QStringLiteral("timeline-use-zone-off")));
    m_useTimelineZone->setAutoToggle(true);
    connect(m_useTimelineZone, &KDualAction::activeChangedByUser, this, &MainWindow::slotSwitchTimelineZone);
    m_commands.add(QStringLiteral("use_timeline_zone_in_edit"), m_useTimelineZone);

    m_compositeAction = new QAction(i18n("Enable Track Compositing"), this);
    m_compositeAction->setCheckable(true);
    connect(m_compositeAction, &QAction::triggered, this, &MainWindow::slotUpdateCompositing);
    m_commands.add(QStringLiteral("timeline_compositing"), m_compositeAction);
    actionCollection()->setShortcutsConfigurable(m_compositeAction, false);

    QAction *splitView = new QAction(QIcon::fromTheme(QStringLiteral("view-split-top-bottom")), i18n("Split Audio Tracks"), this);
    m_commands.add(QStringLiteral("timeline_view_split"), splitView);
    splitView->setData(QVariant::fromValue(1));
    splitView->setCheckable(true);
    splitView->setChecked(WunjoSettings::audiotracksbelow() == 1);

    QAction *splitView2 = new QAction(QIcon::fromTheme(QStringLiteral("view-split-top-bottom")), i18n("Split Audio Tracks (reverse)"), this);
    m_commands.add(QStringLiteral("timeline_view_split_reverse"), splitView2);
    splitView2->setData(QVariant::fromValue(2));
    splitView2->setCheckable(true);
    splitView2->setChecked(WunjoSettings::audiotracksbelow() == 2);

    QAction *mixedView = new QAction(QIcon::fromTheme(QStringLiteral("document-new")), i18n("Mixed Audio tracks"), this);
    m_commands.add(QStringLiteral("timeline_mixed_view"), mixedView);
    mixedView->setData(QVariant::fromValue(0));
    mixedView->setCheckable(true);
    mixedView->setChecked(WunjoSettings::audiotracksbelow() == 0);

    auto *clipTypeGroup = new QActionGroup(this);
    clipTypeGroup->addAction(mixedView);
    clipTypeGroup->addAction(splitView);
    clipTypeGroup->addAction(splitView2);
    connect(clipTypeGroup, &QActionGroup::triggered, this, &MainWindow::slotUpdateTimelineView);

    // Create audio waveform zoom actions
    m_audioZoomIn = new QAction(QIcon::fromTheme(QStringLiteral("zoom-in")), i18n("Zoom In Audio Waveforms"), this);
    m_audioZoomOut = new QAction(QIcon::fromTheme(QStringLiteral("zoom-out")), i18n("Zoom Out Audio Waveforms"), this);
    m_audioZoomReset = new QAction(QIcon::fromTheme(QStringLiteral("zoom-original")), i18n("Reset Audio Waveform Zoom"), this);
    m_audioZoomCycle = new QAction(QIcon::fromTheme(QStringLiteral("zoom-1-to-2")), i18n("Cycle Audio Waveform Zoom Levels"), this);
    connect(m_audioZoomIn, &QAction::triggered, this, &MainWindow::slotAudioZoomIn);
    connect(m_audioZoomOut, &QAction::triggered, this, &MainWindow::slotAudioZoomOut);
    connect(m_audioZoomReset, &QAction::triggered, this, &MainWindow::slotAudioZoomReset);
    connect(m_audioZoomCycle, &QAction::triggered, this, &MainWindow::slotAudioZoomCycle);
    m_commands.add(QStringLiteral("zoom_audio_in"), m_audioZoomIn);
    m_commands.add(QStringLiteral("zoom_audio_out"), m_audioZoomOut);
    m_commands.add(QStringLiteral("zoom_audio_reset"), m_audioZoomReset);
    m_commands.add(QStringLiteral("zoom_audio_thumbs"),
              m_audioZoomCycle); // kept action name zoom_audio_thumbs for backwards compatibility before in/out/reset were introduced

    m_timeFormatButton = new KSelectAction(QStringLiteral("00:00:00:00 / 00:00:00:00"), this);
    m_timeFormatButton->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
    m_timeFormatButton->addAction(i18n("hh:mm:ss:ff"));
    m_timeFormatButton->addAction(i18n("Frames"));
    if (WunjoSettings::frametimecode()) {
        m_timeFormatButton->setCurrentItem(1);
    } else {
        m_timeFormatButton->setCurrentItem(0);
    }
    connect(m_timeFormatButton, &KSelectAction::indexTriggered, this, &MainWindow::slotUpdateTimecodeFormat);
    m_commands.add(QStringLiteral("timeline_timecode"), m_timeFormatButton);
    actionCollection()->setShortcutsConfigurable(m_timeFormatButton, false);

    m_buttonSubtitleEditTool = new QAction(QIcon::fromTheme(QStringLiteral("add-subtitle")), i18n("Edit Subtitle Tool"), this);
    m_buttonSubtitleEditTool->setWhatsThis(xi18nc("@info:whatsthis", "Toggles the subtitle track in the timeline."));
    m_buttonSubtitleEditTool->setCheckable(true);
    m_buttonSubtitleEditTool->setChecked(false);
    m_commands.add(QStringLiteral("subtitle_tool"), m_buttonSubtitleEditTool);
    connect(m_buttonSubtitleEditTool, &QAction::triggered, this, &MainWindow::slotShowSubtitles);

    // create tools buttons
    m_buttonSelectTool = new QAction(QIcon::fromTheme(QStringLiteral("cursor-arrow")), i18n("Selection Tool"), this);
    // toolbar->addAction(m_buttonSelectTool);
    m_buttonSelectTool->setCheckable(true);
    m_buttonSelectTool->setChecked(true);

    m_buttonRazorTool = new QAction(QIcon::fromTheme(QStringLiteral("edit-cut")), i18n("Razor Tool"), this);
    // toolbar->addAction(m_buttonRazorTool);
    m_buttonRazorTool->setCheckable(true);
    m_buttonRazorTool->setChecked(false);

    m_buttonSpacerTool = new QAction(QIcon::fromTheme(QStringLiteral("distribute-horizontal-x")), i18n("Spacer Tool"), this);
    m_buttonSpacerTool->setWhatsThis(
        xi18nc("@info:whatsthis",
               "When selected, clicking and dragging the mouse in the timeline temporarily groups separate clips and creates or removes space between clips."));
    // toolbar->addAction(m_buttonSpacerTool);
    m_buttonSpacerTool->setCheckable(true);
    m_buttonSpacerTool->setChecked(false);

    m_buttonRippleTool = new QAction(QIcon::fromTheme(QStringLiteral("wunjo-ripple")), i18n("Ripple Tool"), this);
    m_buttonRippleTool->setWhatsThis(
        xi18nc("@info:whatsthis",
               "When selected, dragging the edges of a clip lengthens or shortens the clip and moves adjacent clips back and forth while doing that."));
    m_buttonRippleTool->setCheckable(true);
    m_buttonRippleTool->setChecked(false);

    /* TODO Implement Roll
    m_buttonRollTool = new QAction(QIcon::fromTheme(QStringLiteral("wunjo-rolling")), i18n("Roll Tool"), this);

    m_buttonRollTool->setCheckable(true);
    m_buttonRollTool->setChecked(false);*/

    m_buttonSlipTool = new QAction(QIcon::fromTheme(QStringLiteral("wunjo-slip")), i18n("Slip Tool"), this);
    m_buttonSlipTool->setWhatsThis(xi18nc("@info:whatsthis", "When selected, dragging a clip slips the clip beneath the given window back and forth."));
    m_buttonSlipTool->setCheckable(true);
    m_buttonSlipTool->setChecked(false);

    m_buttonMulticamTool = new QAction(QIcon::fromTheme(QStringLiteral("view-split-left-right")), i18n("Multicam Tool"), this);
    m_buttonMulticamTool->setCheckable(true);
    m_buttonMulticamTool->setChecked(false);

    /* TODO Implement Slide
    m_buttonSlideTool = new QAction(QIcon::fromTheme(QStringLiteral("wunjo-slide")), i18n("Slide Tool"), this);
    m_buttonSlideTool->setCheckable(true);
    m_buttonSlideTool->setChecked(false);*/

    auto *toolGroup = new QActionGroup(this);
    toolGroup->addAction(m_buttonSelectTool);
    toolGroup->addAction(m_buttonRazorTool);
    toolGroup->addAction(m_buttonSpacerTool);
    toolGroup->addAction(m_buttonRippleTool);
    // toolGroup->addAction(m_buttonRollTool);
    toolGroup->addAction(m_buttonSlipTool);
    // toolGroup->addAction(m_buttonSlideTool);
    toolGroup->addAction(m_buttonMulticamTool);

    toolGroup->setExclusive(true);

    QAction *collapseItem = new QAction(QIcon::fromTheme(QStringLiteral("collapse-all")), i18n("Collapse/Expand Item"), this);
    m_commands.add(QStringLiteral("collapse_expand"), collapseItem, Qt::Key_Less);
    connect(collapseItem, &QAction::triggered, this, &MainWindow::slotCollapse);

    QAction *collapseAllItems = new QAction(QIcon::fromTheme(QStringLiteral("collapse-all")), i18n("Collapse/Expand All Items"), this);
    m_commands.add(QStringLiteral("collapse_expand_all"), collapseAllItems, QKeySequence(Qt::SHIFT | Qt::Key_Less));
    connect(collapseAllItems, &QAction::triggered, this, &MainWindow::slotCollapseAll);

    QAction *sameTrack = new QAction(QIcon::fromTheme(QStringLiteral("composite-track-preview")), i18n("Mix Clips"), this);
    sameTrack->setWhatsThis(
        xi18nc("@info:whatsthis", "Creates a same-track transition between the selected clip and the adjacent one closest to the playhead."));
    m_commands.add(QStringLiteral("mix_clip"), sameTrack, Qt::Key_U);
    connect(sameTrack, &QAction::triggered, this, [this]() { getCurrentTimeline()->controller()->mixClip(); });

    // toolbar->setToolButtonStyle(Qt::ToolButtonIconOnly);

    connect(toolGroup, &QActionGroup::triggered, this, &MainWindow::slotChangeTool);

    m_buttonVideoThumbs = new QAction(QIcon::fromTheme(QStringLiteral("wunjo-show-video")), i18n("Show Video Thumbnails"), this);
    m_buttonVideoThumbs->setWhatsThis(xi18nc("@info:whatsthis", "Toggles the display of video thumbnails for the clips in the timeline (default is On)."));

    m_buttonVideoThumbs->setCheckable(true);
    m_buttonVideoThumbs->setChecked(WunjoSettings::videothumbnails());
    connect(m_buttonVideoThumbs, &QAction::triggered, this, &MainWindow::slotSwitchVideoThumbs);

    // TODO: remove icon check ones we require KF > 6.1
    QString waveformIconName = QIcon::hasThemeIcon(QStringLiteral("waveform")) ? QStringLiteral("waveform") : QStringLiteral("wunjo-show-audiothumb");
    m_buttonAudioThumbs = new QAction(QIcon::fromTheme(waveformIconName), i18n("Show Audio Thumbnails"), this);
    m_buttonAudioThumbs->setWhatsThis(xi18nc("@info:whatsthis", "Toggles the display of audio thumbnails for the clips in the timeline (default is On)."));

    m_buttonAudioThumbs->setCheckable(true);
    m_buttonAudioThumbs->setChecked(WunjoSettings::audiothumbnails());
    connect(m_buttonAudioThumbs, &QAction::triggered, this, &MainWindow::slotSwitchAudioThumbs);


    m_buttonShowMarkers = new QAction(QIcon::fromTheme(QStringLiteral("wunjo-show-markers")), i18n("Show Markers Comments"), this);

    m_buttonShowMarkers->setCheckable(true);
    m_buttonShowMarkers->setChecked(WunjoSettings::showmarkers());
    connect(m_buttonShowMarkers, &QAction::triggered, this, &MainWindow::slotSwitchMarkersComments);

    m_buttonSnap = new QAction(QIcon::fromTheme(QStringLiteral("snap")), i18n("Snap"), this);
    m_buttonSnap->setWhatsThis(xi18nc("@info:whatsthis", "Toggles the snap function (clips snap to playhead, edges, markers, guides and others)."));
    m_buttonSnap->setCheckable(true);
    m_buttonSnap->setChecked(WunjoSettings::snaptopoints());
    connect(m_buttonSnap, &QAction::triggered, this, &MainWindow::slotSwitchSnap);

    m_buttonHideClipOverlays = new QAction(QIcon::fromTheme(QStringLiteral("draw-text")), i18n("Show Clip Names"), this);
    m_buttonHideClipOverlays->setWhatsThis(xi18nc("@info:whatsthis", "Toggles the display of clip names and info in timeline."));
    m_buttonHideClipOverlays->setCheckable(true);
    m_buttonHideClipOverlays->setChecked(WunjoSettings::showClipOverlays());
    connect(m_buttonHideClipOverlays, &QAction::triggered, this, &MainWindow::slotSwitchClipOverlays);

    m_buttonMouseZoomOnPlayhead = new QAction(QIcon::fromTheme(QStringLiteral("zoom-original")), i18n("Mouse Zoom on Playhead"), this);
    m_buttonMouseZoomOnPlayhead->setWhatsThis(xi18nc("@info:whatsthis", "Toggles the mouse zoom on playhead feature (default is Off)."));

    m_buttonMouseZoomOnPlayhead->setCheckable(true);
    m_buttonMouseZoomOnPlayhead->setChecked(WunjoSettings::timelinemousezoomonplayhead());
    connect(m_buttonMouseZoomOnPlayhead, &QAction::triggered, this, &MainWindow::slotMouseZoomOnPlayhead);

    m_buttonTimelineTags = new QAction(QIcon::fromTheme(QStringLiteral("tag")), i18n("Show Color Tags in Timeline"), this);
    m_buttonTimelineTags->setWhatsThis(xi18nc("@info:whatsthis", "Toggles the display of clip tags in the timeline (default is On)."));

    m_buttonTimelineTags->setCheckable(true);
    m_buttonTimelineTags->setChecked(WunjoSettings::tagsintimeline());
    connect(m_buttonTimelineTags, &QAction::triggered, this, &MainWindow::slotShowTimelineTags);

    m_buttonFitZoom = new QAction(QIcon::fromTheme(QStringLiteral("zoom-fit-best")), i18n("Fit Zoom to Project"), this);
    m_buttonFitZoom->setWhatsThis(xi18nc("@info:whatsthis", "Adjusts the zoom level to fit the entire project into the timeline windows."));

    m_buttonFitZoom->setCheckable(false);

    m_zoomIn = KStandardAction::zoomIn(this, SLOT(slotZoomIn()), actionCollection());
    m_zoomOut = KStandardAction::zoomOut(this, SLOT(slotZoomOut()), actionCollection());
    connect(m_buttonFitZoom, &QAction::triggered, this, &MainWindow::slotFitZoom);

    auto *strip = m_shell->statusPanel();
    m_statusMessages = new StatusMessages(strip);
    connect(this, &MainWindow::displayMessage, m_statusMessages, &StatusMessages::setMessage);
    connect(this, &MainWindow::displaySelectionMessage, m_statusMessages, &StatusMessages::setSelectionMessage);
    connect(this, &MainWindow::displayProgressMessage, m_statusMessages, &StatusMessages::setProgressMessage);
    connect(m_statusMessages, &StatusMessages::stopRequested, pCore.get(), &Core::stopProgressTask);
    connect(m_statusMessages, &StatusMessages::monitorRequested, this, [this](bool clip) { raiseMonitor(clip, true); });
    connect(m_statusMessages, &StatusMessages::errorReported, this, [](const QString &text) {
        KNotification::event(QStringLiteral("ErrorMessage"), text);
    });
    strip->setInitialProperties({{QStringLiteral("messages"), QVariant::fromValue(m_statusMessages)}});
    strip->loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("StatusStrip"));

    m_commands.add(QStringLiteral("normal_mode"), m_normalEditTool);
    m_commands.add(QStringLiteral("overwrite_mode"), m_overwriteEditTool);
    m_commands.add(QStringLiteral("insert_mode"), m_insertEditTool);

    KActionCategory *toolsActionCategory = new KActionCategory(i18n("Tools"), actionCollection());
    m_commands.add(QStringLiteral("select_tool"), m_buttonSelectTool, Qt::Key_S, toolsActionCategory);
    m_commands.add(QStringLiteral("razor_tool"), m_buttonRazorTool, Qt::Key_X, toolsActionCategory);
    m_commands.add(QStringLiteral("spacer_tool"), m_buttonSpacerTool, Qt::Key_M, toolsActionCategory);
    m_commands.add(QStringLiteral("ripple_tool"), m_buttonRippleTool, {}, toolsActionCategory);
    m_commands.add(QStringLiteral("slip_tool"), m_buttonSlipTool, {}, toolsActionCategory);
    m_commands.add(QStringLiteral("multicam_tool"), m_buttonMulticamTool, {}, toolsActionCategory);

    m_commands.add(QStringLiteral("automatic_transition"), m_buttonTimelineTags);
    m_commands.add(QStringLiteral("show_video_thumbs"), m_buttonVideoThumbs);
    m_commands.add(QStringLiteral("show_audio_thumbs"), m_buttonAudioThumbs);
    m_commands.add(QStringLiteral("show_markers"), m_buttonShowMarkers);
    m_commands.add(QStringLiteral("snap"), m_buttonSnap);
    m_commands.add(QStringLiteral("hide_overlay"), m_buttonHideClipOverlays);
    m_commands.add(QStringLiteral("zoom_fit"), m_buttonFitZoom);

#if defined(Q_OS_WIN)
    int glBackend = WunjoSettings::opengl_backend();
    QAction *openGLAuto = new QAction(i18n("Auto"), this);
    openGLAuto->setData(0);
    openGLAuto->setCheckable(true);
    openGLAuto->setChecked(glBackend == 0);

    QAction *openGLDesktop = new QAction(i18n("OpenGL"), this);
    openGLDesktop->setData(Qt::AA_UseDesktopOpenGL);
    openGLDesktop->setCheckable(true);
    openGLDesktop->setChecked(glBackend == Qt::AA_UseDesktopOpenGL);

    QAction *openGLES = new QAction(i18n("DirectX (ANGLE)"), this);
    openGLES->setData(Qt::AA_UseOpenGLES);
    openGLES->setCheckable(true);
    openGLES->setChecked(glBackend == Qt::AA_UseOpenGLES);

    QAction *openGLSoftware = new QAction(i18n("Software OpenGL"), this);
    openGLSoftware->setData(Qt::AA_UseSoftwareOpenGL);
    openGLSoftware->setCheckable(true);
    openGLSoftware->setChecked(glBackend == Qt::AA_UseSoftwareOpenGL);
    m_commands.add(QStringLiteral("opengl_auto"), openGLAuto);
    m_commands.add(QStringLiteral("opengl_desktop"), openGLDesktop);
    m_commands.add(QStringLiteral("opengl_es"), openGLES);
    m_commands.add(QStringLiteral("opengl_software"), openGLSoftware);
#endif

    m_commands.add(QStringLiteral("run_wizard"), i18n("Run Config Wizard…"), this, SLOT(slotRunWizard()), QIcon::fromTheme(QStringLiteral("tools-wizard")));

    // Settings > Language. main() applies the choice ([Language] ui) before the
    // first i18n() call, so it takes a restart. Only catalogs translated in
    // full, Wunjo's own strings included, are listed; the other po/ folders
    // still cover only what came from Kdenlive. Names are in their own
    // language, so someone who cannot read the current one finds theirs.
    {
        auto *languageMenu = new MenuModel(i18n("Language"), this);
        languageMenu->menuAction()->setIcon(QIcon::fromTheme(QStringLiteral("internet-services")));
        auto *languageGroup = new QActionGroup(languageMenu);
        const QString current = KSharedConfig::openConfig()->group(QStringLiteral("Language")).readEntry("ui", QString());
        const QList<QPair<QString, QString>> languages = {
            {i18n("System language"), QString()},
            {QStringLiteral("English"), QStringLiteral("en_US")},
            {QStringLiteral("Русский"), QStringLiteral("ru")},
            {QStringLiteral("Español"), QStringLiteral("es")},
            {QStringLiteral("Français"), QStringLiteral("fr")},
            {QStringLiteral("Italiano"), QStringLiteral("it")},
            {QStringLiteral("Nederlands"), QStringLiteral("nl")},
            {QStringLiteral("Polski"), QStringLiteral("pl")},
            {QStringLiteral("Português (Brasil)"), QStringLiteral("pt_BR")},
            {QStringLiteral("Türkçe"), QStringLiteral("tr")},
            {QStringLiteral("Українська"), QStringLiteral("uk")},
            {QStringLiteral("العربية"), QStringLiteral("ar")},
            {QStringLiteral("简体中文"), QStringLiteral("zh_CN")},
        };
        for (const auto &language : languages) {
            QAction *a = languageMenu->addAction(language.first);
            a->setCheckable(true);
            a->setChecked(language.second == current);
            languageGroup->addAction(a);
            const QString code = language.second;
            connect(a, &QAction::triggered, this, [this, code]() {
                KConfigGroup group(KSharedConfig::openConfig(), QStringLiteral("Language"));
                if (group.readEntry("ui", QString()) == code) {
                    return;
                }
                group.writeEntry("ui", code);
                group.sync();
                if (Prompt::choose(editorWindow(), i18n("The new language is used after Wunjo Make restarts."), i18n("Language"), i18n("Restart Now"),
                                   i18n("Later")) == Prompt::Primary) {
                    slotRestart(false);
                }
            });
        }
        if (languageGroup->checkedAction() == nullptr && !languageGroup->actions().isEmpty()) {
            languageGroup->actions().constFirst()->setChecked(true);
        }
        m_commands.add(QStringLiteral("app_language"), languageMenu->menuAction());
        actionCollection()->setShortcutsConfigurable(languageMenu->menuAction(), false);
    }

    m_commands.add(QStringLiteral("project_settings"), i18n("Project Settings…"), this, SLOT(slotEditProjectSettings()),
              QIcon::fromTheme(QStringLiteral("configure")));

    m_commands.add(QStringLiteral("project_render"), i18n("Render…"), this, SLOT(slotRenderProject()), QIcon::fromTheme(QStringLiteral("wunjo-render")),
              Qt::CTRL | Qt::Key_Return);

    m_commands.add(QStringLiteral("stop_project_render"), i18n("Stop Render"), this, SLOT(slotStopRenderProject()),
              QIcon::fromTheme(QStringLiteral("wunjo-render")));

    m_commands.add(QStringLiteral("project_clean"), i18n("Remove Unused Media"), this, SLOT(slotCleanProject()), QIcon::fromTheme(QStringLiteral("edit-clear-all")));

    QAction *resetAction = new QAction(QIcon::fromTheme(QStringLiteral("view-refresh")), i18n("Reset Configuration…"), this);
    m_commands.add(QStringLiteral("reset_config"), resetAction);
    connect(resetAction, &QAction::triggered, this, [&]() { slotRestart(true); });

    m_playZoneFromCursor =
        m_commands.add(QStringLiteral("monitor_play_zone_cursor"), i18n("Play Zone From Cursor"), pCore->monitorManager(), SLOT(slotPlayZoneFromCursor()),
                  QIcon::fromTheme(QStringLiteral("media-playback-start")), QKeySequence(), QStringLiteral("navandplayback"));

    m_playZone = m_commands.add(QStringLiteral("monitor_play_zone"), i18n("Play Zone"), pCore->monitorManager(), SLOT(slotPlayZone()),
                           QIcon::fromTheme(QStringLiteral("media-playback-start")), Qt::CTRL | Qt::Key_Space, QStringLiteral("navandplayback"));
    m_loopZone = m_commands.add(QStringLiteral("monitor_loop_zone"), i18n("Loop Zone"), pCore->monitorManager(), SLOT(slotLoopZone()),
                           QIcon::fromTheme(QStringLiteral("media-playback-start")), Qt::CTRL | Qt::SHIFT | Qt::Key_Space, QStringLiteral("navandplayback"));
    m_loopClip = new QAction(QIcon::fromTheme(QStringLiteral("media-playback-start")), i18n("Loop Selected Clip"), this);
    m_commands.add(QStringLiteral("monitor_loop_clip"), m_loopClip);
    m_loopClip->setEnabled(false);

    m_commands.add(QStringLiteral("transcode_clip"), i18n("Transcode Clips…"), this, SLOT(slotTranscodeClip()), QIcon::fromTheme(QStringLiteral("edit-copy")));
    QAction *exportAction = new QAction(QIcon::fromTheme(QStringLiteral("document-export")), i18n("OpenTimelineIO E&xport…"), this);
    m_otioExport = new OtioExport(this);
    connect(exportAction, &QAction::triggered, m_otioExport, &OtioExport::slotExport);
    m_commands.add(QStringLiteral("export_project"), exportAction);
    QAction *importAction = new QAction(QIcon::fromTheme(QStringLiteral("document-import")), i18n("OpenTimelineIO &Import…"), this);
    m_otioImport = new OtioImport(this);
    connect(importAction, &QAction::triggered, m_otioImport, &OtioImport::slotImport);
    m_commands.add(QStringLiteral("import_project"), importAction);

    m_commands.add(QStringLiteral("archive_project"), i18n("Archive Project…"), this, SLOT(slotArchiveProject()),
              QIcon::fromTheme(QStringLiteral("document-save-all")));
    m_commands.add(QStringLiteral("switch_monitor"), i18n("Switch Monitor"), this, SLOT(slotSwitchMonitors()), QIcon(), Qt::Key_T);
    m_commands.add(QStringLiteral("focus_timecode"), i18n("Focus Timecode"), this, SLOT(slotFocusTimecode()), QIcon(), Qt::Key_Equal);
    m_commands.add(QStringLiteral("expand_timeline_clip"), i18n("Expand Clip"), this, SLOT(slotExpandClip()), QIcon::fromTheme(QStringLiteral("document-open")));

    QAction *overlayInfo = new QAction(QIcon::fromTheme(QStringLiteral("help-hint")), i18n("Monitor Info Overlay"), this);
    m_commands.add(QStringLiteral("monitor_overlay"), overlayInfo, {}, QStringLiteral("monitor"));
    overlayInfo->setCheckable(true);
    overlayInfo->setData(Monitor::InfoOverlay);

    QAction *overlayTCInfo = new QAction(QIcon::fromTheme(QStringLiteral("help-hint")), i18n("Monitor Overlay Timecode"), this);
    m_commands.add(QStringLiteral("monitor_overlay_tc"), overlayTCInfo, {}, QStringLiteral("monitor"));
    overlayTCInfo->setCheckable(true);
    overlayTCInfo->setData(Monitor::TimecodeOverlay);

    QAction *overlayFpsInfo = new QAction(QIcon::fromTheme(QStringLiteral("help-hint")), i18n("Monitor Overlay Playback Fps"), this);
    m_commands.add(QStringLiteral("monitor_overlay_fps"), overlayFpsInfo, {}, QStringLiteral("monitor"));
    overlayFpsInfo->setCheckable(true);
    overlayFpsInfo->setData(Monitor::PlaybackFpsOverlay);

    QAction *overlayMarkerInfo = new QAction(QIcon::fromTheme(QStringLiteral("help-hint")), i18n("Monitor Overlay Markers"), this);
    m_commands.add(QStringLiteral("monitor_overlay_markers"), overlayMarkerInfo, {}, QStringLiteral("monitor"));
    overlayMarkerInfo->setCheckable(true);
    overlayMarkerInfo->setData(Monitor::MarkersOverlay);

    QAction *overlayAudioInfo = new QAction(QIcon::fromTheme(QStringLiteral("help-hint")), i18n("Monitor Overlay Audio Waveform"), this);
    m_commands.add(QStringLiteral("monitor_overlay_audiothumb"), overlayAudioInfo, {}, QStringLiteral("monitor"));
    overlayAudioInfo->setCheckable(true);
    overlayAudioInfo->setData(Monitor::AudioWaveformOverlay);

    QAction *overlayClipJobs = new QAction(QIcon::fromTheme(QStringLiteral("help-hint")), i18n("Monitor Overlay Clip Jobs"), this);
    m_commands.add(QStringLiteral("monitor_overlay_clipjobs"), overlayClipJobs, {}, QStringLiteral("monitor"));
    overlayClipJobs->setCheckable(true);
    overlayClipJobs->setData(Monitor::ClipJobsOverlay);

    connect(overlayInfo, &QAction::toggled, this, [&, overlayTCInfo, overlayFpsInfo, overlayMarkerInfo, overlayAudioInfo, overlayClipJobs](bool toggled) {
        overlayTCInfo->setEnabled(toggled);
        overlayFpsInfo->setEnabled(toggled);
        overlayMarkerInfo->setEnabled(toggled);
        overlayAudioInfo->setEnabled(toggled);
        overlayClipJobs->setEnabled(toggled);
    });

    // Monitor resolution scaling
    KActionCategory *resolutionActionCategory = new KActionCategory(i18n("Preview Resolution"), actionCollection());
    m_scaleGroup = new QActionGroup(this);
    m_scaleGroup->setExclusive(true);
    m_scaleGroup->setEnabled(!WunjoSettings::external_display());
    QAction *scale_no = new QAction(i18n("Full Resolution (1:1)"), m_scaleGroup);
    m_commands.add(QStringLiteral("scale_no_preview"), scale_no, QKeySequence(), resolutionActionCategory);
    scale_no->setCheckable(true);
    scale_no->setData(0);
    QAction *scale_1 = new QAction(i18n("1080p"), m_scaleGroup);
    m_commands.add(QStringLiteral("scale_1_preview"), scale_1, QKeySequence(), resolutionActionCategory);
    scale_1->setCheckable(true);
    scale_1->setData(1);
    QAction *scale_2 = new QAction(i18n("720p"), m_scaleGroup);
    m_commands.add(QStringLiteral("scale_2_preview"), scale_2, QKeySequence(), resolutionActionCategory);
    scale_2->setCheckable(true);
    scale_2->setData(2);
    QAction *scale_4 = new QAction(i18n("540p"), m_scaleGroup);
    m_commands.add(QStringLiteral("scale_4_preview"), scale_4, QKeySequence(), resolutionActionCategory);
    scale_4->setCheckable(true);
    scale_4->setData(4);
    QAction *scale_8 = new QAction(i18n("360p"), m_scaleGroup);
    m_commands.add(QStringLiteral("scale_8_preview"), scale_8, QKeySequence(), resolutionActionCategory);
    scale_8->setCheckable(true);
    scale_8->setData(8);
    QAction *scale_16 = new QAction(i18n("270p"), m_scaleGroup);
    m_commands.add(QStringLiteral("scale_16_preview"), scale_16, QKeySequence(), resolutionActionCategory);
    scale_16->setCheckable(true);
    scale_16->setData(16);
    connect(pCore->monitorManager(), &MonitorManager::scalingChanged, this, [scale_1, scale_2, scale_4, scale_8, scale_16, scale_no]() {
        switch (WunjoSettings::previewScaling()) {
        case 1:
            scale_1->setChecked(true);
            break;
        case 2:
            scale_2->setChecked(true);
            break;
        case 4:
            scale_4->setChecked(true);
            break;
        case 8:
            scale_8->setChecked(true);
            break;
        case 16:
            scale_16->setChecked(true);
            break;
        default:
            scale_no->setChecked(true);
            break;
        }
    });
    Q_EMIT pCore->monitorManager()->scalingChanged();
    connect(m_scaleGroup, &QActionGroup::triggered, this, [](QAction *ac) {
        int scaling = ac->data().toInt();
        WunjoSettings::setPreviewScaling(scaling);
        // Clear timeline selection so that any qml monitor scene is reset
        Q_EMIT pCore->monitorManager()->updatePreviewScaling();
    });

    QAction *dropFrames = new QAction(QIcon(), i18n("Real Time (drop frames)"), this);
    dropFrames->setCheckable(true);
    dropFrames->setChecked(WunjoSettings::monitor_dropframes());
    m_commands.add(QStringLiteral("mlt_realtime"), dropFrames);
    connect(dropFrames, &QAction::toggled, this, &MainWindow::slotSwitchDropFrames);

    QAction *insertBinZone = m_commands.add(QStringLiteral("insert_project_tree"), i18n("Insert Zone in Project Bin"), this, SLOT(slotInsertZoneToTree()),
                                       QIcon::fromTheme(QStringLiteral("wunjo-add-clip")), Qt::CTRL | Qt::Key_I);
    insertBinZone->setWhatsThis(xi18nc("@info:whatsthis", "Creates a new clip in the project bin from the defined zone."));

    // TODO: Make these 2 shortcuts context aware to avoid conflict with media browser
    m_commands.add(QStringLiteral("monitor_seek_snap_backward"), i18n("Go to Previous Snap Point"), this, SLOT(slotSnapRewind()),
              QIcon::fromTheme(QStringLiteral("media-seek-backward")), Qt::ALT | Qt::Key_Left, QStringLiteral("navandplayback"));
    m_commands.add(QStringLiteral("monitor_seek_snap_forward"), i18n("Go to Next Snap Point"), this, SLOT(slotSnapForward()),
              QIcon::fromTheme(QStringLiteral("media-seek-forward")), Qt::ALT | Qt::Key_Right, QStringLiteral("navandplayback"));

    m_commands.add(QStringLiteral("seek_clip_start"), i18n("Go to Clip Start"), this, SLOT(slotClipStart()), QIcon::fromTheme(QStringLiteral("media-seek-backward")),
              Qt::Key_Home, QStringLiteral("navandplayback"));
    m_commands.add(QStringLiteral("seek_clip_end"), i18n("Go to Clip End"), this, SLOT(slotClipEnd()), QIcon::fromTheme(QStringLiteral("media-seek-forward")),
              Qt::Key_End, QStringLiteral("navandplayback"));
    m_commands.add(QStringLiteral("monitor_seek_guide_backward"), i18n("Go to Previous Marker"), this, SLOT(slotGuideRewind()),
              QIcon::fromTheme(QStringLiteral("media-seek-backward")), Qt::CTRL | Qt::Key_Left, QStringLiteral("navandplayback"));
    m_commands.add(QStringLiteral("monitor_seek_guide_forward"), i18n("Go to Next Marker"), this, SLOT(slotGuideForward()),
              QIcon::fromTheme(QStringLiteral("media-seek-forward")), Qt::CTRL | Qt::Key_Right, QStringLiteral("navandplayback"));
    m_commands.add(QStringLiteral("align_playhead"), i18n("Align Playhead to Mouse Position"), this, SLOT(slotAlignPlayheadToMousePos()), QIcon(), Qt::Key_P,
              QStringLiteral("navandplayback"));

    m_commands.add(QStringLiteral("grab_item"), i18n("Grab Current Item"), this, SLOT(slotGrabItem()), QIcon::fromTheme(QStringLiteral("transform-move")),
              Qt::SHIFT | Qt::Key_G);

    QAction *overwriteZone = m_commands.add(QStringLiteral("overwrite_to_in_point"), i18n("Overwrite Clip Zone in Timeline"), this, SLOT(slotInsertClipOverwrite()),
                                       QIcon::fromTheme(QStringLiteral("timeline-overwrite")), Qt::Key_B);
    overwriteZone->setWhatsThis(xi18nc("@info:whatsthis", "When clicked the zone of the clip currently selected in the project bin is inserted at the playhead "
                                                          "position in the active timeline. Clips at the insert position are cut and overwritten."));
    QAction *insertZone = m_commands.add(QStringLiteral("insert_to_in_point"), i18n("Insert Clip Zone in Timeline"), this, SLOT(slotInsertClipInsert()),
                                    QIcon::fromTheme(QStringLiteral("timeline-insert")), Qt::Key_V);
    insertZone->setWhatsThis(xi18nc("@info:whatsthis", "When clicked the zone of the clip currently selected in the project bin is inserted at the playhead "
                                                       "position in the active timeline. Clips at the insert position are cut and shifted to the right."));
    QAction *extractZone = m_commands.add(QStringLiteral("remove_extract"), i18n("Extract Timeline Zone"), this, SLOT(slotExtractZone()),
                                     QIcon::fromTheme(QStringLiteral("timeline-extract")), Qt::SHIFT | Qt::Key_X);
    extractZone->setWhatsThis(xi18nc("@info:whatsthis", "Click to delete the timeline zone from the timeline. All clips to the right are shifted left."));
    QAction *liftZone = m_commands.add(QStringLiteral("remove_lift"), i18n("Lift Timeline Zone"), this, SLOT(slotLiftZone()),
                                  QIcon::fromTheme(QStringLiteral("timeline-lift")), Qt::Key_Z);
    liftZone->setWhatsThis(xi18nc("@info:whatsthis", "Click to delete the timeline zone from the timeline. All clips to the right stay in position."));
    QAction *addPreviewZone = m_commands.add(QStringLiteral("set_render_timeline_zone"), i18n("Add Preview Zone"), this, SLOT(slotDefinePreviewRender()),
                                        QIcon::fromTheme(QStringLiteral("preview-add-zone")));
    addPreviewZone->setWhatsThis(xi18nc("@info:whatsthis", "Add the currently defined timeline/selection zone as a preview render zone"));
    QAction *removePreviewZone = m_commands.add(QStringLiteral("unset_render_timeline_zone"), i18n("Remove Preview Zone"), this, SLOT(slotRemovePreviewRender()),
                                           QIcon::fromTheme(QStringLiteral("preview-remove-zone")));
    removePreviewZone->setWhatsThis(xi18nc(
        "@info:whatsthis",
        "Removes the currently defined timeline/selection zone from the preview render zone. Note that this can leave gaps in the preview render zones."));
    QAction *removeAllPreviewZone = m_commands.add(QStringLiteral("clear_render_timeline_zone"), i18n("Remove All Preview Zones"), this,
                                              SLOT(slotClearPreviewRender()), QIcon::fromTheme(QStringLiteral("preview-remove-all")));
    removeAllPreviewZone->setWhatsThis(xi18nc("@info:whatsthis", "Remove all preview render zones."));
    QAction *startPreviewRender = m_commands.add(QStringLiteral("prerender_timeline_zone"), i18n("Start Preview Render"), this, SLOT(slotPreviewRender()),
                                            QIcon::fromTheme(QStringLiteral("preview-render-on")), QKeySequence(Qt::SHIFT | Qt::Key_Return));
    startPreviewRender->setWhatsThis(xi18nc("@info:whatsthis",
                                            "Click to start the rendering of all preview zones (recommended for areas with complex and many effects).<nl/>"
                                            "Click on the down-arrow icon to get a list of options (for example: add preview render zone, remove all zones)."));
    m_commands.add(QStringLiteral("stop_prerender_timeline"), i18n("Stop Preview Render"), this, SLOT(slotStopPreviewRender()),
              QIcon::fromTheme(QStringLiteral("preview-render-off")));

    m_commands.add(QStringLiteral("select_timeline_zone"), i18n("Adjust Timeline Zone to Selection"), this, SLOT(slotSelectTimelineZone()),
              QIcon::fromTheme(QStringLiteral("edit-select")), Qt::SHIFT | Qt::Key_Z);
    m_commands.add(QStringLiteral("select_timeline_clip"), i18n("Select Clip"), this, SLOT(slotSelectTimelineClip()),
              QIcon::fromTheme(QStringLiteral("edit-select")), Qt::Key_Plus);
    m_commands.add(QStringLiteral("deselect_timeline_clip"), i18n("Deselect Clip"), this, SLOT(slotDeselectTimelineClip()),
              QIcon::fromTheme(QStringLiteral("edit-select")), Qt::Key_Minus);
    m_commands.add(QStringLiteral("select_add_timeline_clip"), i18n("Add Clip to Selection"), this, SLOT(slotSelectAddTimelineClip()),
              QIcon::fromTheme(QStringLiteral("edit-select")), Qt::ALT | Qt::Key_Plus);
    m_commands.add(QStringLiteral("select_timeline_transition"), i18n("Select Transition"), this, SLOT(slotSelectTimelineTransition()),
              QIcon::fromTheme(QStringLiteral("edit-select")), Qt::SHIFT | Qt::Key_Plus);
    m_commands.add(QStringLiteral("deselect_timeline_transition"), i18n("Deselect Transition"), this, SLOT(slotDeselectTimelineTransition()),
              QIcon::fromTheme(QStringLiteral("edit-select")), Qt::SHIFT | Qt::Key_Minus);
    m_commands.add(QStringLiteral("select_add_timeline_transition"), i18n("Add Transition to Selection"), this, SLOT(slotSelectAddTimelineTransition()),
              QIcon::fromTheme(QStringLiteral("edit-select")), Qt::ALT | Qt::SHIFT | Qt::Key_Plus);

    m_commands.add(QStringLiteral("delete_all_clip_markers"), i18n("Delete All Markers"), this, SLOT(slotDeleteAllClipMarkers()),
              QIcon::fromTheme(QStringLiteral("edit-delete")));
    m_commands.add(QStringLiteral("add_marker_guide_quickly"), i18n("Add Marker Quickly"), this, SLOT(slotAddMarkerGuideQuickly()),
              QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(Qt::KeypadModifier | Qt::Key_Asterisk));

    QAction *addMarkerWithCategory1 =
        m_commands.add(QStringLiteral("add_marker_guide_1"), i18n("Add Marker Category 1"), this, SLOT(slotAddMarkerWithCategory()),
                  QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(Qt::KeypadModifier | Qt::Key_1), QStringLiteral("guidecategorynumber"));
    addMarkerWithCategory1->setData(1);
    QAction *addMarkerWithCategory2 =
        m_commands.add(QStringLiteral("add_marker_guide_2"), i18n("Add Marker Category 2"), this, SLOT(slotAddMarkerWithCategory()),
                  QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(Qt::KeypadModifier | Qt::Key_2), QStringLiteral("guidecategorynumber"));
    addMarkerWithCategory2->setData(2);
    QAction *addMarkerWithCategory3 =
        m_commands.add(QStringLiteral("add_marker_guide_3"), i18n("Add Marker Category 3"), this, SLOT(slotAddMarkerWithCategory()),
                  QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(Qt::KeypadModifier | Qt::Key_3), QStringLiteral("guidecategorynumber"));
    addMarkerWithCategory3->setData(3);
    QAction *addMarkerWithCategory4 =
        m_commands.add(QStringLiteral("add_marker_guide_4"), i18n("Add Marker Category 4"), this, SLOT(slotAddMarkerWithCategory()),
                  QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(Qt::KeypadModifier | Qt::Key_4), QStringLiteral("guidecategorynumber"));
    addMarkerWithCategory4->setData(4);
    QAction *addMarkerWithCategory5 =
        m_commands.add(QStringLiteral("add_marker_guide_5"), i18n("Add Marker Category 5"), this, SLOT(slotAddMarkerWithCategory()),
                  QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(Qt::KeypadModifier | Qt::Key_5), QStringLiteral("guidecategorynumber"));
    addMarkerWithCategory5->setData(5);
    QAction *addMarkerWithCategory6 =
        m_commands.add(QStringLiteral("add_marker_guide_6"), i18n("Add Marker Category 6"), this, SLOT(slotAddMarkerWithCategory()),
                  QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(Qt::KeypadModifier | Qt::Key_6), QStringLiteral("guidecategorynumber"));
    addMarkerWithCategory6->setData(6);
    QAction *addMarkerWithCategory7 =
        m_commands.add(QStringLiteral("add_marker_guide_7"), i18n("Add Marker Category 7"), this, SLOT(slotAddMarkerWithCategory()),
                  QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(Qt::KeypadModifier | Qt::Key_7), QStringLiteral("guidecategorynumber"));
    addMarkerWithCategory7->setData(7);
    QAction *addMarkerWithCategory8 =
        m_commands.add(QStringLiteral("add_marker_guide_8"), i18n("Add Marker Category 8"), this, SLOT(slotAddMarkerWithCategory()),
                  QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(Qt::KeypadModifier | Qt::Key_8), QStringLiteral("guidecategorynumber"));
    addMarkerWithCategory8->setData(8);
    QAction *addMarkerWithCategory9 =
        m_commands.add(QStringLiteral("add_marker_guide_9"), i18n("Add Marker Category 9"), this, SLOT(slotAddMarkerWithCategory()),
                  QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(Qt::KeypadModifier | Qt::Key_9), QStringLiteral("guidecategorynumber"));
    addMarkerWithCategory9->setData(9);
    QAction *addMarkerWithCategory10 =
        m_commands.add(QStringLiteral("add_marker_guide_10"), i18n("Add Marker Category 10"), this, SLOT(slotAddMarkerWithCategory()),
                  QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(Qt::KeypadModifier | Qt::Key_0), QStringLiteral("guidecategorynumber"));
    addMarkerWithCategory10->setData(10);

    // Clip actions. We set some category info on the action data to enable/disable it contextually in timelinecontroller
    KActionCategory *clipActionCategory = m_commands.category(QStringLiteral("timelineselection"), i18n("Current Selection"));

    QAction *addMarker = m_commands.add(QStringLiteral("add_clip_marker"), i18n("Add Marker"), this, SLOT(slotAddClipMarker()),
                                   QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(), clipActionCategory);
    addMarker->setData('P');

    QAction *delMarker = m_commands.add(QStringLiteral("delete_clip_marker"), i18n("Delete Marker"), this, SLOT(slotDeleteClipMarker()),
                                   QIcon::fromTheme(QStringLiteral("bookmark-remove")), QKeySequence(), clipActionCategory);
    delMarker->setData('P');

    QAction *editClipMarker = m_commands.add(QStringLiteral("edit_clip_marker"), i18n("Edit Marker…"), this, SLOT(slotEditClipMarker()),
                                        QIcon::fromTheme(QStringLiteral("bookmark-edit")), QKeySequence(), clipActionCategory);
    editClipMarker->setObjectName(QStringLiteral("edit_marker"));
    editClipMarker->setData('P');

    QAction *splitAudio = m_commands.add(QStringLiteral("clip_split"), i18n("Restore Audio"), this, SLOT(slotSplitAV()),
                                    QIcon::fromTheme(QStringLiteral("document-new")), QKeySequence(), clipActionCategory);
    // "S" will be handled specifically to change the action name depending on current selection
    splitAudio->setData('S');
    splitAudio->setEnabled(false);

    QAction *extractClip = m_commands.add(QStringLiteral("extract_clip"), i18n("Extract Clip"), this, SLOT(slotExtractClip()),
                                     QIcon::fromTheme(QStringLiteral("timeline-extract")), QKeySequence(Qt::SHIFT | Qt::Key_Delete), clipActionCategory);
    extractClip->setData('C');
    extractClip->setEnabled(false);

    QAction *extractToBin =
        m_commands.add(QStringLiteral("save_to_bin"), i18n("Save Clip Part to Bin"), this, SLOT(slotSaveZoneToBin()), QIcon(), QKeySequence(), clipActionCategory);
    extractToBin->setData('C');
    extractToBin->setEnabled(false);

    QAction *switchEnable =
        m_commands.add(QStringLiteral("clip_switch"), i18n("Disable Clip"), this, SLOT(slotSwitchClip()), QIcon(), QKeySequence(), clipActionCategory);
    // "W" will be handled specifically to change the action name depending on current selection
    switchEnable->setData('W');
    switchEnable->setEnabled(false);

    // Audio reference
    QAction *setAudioAlignReference = m_commands.add(QStringLiteral("set_audio_align_ref"), i18n("Set Audio Reference"), this, SLOT(slotSetAudioAlignReference()),
                                                QIcon(), QKeySequence(), clipActionCategory);
    // "A" as data means this action should only be available for clips with audio
    setAudioAlignReference->setData('A');
    setAudioAlignReference->setEnabled(false);

    QAction *alignAudio =
        m_commands.add(QStringLiteral("align_audio"), i18n("Align Audio to Reference"), this, SLOT(slotAlignAudio()), QIcon(), QKeySequence(), clipActionCategory);
    // "A" as data means this action should only be available for clips with audio
    // alignAudio->setData('A');
    alignAudio->setEnabled(false);

    // Timecode reference
    QAction *setTimecodeReference = m_commands.add(QStringLiteral("set_timecode_ref"), i18n("Set Timecode Reference"), this, SLOT(slotSetTimecodeReference()),
                                              QIcon(), QKeySequence(), clipActionCategory);
    setTimecodeReference->setEnabled(false);
    QAction *alignTimecode = m_commands.add(QStringLiteral("align_timecode"), i18n("Align Timecode to Reference"), this, SLOT(slotAlignTimecode()), QIcon(),
                                       QKeySequence(), clipActionCategory);
    alignTimecode->setEnabled(false);

    QAction *act = m_commands.add(QStringLiteral("edit_item_duration"), i18n("Edit Duration"), this, SLOT(slotEditItemDuration()),
                             QIcon::fromTheme(QStringLiteral("measure")), QKeySequence(), clipActionCategory);
    act->setEnabled(false);

    act = m_commands.add(QStringLiteral("edit_item_speed"), i18n("Change Speed"), this, SLOT(slotEditItemSpeed()), QIcon::fromTheme(QStringLiteral("speedometer")),
                    QKeySequence(), clipActionCategory);
    // "Q" as data means this action should only be available if the item is not endless and has no time remap
    act->setData('Q');
    act->setEnabled(false);

    act = m_commands.add(QStringLiteral("edit_item_remap"), i18n("Time Remap"), this, SLOT(slotRemapItemTime()), QIcon::fromTheme(QStringLiteral("speedometer")),
                    QKeySequence(), clipActionCategory);
    // "R" as data means this action should only be available if the item is not endless and has no speed effect
    act->setData('R');
    act->setCheckable(true);
    act->setEnabled(false);

    act = m_commands.add(QStringLiteral("clip_in_project_tree"), i18n("Clip in Project Bin"), this, SLOT(slotClipInProjectTree()),
                    QIcon::fromTheme(QStringLiteral("find-location")), QKeySequence(), clipActionCategory);
    act->setEnabled(false);
    // "C" as data means this action should only be available for clips - not for compositions
    act->setData('C');
    m_commands.add(QStringLiteral("search_bin"), i18n("Search Bin Clip…"), this, SLOT(slotSearchBin()), QIcon::fromTheme(QStringLiteral("edit-find")));

    m_commands.add(QStringLiteral("cut_timeline_clip"), i18n("Cut Clip"), this, SLOT(slotCutTimelineClip()), QIcon::fromTheme(QStringLiteral("edit-cut")),
              Qt::SHIFT | Qt::Key_R);

    m_commands.add(QStringLiteral("replace_timeline_clip"), i18n("Replace with Bin Selection"), this, SLOT(slotReplaceTimelineClip()),
              QIcon::fromTheme(QStringLiteral("edit-find-replace")), QKeySequence());
    act->setData('C');

    m_commands.add(QStringLiteral("cut_timeline_all_clips"), i18n("Cut All Clips"), this, SLOT(slotCutTimelineAllClips()),
              QIcon::fromTheme(QStringLiteral("edit-cut")), Qt::CTRL | Qt::SHIFT | Qt::Key_R);

    m_commands.add(QStringLiteral("delete_timeline_clip"), i18n("Delete Selected Item"), this, SLOT(slotDeleteItem()),
              QIcon::fromTheme(QStringLiteral("edit-delete")), Qt::Key_Delete);

    QAction *resizeStart = new QAction(QIcon(), i18n("Resize Item Start"), this);
    m_commands.add(QStringLiteral("resize_timeline_clip_start"), resizeStart, QKeySequence(Qt::Key_ParenLeft));
    connect(resizeStart, &QAction::triggered, this, &MainWindow::slotResizeItemStart);

    QAction *resizeEnd = new QAction(QIcon(), i18n("Resize Item End"), this);
    m_commands.add(QStringLiteral("resize_timeline_clip_end"), resizeEnd, QKeySequence(Qt::Key_ParenRight));
    connect(resizeEnd, &QAction::triggered, this, &MainWindow::slotResizeItemEnd);

    QAction *pasteEffects = m_commands.add(QStringLiteral("paste_effects"), i18n("Paste Effects"), this, SLOT(slotPasteEffects()),
                                      QIcon::fromTheme(QStringLiteral("edit-paste")), QKeySequence(), clipActionCategory);
    pasteEffects->setEnabled(false);
    // "C" as data means this action should only be available for clips - not for compositions
    pasteEffects->setData('C');

    QAction *delEffects = new QAction(QIcon::fromTheme(QStringLiteral("edit-delete")), i18n("Remove Effects"), this);
    m_commands.add(QStringLiteral("delete_effects"), delEffects, QKeySequence(), clipActionCategory);
    delEffects->setEnabled(false);
    // "C" as data means this action should only be available for clips - not for compositions
    delEffects->setData('C');
    connect(delEffects, &QAction::triggered, this, [this]() { getCurrentTimeline()->controller()->deleteEffects(); });

    QAction *groupClip = m_commands.add(QStringLiteral("group_clip"), i18n("Group Clips"), this, SLOT(slotGroupClips()),
                                   QIcon::fromTheme(QStringLiteral("object-group")), Qt::CTRL | Qt::Key_G, clipActionCategory);
    // "G" as data means this action should only be available for multiple items selection
    groupClip->setData('G');
    groupClip->setEnabled(false);

    QAction *ungroupClip = m_commands.add(QStringLiteral("ungroup_clip"), i18n("Ungroup Clips"), this, SLOT(slotUnGroupClips()),
                                     QIcon::fromTheme(QStringLiteral("object-ungroup")), QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_G), clipActionCategory);
    // "U" as data means this action should only be available if selection is a group
    ungroupClip->setData('U');
    ungroupClip->setEnabled(false);

    QAction *sentToSequence = m_commands.add(QStringLiteral("send_sequence"), i18n("Create Sequence from Selection"), this, SLOT(slotCreateSequenceFromSelection()),
                                        QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(), clipActionCategory);
    sentToSequence->setWhatsThis(
        xi18nc("@info:whatsthis", "Adds the clip(s) currently selected in the timeline to a new sequence clip that can be opened in another timeline tab."));
    sentToSequence->setData('G');
    sentToSequence->setEnabled(false);

    QAction *copyToSequence = m_commands.add(QStringLiteral("copy_to_sequence"), i18n("Copy Selection to New Sequence"), this, SLOT(slotCopyAndCreateSequenceFromSelection()),
                                        QIcon::fromTheme(QStringLiteral("bookmark-new")), QKeySequence(), clipActionCategory);
    copyToSequence->setWhatsThis(
        xi18nc("@info:whatsthis", "Copy the clip(s) currently selected in the timeline to a new sequence clip that can be opened in another timeline tab."));
    copyToSequence->setData('G');
    copyToSequence->setEnabled(false);

    act = clipActionCategory->addAction(KStandardActions::Cut, this, &MainWindow::slotCut);
    act->setEnabled(false);

    act = clipActionCategory->addAction(KStandardActions::Copy, this, &MainWindow::slotCopy);
    act->setEnabled(false);

    actionCollection()->addAction(KStandardActions::Paste, this, &MainWindow::slotPaste);

    // Keyframe actions
    m_assetPanel = new AssetPanel(this);
    KActionCategory *kfActions = new KActionCategory(i18n("Effect Keyframes"), actionCollection());
    m_commands.add(QStringLiteral("keyframe_add"), i18n("Add/Remove Keyframe"), m_assetPanel, SLOT(slotAddRemoveKeyframe()),
              QIcon::fromTheme(QStringLiteral("keyframe-add")), QKeySequence(), kfActions);
    m_commands.add(QStringLiteral("keyframe_next"), i18n("Go to next keyframe"), m_assetPanel, SLOT(slotNextKeyframe()),
              QIcon::fromTheme(QStringLiteral("keyframe-next")), QKeySequence(), kfActions);
    m_commands.add(QStringLiteral("keyframe_previous"), i18n("Go to previous keyframe"), m_assetPanel, SLOT(slotPreviousKeyframe()),
              QIcon::fromTheme(QStringLiteral("keyframe-previous")), QKeySequence(), kfActions);


    m_commands.add(QStringLiteral("insert_space"), i18n("Insert Space…"), this, SLOT(slotInsertSpace()));
    m_commands.add(QStringLiteral("delete_space"), i18n("Remove Space"), this, SLOT(slotRemoveSpace()));
    m_commands.add(QStringLiteral("delete_all_spaces"), i18n("Remove All Spaces After Cursor"), this, SLOT(slotRemoveAllSpacesInTrack()));
    m_commands.add(QStringLiteral("delete_all_clips"), i18n("Remove All Clips After Cursor"), this, SLOT(slotRemoveAllClipsInTrack()));
    m_commands.add(QStringLiteral("delete_space_all_tracks"), i18n("Remove Space in All Tracks"), this, SLOT(slotRemoveSpaceInAllTracks()));

    KActionCategory *timelineActions = m_commands.category(QStringLiteral("timeline"), i18n("Tracks"));
    QAction *insertTrack = new QAction(QIcon(), i18nc("@action", "Insert Track…"), this);
    connect(insertTrack, &QAction::triggered, this, &MainWindow::slotInsertTrack);
    timelineActions->addAction(QStringLiteral("insert_track"), insertTrack);

    QAction *autoTrackHeight = new QAction(QIcon(), i18n("Fit all Tracks in View"), this);
    autoTrackHeight->setCheckable(true);
    autoTrackHeight->setChecked(WunjoSettings::autotrackheight());
    connect(autoTrackHeight, &QAction::triggered, this, &MainWindow::slotAutoTrackHeight);
    timelineActions->addAction(QStringLiteral("fit_all_tracks"), autoTrackHeight);

    QAction *masterEffectStack = new QAction(QIcon::fromTheme(QStringLiteral("video-mlt-playlist")), i18n("Sequence effects"), this);
    connect(masterEffectStack, &QAction::triggered, this, [&]() {
        pCore->monitorManager()->activateMonitor(Wunjo::ProjectMonitor);
        getCurrentTimeline()->controller()->showMasterEffects();
        m_effectStackDock->open();
        m_effectStackDock->setAsCurrentTab();
    });
    timelineActions->addAction(QStringLiteral("master_effects"), masterEffectStack);

    QAction *switchTrackTarget = new QAction(QIcon(), i18n("Switch Track Target Audio Stream"), this);
    connect(switchTrackTarget, &QAction::triggered, this, &MainWindow::slotSwitchTrackAudioStream);
    timelineActions->addAction(QStringLiteral("switch_target_stream"), switchTrackTarget);
    actionCollection()->setDefaultShortcut(switchTrackTarget, Qt::Key_Apostrophe);

    QAction *deleteTrack = new QAction(QIcon(), i18n("Delete Track…"), this);
    connect(deleteTrack, &QAction::triggered, this, &MainWindow::slotDeleteTrack);
    timelineActions->addAction(QStringLiteral("delete_track"), deleteTrack);
    deleteTrack->setData("delete_track");

    QAction *moveTrackUp = new QAction(QIcon::fromTheme(QStringLiteral("go-up")), i18n("Move Track Up"), this);
    connect(moveTrackUp, &QAction::triggered, this, &MainWindow::slotMoveTrackUp);
    timelineActions->addAction(QStringLiteral("move_track_up"), moveTrackUp);

    QAction *moveTrackDown = new QAction(QIcon::fromTheme(QStringLiteral("go-down")), i18n("Move Track Down"), this);
    connect(moveTrackDown, &QAction::triggered, this, &MainWindow::slotMoveTrackDown);
    timelineActions->addAction(QStringLiteral("move_track_down"), moveTrackDown);

    QAction *showAudio = new QAction(QIcon(), i18n("Show Record Controls"), this);
    connect(showAudio, &QAction::triggered, this, &MainWindow::slotShowTrackRec);
    timelineActions->addAction(QStringLiteral("show_track_record"), showAudio);
    showAudio->setCheckable(true);
    showAudio->setData("show_track_record");

    QAction *selectTrack = new QAction(QIcon(), i18n("Select All in Current Track"), this);
    connect(selectTrack, &QAction::triggered, this, &MainWindow::slotSelectTrack);
    timelineActions->addAction(QStringLiteral("select_track"), selectTrack);

    QAction *selectAll = KStandardAction::selectAll(this, SLOT(slotSelectAllTracks()), this);
    selectAll->setIcon(QIcon::fromTheme(QStringLiteral("edit-select-all")));
    selectAll->setShortcutContext(Qt::WidgetWithChildrenShortcut);
    timelineActions->addAction(QStringLiteral("select_all_tracks"), selectAll);

    QAction *unselectAll = KStandardAction::deselect(this, SLOT(slotUnselectAllTracks()), this);
    unselectAll->setIcon(QIcon::fromTheme(QStringLiteral("edit-select-none")));
    unselectAll->setShortcutContext(Qt::WidgetWithChildrenShortcut);
    timelineActions->addAction(QStringLiteral("unselect_all_tracks"), unselectAll);


    // Cached data management
    m_commands.add(QStringLiteral("manage_cache"), i18n("Manage Cached Data…"), this, SLOT(slotManageCache()),
              QIcon::fromTheme(QStringLiteral("network-server-database")));

    QAction *disablePreview = new QAction(i18n("Disable Timeline Preview"), this);
    disablePreview->setCheckable(true);
    m_commands.add(QStringLiteral("disable_preview"), disablePreview);

    m_commands.add(QStringLiteral("add_sequence_marker"), i18n("Add/Remove Timeline Marker"), this, SLOT(slotAddGuide()),
              QIcon::fromTheme(QStringLiteral("bookmarks")), Qt::Key_G);
    m_commands.add(QStringLiteral("delete_sequence_marker"), i18n("Delete Timeline Marker"), this, SLOT(slotDeleteGuide()),
              QIcon::fromTheme(QStringLiteral("bookmark-remove")));
    m_commands.add(QStringLiteral("delete_all_sequence_markers"), i18n("Delete All Timeline Markers"), this, SLOT(slotDeleteAllSequenceMarkers()),
              QIcon::fromTheme(QStringLiteral("edit-delete")));
    m_commands.add(QStringLiteral("add_markers_at_gaps"), i18n("Identify Gaps"), this, SLOT(slotAddMarkersAtGaps()),
              QIcon::fromTheme(QStringLiteral("bookmark-new")));
    m_commands.add(QStringLiteral("edit_sequence_marker"), i18n("Edit Timeline Marker…"), this, SLOT(slotEditGuide()),
              QIcon::fromTheme(QStringLiteral("bookmark-edit")));

    m_commands.add(QStringLiteral("export_guides"), i18n("Export Markers…"), this, SLOT(slotExportGuides()), QIcon::fromTheme(QStringLiteral("document-export")));
    m_commands.add(QStringLiteral("search_guide"), i18n("Search Marker…"), this, SLOT(slotSearchGuide()), QIcon::fromTheme(QStringLiteral("edit-find")));

    QAction *lockGuides =
        m_commands.add(QStringLiteral("lock_guides"), i18n("Lock Timeline Markers"), this, SLOT(slotLockGuides(bool)), QIcon::fromTheme(QStringLiteral("lock")));
    lockGuides->setCheckable(true);
    lockGuides->setChecked(WunjoSettings::lockedGuides());
    lockGuides->setToolTip(i18n("Lock Timeline Markers"));
    lockGuides->setWhatsThis(xi18nc(
        "@info:whatsthis", "Lock Timeline Markers. When locked, the markers won't move when using the spacer tool or inserting/removing blank in tracks."));

    m_commands.add(QStringLiteral("add_subtitle"), i18n("Add Subtitle"), this, SLOT(slotAddSubtitle()), QIcon::fromTheme(QStringLiteral("list-add")),
              Qt::SHIFT | Qt::Key_S);
    m_commands.add(QStringLiteral("disable_subtitle"), i18n("Disable Subtitle"), this, SLOT(slotDisableSubtitle()), QIcon::fromTheme(QStringLiteral("view-hidden")));
    m_commands.add(QStringLiteral("lock_subtitle"), i18n("Lock Subtitle"), this, SLOT(slotLockSubtitle()), QIcon::fromTheme(QStringLiteral("lock")));

    m_commands.add(QStringLiteral("manage_subtitle"), i18n("Manage Subtitles"), this, SLOT(slotManageSubtitle()),
              QIcon::fromTheme(QStringLiteral("settings-configure")));
    m_commands.add(QStringLiteral("import_subtitle"), i18n("Import Subtitle File…"), this, SLOT(slotImportSubtitle()),
              QIcon::fromTheme(QStringLiteral("document-import")));
    m_commands.add(QStringLiteral("export_subtitle"), i18n("Export Subtitle File…"), this, SLOT(slotExportSubtitle()),
              QIcon::fromTheme(QStringLiteral("document-export")));
    m_commands.add(QStringLiteral("delete_subtitle_clip"), i18n("Delete Subtitle"), this, SLOT(slotDeleteItem()), QIcon::fromTheme(QStringLiteral("edit-delete")));
    m_commands.add(QStringLiteral("audio_recognition"), i18n("Speech Recognition…"), this, SLOT(slotSpeechRecognition()),
              QIcon::fromTheme(QStringLiteral("autocorrection")));

    // AI tools entry point: opens the object mask (SAM) panel for the
    // selected clip. Grouped with the other AI actions in the clip menu.
    QAction *aiObjectMask = new QAction(QIcon::fromTheme(QStringLiteral("path-mask-edit")), i18n("Object Mask (select && track objects)"), this);
    m_commands.add(QStringLiteral("ai_object_mask"), aiObjectMask);
    connect(aiObjectMask, &QAction::triggered, this, [this]() {
        if (m_effectStackDock) {
            m_effectStackDock->open();
            m_effectStackDock->setAsCurrentTab();
        }
        Q_EMIT pCore->switchMaskPanel(true);
    });

    // Per-clip face detection property (bundled RetinaFace model, CPU, no
    // installation needed). While enabled, previewed frames of the clip run
    // through the detector: the monitor shows the boxes and the positions
    // are collected in FaceDataStore for future face-based features. The
    // action's data() carries the bin id of the right-clicked clip (set in
    // TimelineWidget::showClipMenu).
    QAction *aiDetectFaces = new QAction(QIcon::fromTheme(QStringLiteral("wunjo-detect-faces")), i18n("Detect Faces"), this);
    aiDetectFaces->setCheckable(true);
    m_commands.add(QStringLiteral("ai_detect_faces"), aiDetectFaces);
    connect(aiDetectFaces, &QAction::toggled, this, [this, aiDetectFaces](bool enabled) {
        // From the timeline the action carries the clip's range as well: that
        // part is analysed first, the rest of the file after it.
        const QVariantList context = aiDetectFaces->data().toList();
        const QString binId = context.isEmpty() ? aiDetectFaces->data().toString() : context.constFirst().toString();
        const int from = context.size() > 1 ? context.at(1).toInt() : -1;
        const int to = context.size() > 2 ? context.at(2).toInt() : -1;
        if (binId.isEmpty()) {
            return;
        }
        FaceDataStore::instance().setEnabled(binId, enabled);
        const QString dataFolder = pCore->currentDoc() ? pCore->currentDoc()->projectDataFolder() : QString();
        if (enabled) {
            // draw from stored data when it exists, analyse the rest in the
            // background (per-clip json in <projectDataFolder>/faces/)
            FaceDataStore::instance().ensureLoaded(binId, dataFolder);
            if (!FaceDataStore::instance().isComplete(binId)) {
                FaceDetectTask::start(binId, nullptr, from, to);
            }
        } else {
            FaceDataStore::instance().saveClip(binId, dataFolder);
        }
        if (m_projectMonitor) {
            m_projectMonitor->refreshFaceDetection();
        }
    });

    m_saveAction = KStandardAction::save(pCore->projectManager(), SLOT(saveFile()), actionCollection());
    m_saveAction->setIcon(QIcon::fromTheme(QStringLiteral("document-save")));

    QAction *const showMenuBarAction = KStandardAction::showMenubar(this, &MainWindow::showMenuBar, actionCollection());
    showMenuBarAction->setWhatsThis(xi18nc("@info:whatsthis", "This switches between having a <emphasis>Menubar</emphasis> "
                                                              "and having a <interface>Hamburger Menu</interface> button in the main Toolbar."));

    KStandardAction::quit(editorWindow(), &QWindow::close, actionCollection());
    KStandardAction::keyBindings(this, &MainWindow::slotEditKeys, actionCollection());
    KStandardAction::preferences(this, &MainWindow::slotPreferences, actionCollection());
    QAction *configNotifAction = KStandardAction::configureNotifications(this, &MainWindow::configureNotifications, actionCollection());
    // Keep the Settings-menu icons monochrome/outline like the rest of the brand
    // theme (Breeze fallbacks for these are multi-color).
    configNotifAction->setIcon(QIcon::fromTheme(QStringLiteral("settings-configure")));
    KStandardAction::fullScreen(this, &MainWindow::slotFullScreen, nullptr, actionCollection());
    // cppcheck-suppress legacyUninitvar
    QAction *undo = KStandardAction::undo(m_commandStack, SLOT(undo()), actionCollection());
    undo->setEnabled(false);
    connect(m_commandStack, &QUndoGroup::canUndoChanged, undo, &QAction::setEnabled);

    // cppcheck-suppress legacyUninitvar
    QAction *redo = KStandardAction::redo(m_commandStack, SLOT(redo()), actionCollection());
    redo->setEnabled(false);
    connect(m_commandStack, &QUndoGroup::canRedoChanged, redo, &QAction::setEnabled);
    connect(this, &MainWindow::enableUndo, this, [this, undo, redo](bool enable) {
        bool undoEnabled = enable;
        if (enable && m_commandStack->activeStack()) {
            enable = m_commandStack->activeStack()->canRedo();
            undoEnabled = m_commandStack->activeStack()->canUndo();
        }
        redo->setEnabled(enable);
        undo->setEnabled(undoEnabled);
    });

    m_commands.add(QStringLiteral("copy_debuginfo"), i18n("Copy Debug Information"), this, SLOT(slotCopyDebugInfo()), QIcon::fromTheme(QStringLiteral("edit-copy")));

    QAction *disableEffects = m_commands.add(QStringLiteral("disable_timeline_effects"), i18n("Disable Timeline Effects"), pCore->projectManager(),
                                        SLOT(slotDisableTimelineEffects(bool)), QIcon::fromTheme(QStringLiteral("tools-wizard")));
    disableEffects->setData("disable_timeline_effects");
    disableEffects->setCheckable(true);
    disableEffects->setChecked(false);

    // Timeline hamburger menu
    auto tlsettings = new MenuModel(this);
    tlsettings->menuAction()->setIcon(QIcon::fromTheme(QStringLiteral("application-menu")));
    tlsettings->addAction(m_compositeAction);
    tlsettings->addAction(disableEffects);
    tlsettings->addSeparator();
    tlsettings->addAction(mixedView);
    tlsettings->addAction(splitView);
    tlsettings->addAction(splitView2);

    tlsettings->menuAction()->setText(i18n("Track menu"));
    m_commands.add(QStringLiteral("timeline_settings"), tlsettings->menuAction());

    m_commands.add(QStringLiteral("switch_track_disabled"), i18n("Toggle Track Disabled"), pCore->projectManager(), SLOT(slotSwitchTrackDisabled()), QIcon(),
              Qt::SHIFT | Qt::Key_H, timelineActions);
    m_commands.add(QStringLiteral("switch_all_track_disabled"), i18n("Toggle All Tracks Disabled"), pCore->projectManager(), SLOT(slotSwitchAllTrackDisabled()),
              QIcon(), Qt::CTRL | Qt::SHIFT | Qt::Key_H, timelineActions);
    m_commands.add(QStringLiteral("switch_track_lock"), i18n("Toggle Track Lock"), pCore->projectManager(), SLOT(slotSwitchTrackLock()), QIcon(),
              Qt::SHIFT | Qt::Key_L, timelineActions);
    m_commands.add(QStringLiteral("switch_all_track_lock"), i18n("Toggle All Tracks Lock"), pCore->projectManager(), SLOT(slotSwitchAllTrackLock()), QIcon(),
              Qt::CTRL | Qt::SHIFT | Qt::Key_L, timelineActions);
    m_commands.add(QStringLiteral("switch_track_target"), i18n("Toggle Track Target"), pCore->projectManager(), SLOT(slotSwitchTrackTarget()), QIcon(),
              Qt::SHIFT | Qt::Key_T, timelineActions);
    m_commands.add(QStringLiteral("switch_active_target"), i18n("Toggle Track Active"), pCore->projectManager(), SLOT(slotSwitchTrackActive()), QIcon(), Qt::Key_A,
              timelineActions);
    m_commands.add(QStringLiteral("switch_all_targets"), i18n("Toggle All Tracks Active"), pCore->projectManager(), SLOT(slotSwitchAllTrackActive()), QIcon(),
              Qt::SHIFT | Qt::Key_A, timelineActions);
    m_commands.add(QStringLiteral("activate_all_targets"), i18n("Switch All Tracks Active"), pCore->projectManager(), SLOT(slotMakeAllTrackActive()), QIcon(),
              Qt::SHIFT | Qt::ALT | Qt::Key_A, timelineActions);
    m_commands.add(QStringLiteral("restore_all_sources"), i18n("Restore Current Clip Target Tracks"), pCore->projectManager(), SLOT(slotRestoreTargetTracks()), {},
              {}, timelineActions);
    m_commands.add(QStringLiteral("add_project_note"), i18n("Add Project Note"), pCore->projectManager(), SLOT(slotAddProjectNote()),
              QIcon::fromTheme(QStringLiteral("list-add")), {}, timelineActions);

    // Build activate track shortcut sequences
    QList<int> keysequence{Qt::Key_1, Qt::Key_2, Qt::Key_3, Qt::Key_4, Qt::Key_5, Qt::Key_6, Qt::Key_7, Qt::Key_8, Qt::Key_9};
    for (int i = 1; i < 10; i++) {
        QAction *ac = new QAction(QIcon(), i18n("Select Audio Track %1", i), this);
        ac->setData(i - 1);
        connect(ac, &QAction::triggered, this, &MainWindow::slotActivateAudioTrackSequence);
        m_commands.add(QStringLiteral("activate_audio_%1").arg(i), ac, QKeySequence(Qt::ALT | keysequence[i - 1]), timelineActions);
        QAction *ac2 = new QAction(QIcon(), i18n("Select Video Track %1", i), this);
        ac2->setData(i - 1);
        connect(ac2, &QAction::triggered, this, &MainWindow::slotActivateVideoTrackSequence);
        m_commands.add(QStringLiteral("activate_video_%1").arg(i), ac2, QKeySequence(keysequence[i - 1]), timelineActions);
        QAction *ac3 = new QAction(QIcon(), i18n("Select Target %1", i), this);
        ac3->setData(i - 1);
        connect(ac3, &QAction::triggered, this, &MainWindow::slotActivateTarget);
        m_commands.add(QStringLiteral("activate_target_%1").arg(i), ac3, QKeySequence(Qt::CTRL | keysequence[i - 1]), timelineActions);
    }

    // Setup effects and transitions actions.
    KActionCategory *transitionActions = new KActionCategory(i18n("Transitions"), actionCollection());
    auto allTransitions = TransitionsRepository::get()->getNames();
    for (const auto &transition : std::as_const(allTransitions)) {
        auto *transAction = new QAction(transition.first, this);
        transAction->setData(transition.second);
        transAction->setIconVisibleInMenu(false);
        transitionActions->addAction("transition_" + transition.second, transAction);
    }

    // monitor actions
    m_commands.add(QStringLiteral("extract_frame"), i18n("Extract Frame…"), pCore->monitorManager(), SLOT(slotExtractCurrentFrame()),
              QIcon::fromTheme(QStringLiteral("insert-image")));

    m_commands.add(QStringLiteral("extract_frame_to_project"), i18n("Extract Frame to Project…"), pCore->monitorManager(), SLOT(slotExtractCurrentFrameToProject()),
              QIcon::fromTheme(QStringLiteral("insert-image")));

    m_commands.add(QStringLiteral("extract_frame_to_clipboard"), i18n("Extract Frame to Clipboard"), pCore->monitorManager(),
              SLOT(slotExtractCurrentFrameToClipboard()), QIcon::fromTheme(QStringLiteral("insert-image")));
}

void MainWindow::saveOptions()
{
    WunjoSettings::self()->save();
    pCore->projectManager()->saveRecentFiles();
}

bool MainWindow::readOptions()
{
    KSharedConfigPtr config = KSharedConfig::openConfig();
    pCore->projectManager()->recentFilesAction()->loadEntries(KConfigGroup(config, "Recent Files"));

    if (WunjoSettings::defaultprojectfolder().isEmpty()) {
        QDir dir(QStandardPaths::writableLocation(QStandardPaths::MoviesLocation));
        dir.mkpath(QStringLiteral("."));
        WunjoSettings::setDefaultprojectfolder(dir.absolutePath());
    }

    if (WunjoSettings::trackheight() == 0) {
        QFont ft = QFontDatabase::systemFont(QFontDatabase::SmallestReadableFont);
        // Height of the icon row
        int baseUnit = qMax(28, qCeil(QFontInfo(ft).pixelSize() * 1.8));
        int trackHeight = baseUnit + qMax(22, qCeil(QFontInfo(ft).pixelSize() * 2.5) + 6);
        WunjoSettings::setTrackheight(trackHeight);
    }
    bool firstRun = false;
    KConfigGroup initialGroup(config, "version");
    if (!initialGroup.exists() || WunjoSettings::sdlAudioBackend().isEmpty() || WunjoSettings::wunjorendererpath().isEmpty()) {
        // First run, check if user is on a KDE Desktop
        firstRun = true;
        // Define default video location for first run
        KRecentDirs::add(QStringLiteral(":WunjoClipFolder"), QStandardPaths::writableLocation(QStandardPaths::MoviesLocation));
        KRecentDirs::add(QStringLiteral(":WunjoProjectsFolder"), QStandardPaths::writableLocation(QStandardPaths::MoviesLocation));

        if (!Wizard(true).run(editorWindow())) {
            ::exit(1);
        }
    } else if (!WunjoSettings::ffmpegpath().isEmpty() && !QFile::exists(WunjoSettings::ffmpegpath())) {
        Wizard(true).run(editorWindow());
    }
    if (firstRun) {
        if (TransitionsRepository::get()->exists(QStringLiteral("qtblend")) && TransitionsRepository::get()->getVersion(QStringLiteral("qtblend")) > 200) {
            WunjoSettings::setPreferredcomposite(QStringLiteral("qtblend"));
        }
    }
    initialGroup.writeEntry("version", version);
    if (WunjoSettings::guidesCategories().isEmpty()) {
        WunjoSettings::setGuidesCategories(WunjoDoc::getDefaultGuideCategories());
    }
    return firstRun;
}

void MainWindow::slotRunWizard()
{
    Wizard(false).run(editorWindow());
}

void MainWindow::slotRefreshProfiles()
{
    WunjoSettingsDialog *d = WunjoSettingsDialog::instance();
    if (d) {
        d->checkProfile();
    }
}

void MainWindow::slotEditProjectSettings(int ix)
{
    WunjoDoc *project = pCore->currentDoc();
    QPair<int, int> p = getCurrentTimeline()->getAvTracksCount();
    int channels = project->getDocumentProperty(QStringLiteral("audioChannels"), QStringLiteral("2")).toInt();
    auto *w = new ProjectSettings(project, p.second, p.first, channels, this);
    connect(w, &ProjectSettings::disableProxies, this, &MainWindow::slotDisableProxies);
    connect(w, &ProjectSettings::disablePreview, this, [this] { slotClearPreviewRender(false); });
    connect(w, &ProjectSettings::refreshProfiles, this, &MainWindow::slotRefreshProfiles);

    if (w->exec(ix)) {
        QString profile = w->selectedProfile();
        bool modified = false;
        if (m_renderWidget) {
            m_renderWidget->updateDocumentPath();
        }
        const QStringList guidesCat = w->guidesCategories();
        if (guidesCat != project->guidesCategories()) {
            project->updateGuideCategories(guidesCat, w->remapGuidesCategories());
        }
        if (WunjoSettings::videothumbnails() != w->enableVideoThumbs()) {
            slotSwitchVideoThumbs();
        }
        if (WunjoSettings::audiothumbnails() != w->enableAudioThumbs()) {
            slotSwitchAudioThumbs();
        }
        if (project->getDocumentProperty(QStringLiteral("previewparameters")) != w->previewParams() ||
            project->getDocumentProperty(QStringLiteral("previewextension")) != w->previewExtension()) {
            modified = true;
            project->setDocumentProperty(QStringLiteral("previewparameters"), w->previewParams());
            project->setDocumentProperty(QStringLiteral("previewextension"), w->previewExtension());
            slotClearPreviewRender(false);
        }

        bool proxiesChanged = false;
        if (project->getDocumentProperty(QStringLiteral("proxyparams")) != w->proxyParams() ||
            project->getDocumentProperty(QStringLiteral("proxyextension")) != w->proxyExtension()) {
            modified = true;
            proxiesChanged = true;
            project->setDocumentProperty(QStringLiteral("proxyparams"), w->proxyParams());
            project->setDocumentProperty(QStringLiteral("proxyextension"), w->proxyExtension());
        }
        if (project->getDocumentProperty(QStringLiteral("externalproxyparams")) != w->externalProxyParams()) {
            modified = true;
            proxiesChanged = true;
            project->setDocumentProperty(QStringLiteral("externalproxyparams"), w->externalProxyParams());
        }
        if (proxiesChanged && pCore->projectItemModel()->hasProxies() &&
            Prompt::choose(editorWindow(), i18n("You have changed the proxy parameters. Do you want to recreate all proxy clips for this project?"),
                           {}, i18nc("@action:button", "Recreate"), i18nc("@action:button", "Continue without")) == Prompt::Primary) {
            pCore->bin()->rebuildProxies();
        }

        if (project->getDocumentProperty(QStringLiteral("generateproxy")) != QString::number(int(w->generateProxy()))) {
            modified = true;
            project->setDocumentProperty(QStringLiteral("generateproxy"), QString::number(int(w->generateProxy())));
        }
        if (project->getDocumentProperty(QStringLiteral("proxyminsize")) != QString::number(w->proxyMinSize())) {
            modified = true;
            project->setDocumentProperty(QStringLiteral("proxyminsize"), QString::number(w->proxyMinSize()));
        }
        if (project->getDocumentProperty(QStringLiteral("generateimageproxy")) != QString::number(int(w->generateImageProxy()))) {
            modified = true;
            project->setDocumentProperty(QStringLiteral("generateimageproxy"), QString::number(int(w->generateImageProxy())));
        }
        if (project->getDocumentProperty(QStringLiteral("proxyimageminsize")) != QString::number(w->proxyImageMinSize())) {
            modified = true;
            project->setDocumentProperty(QStringLiteral("proxyimageminsize"), QString::number(w->proxyImageMinSize()));
        }
        if (project->getDocumentProperty(QStringLiteral("proxyimagesize")) != QString::number(w->proxyImageSize())) {
            modified = true;
            project->setDocumentProperty(QStringLiteral("proxyimagesize"), QString::number(w->proxyImageSize()));
        }
        if (project->getDocumentProperty(QStringLiteral("proxyresize")) != QString::number(w->proxyResize())) {
            modified = true;
            project->setDocumentProperty(QStringLiteral("proxyresize"), QString::number(w->proxyResize()));
        }
        if (QString::number(int(w->useProxy())) != project->getDocumentProperty(QStringLiteral("enableproxy"))) {
            project->setDocumentProperty(QStringLiteral("enableproxy"), QString::number(int(w->useProxy())));
            modified = true;
            slotUpdateProxySettings();
        }
        if (QString::number(int(w->useExternalProxy())) != project->getDocumentProperty(QStringLiteral("enableexternalproxy"))) {
            project->setDocumentProperty(QStringLiteral("enableexternalproxy"), QString::number(int(w->useExternalProxy())));
            modified = true;
        }
        if (w->metadata() != project->metadata()) {
            project->setMetadata(w->metadata());
            if (m_renderWidget) {
                m_renderWidget->updateMetadataToolTip();
            }
        }
        QString newProjectFolder = w->storageFolder();

        if (w->docFolderAsStorageFolder()) {
            newProjectFolder = QFileInfo(project->url().toLocalFile()).absolutePath() + QStringLiteral("/cachefiles");
        }
        if (newProjectFolder.isEmpty()) {
            newProjectFolder = QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
        }
        if (newProjectFolder != project->projectTempFolder()) {
            Prompt::Choice answer = Prompt::Cancel;
            // Project folder changed:
            if (project->isModified()) {
                answer = Prompt::confirm(editorWindow(),
                                         i18n("The current project has not been saved.<br/>This will first save the project, then move "
                                              "all temporary files from <br/><b>%1</b> to <b>%2</b>,<br>and the project file will be reloaded",
                                              project->projectTempFolder(), newProjectFolder));
                if (answer == Prompt::Primary) {
                    pCore->projectManager()->saveFile();
                }
            } else {
                answer = Prompt::confirm(editorWindow(),
                                         i18n("This will move all temporary files from<br/><b>%1</b> to <b>%2</b>,<br/>the project file will then be reloaded",
                                              project->projectTempFolder(), newProjectFolder));
            }
            if (answer == Prompt::Primary) {
                // Proceed with move
                QString documentId = QDir::cleanPath(project->getDocumentProperty(QStringLiteral("documentid")));
                bool ok;
                documentId.toLongLong(&ok, 10);
                if (!ok || documentId.isEmpty()) {
                    Prompt::error(editorWindow(), i18n("Cannot perform operation, invalid document id: %1", documentId));
                } else {
                    QDir newDir(newProjectFolder);
                    QDir oldDir(project->projectTempFolder());
                    if (newDir.exists(documentId)) {
                        Prompt::error(editorWindow(),
                                      i18n("Cannot perform operation, target directory already exists: %1", newDir.absoluteFilePath(documentId)));
                    } else {
                        // Proceed with the move
                        pCore->projectManager()->moveProjectData(oldDir.absoluteFilePath(documentId), newDir.absolutePath());
                    }
                }
            }
        }
        if (pCore->getCurrentProfile()->path() != profile || project->profileChanged(profile)) {
            if (!qFuzzyCompare(pCore->getCurrentProfile()->fps() - ProfileRepository::get()->getProfile(profile)->fps(), 0.)) {
                // Fps was changed, we save the project to an xml file with updated profile and reload project
                // Check if blank project
                if ((project->url().fileName().isEmpty() && !project->isModified()) || !pCore->bin()->hasUserClip()) {
                    // Trying to switch project profile from an empty project
                    pCore->setCurrentProfile(profile);
                    pCore->projectManager()->newFile(profile, false);
                    return;
                }
                pCore->projectManager()->saveWithUpdatedProfile(profile);
            } else {
                bool darChanged = !qFuzzyCompare(pCore->getCurrentProfile()->dar(), ProfileRepository::get()->getProfile(profile)->dar());
                pCore->setCurrentProfile(profile);
                pCore->projectManager()->slotResetProfiles(darChanged);
                slotUpdateDocumentState(true);
            }
        } else if (modified) {
            project->setModified();
        }
    }
    delete w;
}

void MainWindow::slotDisableProxies()
{
    pCore->currentDoc()->setDocumentProperty(QStringLiteral("enableproxy"), QString::number(false));
    pCore->currentDoc()->setModified();
    slotUpdateProxySettings();
}

void MainWindow::slotStopRenderProject()
{
    if (m_renderWidget) {
        m_renderWidget->slotAbortCurrentJob();
    }
}

void MainWindow::updateProjectPath(const QString &path)
{
    if (m_renderWidget) {
        m_renderWidget->resetRenderPath(path);
    } else {
        // Clear render name as project url changed
        QMap<QString, QString> renderProps;
        renderProps.insert(QStringLiteral("renderurl"), QString());
        slotSetDocumentRenderProfile(renderProps);
    }
}

void MainWindow::ensureRenderWidget(bool interactive)
{
    WunjoDoc *project = pCore->currentDoc();

    if (!m_renderWidget && project) {
        m_renderWidget = new RenderWidget(project->useProxy(), this);
        connect(m_renderWidget, &RenderWidget::shutdown, this, &MainWindow::slotShutdown);
        connect(m_renderWidget, &RenderWidget::selectedRenderProfile, this, &MainWindow::slotSetDocumentRenderProfile);
        connect(m_renderWidget, &RenderWidget::abortProcess, this, &MainWindow::abortRenderJob);
        connect(pCore.get(), &Core::gotMissingClipsCount, m_renderWidget, &RenderWidget::updateMissingClipsCount);
        connect(pCore.get(), &Core::updateRenderOffset, m_renderWidget, &RenderWidget::updateRenderOffset);
        connect(this, &MainWindow::updateRenderWidgetProfile, m_renderWidget, &RenderWidget::adjustViewToProfile);
        m_renderWidget->setGuides(project->getGuideModel(getCurrentTimeline()->getUuid()));
        m_renderWidget->updateDocumentPath();
        m_renderWidget->setRenderProfile(project->getRenderProperties());
    }
    if (interactive && m_renderWidget) {
        m_renderWidget->show(editorWindow());
    }
}

void MainWindow::slotRenderProject()
{
    ensureRenderWidget(true);
    slotCheckRenderStatus();
}

void MainWindow::slotCheckRenderStatus()
{
    // Make sure there are no missing clips
    // TODO
    /*if (m_renderWidget)
        m_renderWidget->missingClips(pCore->bin()->hasMissingClips());*/
}

void MainWindow::setRenderingProgress(const QString &url, int progress, int frame)
{
    Q_EMIT setRenderProgress(progress);
    if (m_renderWidget) {
        m_renderWidget->setRenderProgress(url, progress, frame);
    }
}

void MainWindow::setRenderingFinished(const QString &url, int status, const QString &error)
{
    Q_EMIT setRenderProgress(100);
    if (m_renderWidget) {
        m_renderWidget->setRenderStatus(url, status, error);
    }
}

void MainWindow::addProjectClip(const QString &url, const QString &folder)
{
    if (pCore->currentDoc()) {
        QStringList ids = pCore->projectItemModel()->getClipByUrl(QFileInfo(url));
        if (!ids.isEmpty()) {
            // Clip is already in project bin, abort
            return;
        }
        ClipCreator::createClipFromFile(url, folder, pCore->projectItemModel());
    }
}

void MainWindow::addTimelineClip(const QString &url)
{
    if (pCore->currentDoc()) {
        QStringList ids = pCore->projectItemModel()->getClipByUrl(QFileInfo(url));
        if (!ids.isEmpty()) {
            pCore->selectBinClip(ids.constFirst());
            slotInsertClipInsert();
        }
    }
}

QVariantMap MainWindow::scriptRender(const QString &url)
{
    if (!pCore->currentDoc() || !getCurrentTimeline()) {
        return {{QStringLiteral("error"), i18n("No project is open.")}};
    }
    ensureRenderWidget(false);
    QString error;
    const QStringList outputs = m_renderWidget->queueScriptRender(url, &error);
    return {{QStringLiteral("outputs"), outputs}, {QStringLiteral("error"), error}};
}

void MainWindow::exitApp()
{
    QApplication::exit(0);
}

void MainWindow::slotCleanProject()
{
    if (Prompt::confirm(editorWindow(), i18n("This will remove all unused clips from your project."), i18n("Clean up project")) == Prompt::Cancel) {
        return;
    }
    pCore->projectItemModel()->requestCleanupUnused();
}

void MainWindow::slotUpdateMousePosition(int pos, int duration)
{
    if (!pCore->currentDoc()) {
        return;
    }
    if (duration < 0) {
        duration = getCurrentTimeline()->controller()->duration();
    }
    if (pos >= 0) {
        m_mousePosition = pos;
    }
    switch (m_timeFormatButton->currentItem()) {
    case 0:
        m_timeFormatButton->setText(pCore->currentDoc()->timecode().getTimecodeFromFrames(m_mousePosition) + QStringLiteral(" / ") +
                                    pCore->currentDoc()->timecode().getTimecodeFromFrames(duration));
        break;
    default:
        m_timeFormatButton->setText(QStringLiteral("%1 / %2").arg(m_mousePosition, 6, 10, QLatin1Char('0')).arg(duration, 6, 10, QLatin1Char('0')));
    }
}

void MainWindow::slotUpdateProjectDuration(int duration)
{
    if (pCore->currentDoc()) {
        slotUpdateMousePosition(-1, duration);
    }
    if (m_renderWidget) {
        m_renderWidget->projectDurationChanged(duration);
    }
}

void MainWindow::slotUpdateZoneDuration()
{
    if (m_renderWidget) {
        m_renderWidget->zoneDurationChanged();
    }
}

void MainWindow::slotUpdateDocumentState(bool modified)
{
    m_timelineTabs->updateWindowTitle();

    m_saveAction->setEnabled(modified);
}

void MainWindow::connectDocument()
{
    WunjoDoc *project = pCore->currentDoc();
    auto *scenes = SceneWorkspace::current();
    if (scenes && m_scenePanel->rootObject()) {
        m_scenePanel->rootObject()->setProperty("workspace", QVariant::fromValue(scenes));
        connect(scenes, &SceneWorkspace::objectMentioned, this, [this, scenes](const QVariantMap &object) {
            if (m_chatWidget && scenes == SceneWorkspace::current()) {
                activateChatInput();
                m_chatWidget->insertSceneObject(object);
            }
        });
        pCore->bin()->rootObject()->setProperty("scenes", QVariant::fromValue(scenes));
        connect(scenes, &SceneWorkspace::showRequested, this, [this] {
            if (!m_scenePanel->isVisible()) {
                Q_EMIT pCore->loadLayoutById(QStringLiteral("scene3d"));
                if (!m_scenePanel->isVisible()) {
                    if (auto *raise = m_commands.action(QStringLiteral("raise_scene3d_preview"))) {
                        raise->trigger();
                    }
                }
            }
            m_scenePanel->focusPanel();
        });
    }
    auto *motion = MotionWorkspace::current();
    motion->mount(qobject_cast<QQuickWindow *>(editorWindow())->contentItem(), m_motionSurfaces, m_chatWidget ? m_chatWidget->rootObject() : nullptr);
    editorWindow()->setProperty("motion", QVariant::fromValue(motion));
    pCore->bin()->rootObject()->setProperty("motion", QVariant::fromValue(motion));
    if (m_chatWidget) {
        m_chatWidget->setProjectFolder(project->projectDataFolder());
    }
    connect(project, &WunjoDoc::startAutoSave, pCore->projectManager(), &ProjectManager::slotStartAutoSave);
    connect(project, &WunjoDoc::reloadEffects, this, &MainWindow::slotReloadEffects);
    WunjoSettings::setProject_fps(pCore->getCurrentFps());
    slotSwitchTimelineZone(project->getDocumentProperty(QStringLiteral("enableTimelineZone")).toInt() == 1);
    slotUpdateProjectDuration(getCurrentTimeline()->model()->duration() - 1);
    const QUuid uuid = getCurrentTimeline()->getUuid();
    m_clipMonitor->updateDocumentUuid();
    pCore->guidesList()->refreshDar();
    connect(m_projectMonitor, &Monitor::multitrackView, getCurrentTimeline()->controller(), &TimelineController::slotMultitrackView, Qt::UniqueConnection);
    connect(m_projectMonitor, &Monitor::activateTrack, getCurrentTimeline()->controller(), &TimelineController::activateTrackAndSelect, Qt::UniqueConnection);
    connect(getCurrentTimeline()->controller(), &TimelineController::timelineClipSelected, this, [&](bool selected) {
        m_loopClip->setEnabled(selected);
        Q_EMIT pCore->library()->enableAddSelection(selected);
    });
    connect(pCore->library(), &LibraryWidget::saveTimelineSelection, getCurrentTimeline()->controller(), &TimelineController::saveTimelineSelection,
            Qt::UniqueConnection);
    connect(pCore->mixer(), &MixerManager::purgeCache, m_projectMonitor, &Monitor::purgeCache);
    connect(m_projectMonitor, &Monitor::zoneUpdated, project, [project](const QPoint &) { project->setModified(); });
    connect(m_clipMonitor, &Monitor::zoneUpdated, project, [project](const QPoint &) { project->setModified(); });
    connect(project, &WunjoDoc::docModified, this, &MainWindow::slotUpdateDocumentState);

    if (m_renderWidget) {
        slotCheckRenderStatus();
        m_renderWidget->setGuides(pCore->currentDoc()->getGuideModel(uuid));
        m_renderWidget->updateDocumentPath();
        m_renderWidget->setRenderProfile(project->getRenderProperties());
        m_renderWidget->updateMetadataToolTip();
    }

    m_commandStack->setActiveStack(project->commandStack().get());
    m_timelineTabs->updateWindowTitle();

    m_saveAction->setEnabled(project->isModified());
    m_normalEditTool->setChecked(true);
    connect(m_projectMonitor, &Monitor::durationChanged, this, &MainWindow::slotUpdateProjectDuration);
    connect(m_projectMonitor, &Monitor::zoneDurationChanged, this, &MainWindow::slotUpdateZoneDuration);
    connect(m_effectList2, &EffectListWidget::reloadFavorites, getCurrentTimeline(), &TimelineWidget::updateEffectFavorites);
    connect(m_compositionList, &TransitionListWidget::reloadFavorites, getCurrentTimeline(), &TimelineWidget::updateTransitionFavorites);
    connect(pCore.get(), &Core::processDragEnd, getCurrentTimeline(), &TimelineWidget::endDrag);

    // Load master effect zones
    getCurrentTimeline()->controller()->updateMasterZones(getCurrentTimeline()->model()->getMasterEffectZones());

    // Set bin effects status
    bool binEffectsDisabled = project->getDocumentProperty(QStringLiteral("disablebineffects")).toInt() == 1;
    if (binEffectsDisabled) {
        pCore->projectItemModel()->setBinEffectsEnabled(!binEffectsDisabled);
    }

    // Set timeline effects status
    bool disabled = project->getDocumentProperty(QStringLiteral("disabletimelineeffects")).toInt() == 1;
    QAction *disableEffects = actionCollection()->action(QStringLiteral("disable_timeline_effects"));
    if (disableEffects) {
        if (disabled != disableEffects->isChecked()) {
            disableEffects->blockSignals(true);
            disableEffects->setChecked(disabled);
            disableEffects->blockSignals(false);
        }
    }

    m_buttonSelectTool->setChecked(true);
    connect(m_projectMonitorDock, &EditorDock::isOpenChanged, m_projectMonitor, &Monitor::slotRefreshMonitor, Qt::UniqueConnection);
    connect(m_clipMonitorDock, &EditorDock::isOpenChanged, m_clipMonitor, &Monitor::slotRefreshMonitor, Qt::UniqueConnection);
    // Initialize audio mixer
    getCurrentTimeline()->model()->rebuildMixer();
    getCurrentTimeline()->focusTimeline();
}

void MainWindow::slotEditKeys()
{
    auto *settings = new CommandSettings(m_layout);
    settings->open(editorWindow(), true);
}

void MainWindow::slotPreferences()
{
    slotShowPreferencePage(m_lastConfigPage);
}

void MainWindow::slotShowPreferencePage(Wunjo::ConfigPage page, int option)
{
    if (auto *dialog = WunjoSettingsDialog::instance()) {
        dialog->show();
        if (page != Wunjo::NoPage) {
            dialog->showPage(page, option);
        }
        return;
    }

    const auto actions = m_commands.mappableActions();
    auto *dialog = new WunjoSettingsDialog(actions, m_gpuAllowed, this);
    connect(dialog, &WunjoSettingsDialog::settingsChanged, this, &MainWindow::updateConfiguration);
    connect(dialog, &WunjoSettingsDialog::settingsChanged, this, &MainWindow::configurationChanged);
    connect(dialog, &WunjoSettingsDialog::doResetConsumer, this, [this](bool fullReset) {
        m_scaleGroup->setEnabled(!WunjoSettings::external_display());
        pCore->projectManager()->slotResetConsumers(fullReset);
    });
    connect(dialog, &WunjoSettingsDialog::checkTabPosition, this, &MainWindow::slotCheckTabPosition);
    connect(dialog, &WunjoSettingsDialog::restartWunjo, this, &MainWindow::slotRestart);
    connect(dialog, &WunjoSettingsDialog::updateLibraryFolder, pCore.get(), &Core::updateLibraryPath);
    connect(dialog, &WunjoSettingsDialog::resetView, this, &MainWindow::resetTimelineTracks);
    connect(WunjoSettings::self(), &WunjoSettings::window_backgroundChanged, pCore->monitorManager(), &MonitorManager::updateBgColor, Qt::UniqueConnection);

    dialog->show();
    if (page != Wunjo::NoPage) {
        dialog->showPage(page, option);
    }
}

void MainWindow::showPluginSettings(const QString &pluginId)
{
    slotShowPreferencePage(Wunjo::PageSpeech, -1);
    if (auto *dialog = WunjoSettingsDialog::instance()) {
        dialog->showPluginTab(pluginId);
    }
}

void MainWindow::slotCheckTabPosition()
{
    int pos = KDDockWidgets::Config::self().tabsAtBottom() ? 1 : 0;
    if (WunjoSettings::tabposition() != pos) {
        KDDockWidgets::Config::self().setTabsAtBottom(pos == 1);
    }
}

void MainWindow::slotRestart(bool clean)
{
    if (clean) {
        if (Prompt::confirm(editorWindow(), i18n("This will delete Wunjo's configuration file and restart the application. Do you want to proceed?"),
                            i18nc("@title:window", "Reset Configuration")) != Prompt::Primary) {
            return;
        }
    }
    cleanRestart(clean, false);
}

void MainWindow::cleanRestart(bool clean, bool forceQuit)
{
    m_exitCode = clean ? EXIT_CLEAN_RESTART : EXIT_RESTART;
    editorWindow()->close();
    if (forceQuit) {
        // qApp->quit();
        qApp->exit(m_exitCode);
    }
}

void MainWindow::updateConfiguration()
{
    // TODO: we should apply settings to all projects, not only the current one
    m_buttonAudioThumbs->setChecked(WunjoSettings::audiothumbnails());
    m_buttonVideoThumbs->setChecked(WunjoSettings::videothumbnails());
    m_buttonShowMarkers->setChecked(WunjoSettings::showmarkers());

    // Update list of transcoding profiles
    buildDynamicActions();
    loadClipActions();
}

void MainWindow::slotSwitchVideoThumbs()
{
    WunjoSettings::setVideothumbnails(!WunjoSettings::videothumbnails());
    m_buttonVideoThumbs->setChecked(WunjoSettings::videothumbnails());
}

void MainWindow::slotSwitchAudioThumbs()
{
    WunjoSettings::setAudiothumbnails(!WunjoSettings::audiothumbnails());
    pCore->bin()->checkAudioThumbs();
    m_buttonAudioThumbs->setChecked(WunjoSettings::audiothumbnails());
    // Preserve icon colorization based on zoom level after toggle
    updateAudioWaveformActionIcon();
}

void MainWindow::slotSwitchMarkersComments()
{
    WunjoSettings::setShowmarkers(!WunjoSettings::showmarkers());
    m_buttonShowMarkers->setChecked(WunjoSettings::showmarkers());
}

void MainWindow::slotSwitchSnap()
{
    WunjoSettings::setSnaptopoints(!WunjoSettings::snaptopoints());
    m_buttonSnap->setChecked(WunjoSettings::snaptopoints());
}

void MainWindow::slotSwitchClipOverlays()
{
    WunjoSettings::setShowClipOverlays(!WunjoSettings::showClipOverlays());
    m_buttonHideClipOverlays->setChecked(WunjoSettings::showClipOverlays());
}

void MainWindow::slotShowTimelineTags()
{
    WunjoSettings::setTagsintimeline(!WunjoSettings::tagsintimeline());
    m_buttonTimelineTags->setChecked(WunjoSettings::tagsintimeline());
    // Reset view to update timeline colors
    getCurrentTimeline()->model()->_resetView();
}

void MainWindow::slotMouseZoomOnPlayhead()
{
    WunjoSettings::setTimelinemousezoomonplayhead(!WunjoSettings::timelinemousezoomonplayhead());
    m_buttonMouseZoomOnPlayhead->setChecked(WunjoSettings::timelinemousezoomonplayhead());
}

void MainWindow::slotDeleteItem()
{
    for (auto *bin : std::as_const(m_binWidgets)) {
        if (EditorWorkspace::hasFocus(bin)) {
            bin->slotDeleteClip();
            return;
        }
    }
    if (EditorWorkspace::hasFocus(pCore->textEditWidget())) {
        pCore->textEditWidget()->deleteItem();
    } else if (EditorWorkspace::hasFocus(m_effectStackDock)) {
        m_assetPanel->deleteCurrentEffect();
    } else if (EditorWorkspace::hasFocus(pCore->guidesList())) {
        if (pCore->guidesList()->hasListFocus()) {
            pCore->guidesList()->removeGuide();
        }
    } else {
        getCurrentTimeline()->controller()->deleteSelectedClips();
    }
}

void MainWindow::slotAddClipMarker()
{
    std::shared_ptr<ProjectClip> clip(nullptr);
    GenTime pos;
    if (m_projectMonitor->isActive()) {
        getCurrentTimeline()->controller()->addMarker();
        return;
    } else {
        clip = m_clipMonitor->currentController();
        pos = GenTime(m_clipMonitor->position(), pCore->getCurrentFps());
    }
    if (!clip) {
        m_statusMessages->setMessage(i18n("Cannot find clip to add marker"), ErrorMessage);
        return;
    }
    MarkerDialog::edit(*clip->getMarkerModel(), pos, editorWindow(), true, clip);
}

void MainWindow::slotDeleteClipMarker(bool allowGuideDeletion)
{
    std::shared_ptr<ProjectClip> clip(nullptr);
    GenTime pos;
    if (m_projectMonitor->isActive()) {
        getCurrentTimeline()->controller()->deleteMarker();
        return;
    } else {
        clip = m_clipMonitor->currentController();
        pos = GenTime(m_clipMonitor->position(), pCore->getCurrentFps());
    }
    if (!clip) {
        m_statusMessages->setMessage(i18n("Cannot find clip to remove marker"), ErrorMessage);
        return;
    }

    bool markerFound = false;
    clip->getMarkerModel()->getMarker(pos, &markerFound);
    if (!markerFound) {
        if (allowGuideDeletion && m_projectMonitor->isActive()) {
            slotDeleteGuide();
        } else {
            m_statusMessages->setMessage(i18n("No marker found at cursor time"), ErrorMessage);
        }
        return;
    }
    clip->getMarkerModel()->removeMarker(pos);
}

void MainWindow::slotDeleteAllClipMarkers()
{
    std::shared_ptr<ProjectClip> clip(nullptr);
    if (m_projectMonitor->isActive()) {
        getCurrentTimeline()->controller()->deleteAllMarkers();
        return;
    } else {
        clip = m_clipMonitor->currentController();
    }
    if (!clip) {
        m_statusMessages->setMessage(i18n("Cannot find clip to remove marker"), ErrorMessage);
        return;
    }
    bool ok = clip->getMarkerModel()->removeAllMarkers();
    if (!ok) {
        m_statusMessages->setMessage(i18n("An error occurred while deleting markers"), ErrorMessage);
        return;
    }
}

void MainWindow::slotDeleteAllSequenceMarkers()
{
    auto model = pCore->currentDoc()->getGuideModel(pCore->currentTimelineId());
    bool ok = model->removeAllMarkers();
    if (!ok) {
        m_statusMessages->setMessage(i18n("An error occurred while deleting markers"), ErrorMessage);
        return;
    }
}

void MainWindow::slotEditClipMarker()
{
    std::shared_ptr<ProjectClip> clip(nullptr);
    GenTime pos;
    if (m_projectMonitor->isActive()) {
        getCurrentTimeline()->controller()->editMarker();
        return;
    } else {
        clip = m_clipMonitor->currentController();
        pos = GenTime(m_clipMonitor->position(), pCore->getCurrentFps());
    }
    if (!clip) {
        m_statusMessages->setMessage(i18n("Cannot find clip to edit marker"), ErrorMessage);
        return;
    }

    bool markerFound = false;
    clip->getMarkerModel()->getMarker(pos, &markerFound);
    if (!markerFound) {
        m_statusMessages->setMessage(i18n("No marker found at cursor time"), ErrorMessage);
        return;
    }

    MarkerDialog::edit(*clip->getMarkerModel(), pos, editorWindow(), false, clip);
    // Focus back clip monitor
    m_clipMonitor->fixFocus();
}

void MainWindow::slotAddMarkerGuideQuickly()
{
    if (!getCurrentTimeline() || !pCore->currentDoc()) {
        return;
    }
    if (m_clipMonitor->isActive()) {
        QMap<int, QString> marker;
        marker.insert(m_clipMonitor->position(), QString());
        pCore->bin()->addClipMarker(m_clipMonitor->activeClipId(), marker);
    } else {
        int selectedClip = getCurrentTimeline()->controller()->getMainSelectedItem();
        if (selectedClip == -1) {
            // Add timeline guide
            getCurrentTimeline()->controller()->switchGuide();
        } else {
            // Add marker to main clip
            getCurrentTimeline()->controller()->addQuickMarker(selectedClip);
        }
    }
}

void MainWindow::slotAddMarkerWithCategory()
{
    if (!getCurrentTimeline() || !pCore->currentDoc()) {
        return;
    }

    auto *caller = qobject_cast<QAction *>(QObject::sender());
    if (!caller) {
        return;
    }
    // subtract 1 due to default category descriptions being 1-indexed
    int category = caller->data().toInt() - 1;

    // check if category exists
    if (!pCore->markerTypes.contains(category)) {
        pCore->displayMessage(i18n("Marker category does not exist"), ErrorMessage);
        return;
    }
    int currentCategory = WunjoSettings::default_marker_type();

    WunjoSettings::setDefault_marker_type(category);
    if (m_clipMonitor->isActive()) {
        QMap<int, QString> marker;
        marker.insert(m_clipMonitor->position(), QString());
        pCore->bin()->addClipMarker(m_clipMonitor->activeClipId(), marker);
    } else {
        int selectedClip = getCurrentTimeline()->controller()->getMainSelectedItem();
        if (selectedClip == -1) {
            // Add timeline guide
            getCurrentTimeline()->controller()->switchGuide();
        } else {
            // Add marker to main clip
            getCurrentTimeline()->controller()->addQuickMarker(selectedClip);
        }
    }
    // return to previously-chosen default category
    WunjoSettings::setDefault_marker_type(currentCategory);
}

void MainWindow::slotAddMarkersAtGaps()
{
    getCurrentTimeline()->controller()->addMarkersAtGaps();
}

void MainWindow::slotAddMarkersAtGapsOnTrack()
{
    getCurrentTimeline()->controller()->addMarkersAtGapsOnTrack();
}

void MainWindow::slotAddGuide()
{
    getCurrentTimeline()->controller()->switchGuide(-1, false, true);
}

void MainWindow::slotInsertSpace()
{
    getCurrentTimeline()->controller()->insertSpace();
}

void MainWindow::slotRemoveSpace()
{
    getCurrentTimeline()->controller()->removeSpace(-1, -1, false);
}

void MainWindow::slotRemoveSpaceInAllTracks()
{
    getCurrentTimeline()->controller()->removeSpace(-1, -1, true);
}

void MainWindow::slotRemoveAllSpacesInTrack()
{
    getCurrentTimeline()->controller()->removeTrackSpaces(-1, -1);
}

void MainWindow::slotRemoveAllClipsInTrack()
{
    getCurrentTimeline()->controller()->removeTrackClips(-1, -1);
}

void MainWindow::slotSeparateAudioChannel()
{
    WunjoSettings::setDisplayallchannels(!WunjoSettings::displayallchannels());
}

void MainWindow::slotAutoTrackHeight(bool enable)
{
    WunjoSettings::setAutotrackheight(enable);
    Q_EMIT pCore->autoTrackHeight(enable);
}

void MainWindow::slotNormalizeAudioChannel(bool normalize)
{
    WunjoSettings::setNormalizechannels(normalize);
}

void MainWindow::slotInsertTrack()
{
    pCore->monitorManager()->activateMonitor(Wunjo::ProjectMonitor);
    getCurrentTimeline()->controller()->beginAddTrack(-1);
}

void MainWindow::slotDeleteTrack()
{
    pCore->monitorManager()->activateMonitor(Wunjo::ProjectMonitor);
    getCurrentTimeline()->controller()->deleteMultipleTracks(-1);
}

void MainWindow::slotMoveTrackUp()
{
    pCore->monitorManager()->activateMonitor(Wunjo::ProjectMonitor);
    getCurrentTimeline()->controller()->moveTrackUp();
}

void MainWindow::slotMoveTrackDown()
{
    pCore->monitorManager()->activateMonitor(Wunjo::ProjectMonitor);
    getCurrentTimeline()->controller()->moveTrackDown();
}

void MainWindow::slotSwitchTrackAudioStream()
{
    getCurrentTimeline()->showTargetMenu();
}

void MainWindow::slotShowTrackRec(bool checked)
{
    if (checked) {
        pCore->mixer()->monitorAudio(getCurrentTimeline()->controller()->activeTrack(), checked);
    } else {
        pCore->mixer()->monitorAudio(pCore->mixer()->recordTrack(), false);
    }
}

void MainWindow::slotSelectTrack()
{
    getCurrentTimeline()->controller()->selectCurrentTrack();
}

void MainWindow::slotSelectAllTracks()
{
    for (auto *bin : std::as_const(m_binWidgets)) {
        if (EditorWorkspace::hasFocus(bin)) {
            bin->selectAll();
            return;
        }
    }
    if (EditorWorkspace::hasFocus(pCore->guidesList()) && pCore->guidesList()->hasListFocus()) {
        pCore->guidesList()->selectAll();
        return;
    }
    getCurrentTimeline()->controller()->selectAll();
}

void MainWindow::slotUnselectAllTracks()
{
    getCurrentTimeline()->model()->requestClearSelection();
}

void MainWindow::slotEditGuide()
{
    getCurrentTimeline()->controller()->editGuide();
}

void MainWindow::slotSearchGuide()
{
    EditorDock *dock = EditorWorkspace::dock(pCore->guidesList());
    if (dock) {
        dock->open();
        dock->setAsCurrentTab();
    }
    pCore->guidesList()->focusSearch();
}

void MainWindow::slotSearchBin()
{
    pCore->activeBin()->focusSearch();
}

void MainWindow::slotExportGuides()
{
    auto *timeline = getCurrentTimeline();
    const auto model = pCore->currentDoc()->getGuideModel(timeline->getUuid());
    ExportGuidesDialog(model.get(), GenTime(qMax(0, timeline->controller()->duration() - 1), pCore->getCurrentFps()), editorWindow()).exec();
}

void MainWindow::slotLockGuides(bool lock)
{
    WunjoSettings::setLockedGuides(lock);
}

void MainWindow::slotDeleteGuide()
{
    getCurrentTimeline()->controller()->switchGuide(-1, true);
}

void MainWindow::slotDeleteAllGuides()
{
    pCore->currentDoc()->getGuideModel(getCurrentTimeline()->getUuid())->removeAllMarkers();
}

void MainWindow::slotCutTimelineClip()
{
    getCurrentTimeline()->controller()->cutClipUnderCursor();
}

void MainWindow::slotReplaceTimelineClip()
{
    getCurrentTimeline()->controller()->replaceClip();
}

void MainWindow::slotCutTimelineAllClips()
{
    getCurrentTimeline()->controller()->cutAllClipsUnderCursor();
}

void MainWindow::slotInsertClipOverwrite()
{
    const QString &binId = m_clipMonitor->activeClipId();
    if (binId.isEmpty()) {
        // No clip in monitor
        return;
    }
    std::function<bool(void)> undo = []() { return true; };
    std::function<bool(void)> redo = []() { return true; };
    bool res = getCurrentTimeline()->controller()->insertZone(binId, m_clipMonitor->getZoneInfo(), true, undo, redo);
    if (res) {
        pCore->pushUndo(undo, redo, i18n("Overwrite zone"));
    } else {
        pCore->displayMessage(i18n("Could not insert zone"), ErrorMessage);
        undo();
    }
}

void MainWindow::slotInsertClipInsert()
{
    const QString &binId = m_clipMonitor->activeClipId();
    if (binId.isEmpty()) {
        // No clip in monitor
        pCore->displayMessage(i18n("No clip selected in project bin"), ErrorMessage);
        return;
    }
    std::function<bool(void)> undo = []() { return true; };
    std::function<bool(void)> redo = []() { return true; };
    bool res = getCurrentTimeline()->controller()->insertZone(binId, m_clipMonitor->getZoneInfo(), false, undo, redo);
    if (res) {
        pCore->pushUndo(undo, redo, i18n("Insert zone"));
    } else {
        pCore->displayMessage(i18n("Could not insert zone"), ErrorMessage);
        undo();
    }
}

void MainWindow::slotExtractZone()
{
    getCurrentTimeline()->controller()->extractZone(m_clipMonitor->getZoneInfo());
}

void MainWindow::slotExtractClip()
{
    getCurrentTimeline()->controller()->extract();
}

void MainWindow::slotSaveZoneToBin()
{
    getCurrentTimeline()->controller()->saveZone();
}

void MainWindow::slotLiftZone()
{
    getCurrentTimeline()->controller()->extractZone(m_clipMonitor->getZoneInfo(), true);
}

void MainWindow::slotPreviewRender()
{
    if (pCore->currentDoc()) {
        getCurrentTimeline()->controller()->startPreviewRender();
    }
}

void MainWindow::slotStopPreviewRender()
{
    if (pCore->currentDoc()) {
        getCurrentTimeline()->controller()->stopPreviewRender();
    }
}

void MainWindow::slotDefinePreviewRender()
{
    if (pCore->currentDoc()) {
        getCurrentTimeline()->controller()->addPreviewRange(true);
    }
}

void MainWindow::slotRemovePreviewRender()
{
    if (pCore->currentDoc()) {
        getCurrentTimeline()->controller()->addPreviewRange(false);
    }
}

void MainWindow::slotClearPreviewRender(bool resetZones)
{
    if (pCore->currentDoc()) {
        getCurrentTimeline()->controller()->clearPreviewRange(resetZones);
    }
}

void MainWindow::slotSelectTimelineClip()
{
    getCurrentTimeline()->controller()->selectCurrentItem(WunjoObjectType::TimelineClip, true);
}

void MainWindow::slotSelectTimelineZone()
{
    getCurrentTimeline()->controller()->setZoneToSelection();
}
void MainWindow::slotSelectTimelineTransition()
{
    bool res = getCurrentTimeline()->controller()->selectCurrentItem(WunjoObjectType::TimelineComposition, true, false, false);
    if (!res) {
        getCurrentTimeline()->controller()->selectCurrentItem(WunjoObjectType::TimelineMix, true);
    }
}

void MainWindow::slotDeselectTimelineClip()
{
    getCurrentTimeline()->controller()->selectCurrentItem(WunjoObjectType::TimelineClip, false);
}

void MainWindow::slotDeselectTimelineTransition()
{
    bool res = getCurrentTimeline()->controller()->selectCurrentItem(WunjoObjectType::TimelineComposition, false, false, false);
    if (!res) {
        getCurrentTimeline()->controller()->selectCurrentItem(WunjoObjectType::TimelineMix, false);
    }
}

void MainWindow::slotSelectAddTimelineClip()
{
    getCurrentTimeline()->controller()->selectCurrentItem(WunjoObjectType::TimelineClip, true, true);
}

void MainWindow::slotSelectAddTimelineTransition()
{
    getCurrentTimeline()->controller()->selectCurrentItem(WunjoObjectType::TimelineComposition, true, true);
}

void MainWindow::slotGroupClips()
{
    getCurrentTimeline()->controller()->groupSelection();
}

void MainWindow::slotUnGroupClips()
{
    getCurrentTimeline()->controller()->unGroupSelection();
}

void MainWindow::slotEditItemDuration()
{
    getCurrentTimeline()->controller()->editItemDuration();
}

void MainWindow::slotAddProjectClip(const QUrl &url, const QString &folderInfo)
{
    pCore->activeBin()->droppedUrls(QList<QUrl>() << url, folderInfo);
}

void MainWindow::slotAddTextNote(const QString &text)
{
    pCore->projectManager()->slotAddTextNote(text);
}

void MainWindow::slotAddProjectClipList(const QList<QUrl> &urls)
{
    pCore->activeBin()->droppedUrls(urls);
}

void MainWindow::slotAddEffect(QAction *result)
{
    if (!result) {
        return;
    }
    QString effectId = result->data().toString();
    addEffect(effectId);
}

void MainWindow::addEffect(const QString &effectId)
{
    if (m_assetPanel->effectStackOwner().type == WunjoObjectType::BinClip || m_clipMonitor->isActive()) {
        // Pass the command to bin
        pCore->activeBin()->slotAddEffect({}, {effectId});
    } else if (m_assetPanel->effectStackOwner().type == WunjoObjectType::TimelineTrack ||
               m_assetPanel->effectStackOwner().type == WunjoObjectType::Master) {
        if (!m_assetPanel->addEffect(effectId)) {
            pCore->displayMessage(i18n("Cannot add effect to active item"), ErrorMessage);
        }
    } else {
        // Add effect to the current timeline selection
        QVariantMap effectData;
        effectData.insert(QStringLiteral("wunjo/effect"), effectId);
        getCurrentTimeline()->controller()->addAsset(effectData);
    }
}

void MainWindow::slotZoomIn(bool zoomOnMouse)
{
    slotSetZoom(m_timelineZoom - 1, WunjoSettings::timelinemousezoomonplayhead() ? false : zoomOnMouse);
    slotShowZoomSliderToolTip();
}

void MainWindow::slotZoomOut(bool zoomOnMouse)
{
    slotSetZoom(m_timelineZoom + 1, WunjoSettings::timelinemousezoomonplayhead() ? false : zoomOnMouse);
    slotShowZoomSliderToolTip();
}

void MainWindow::slotFitZoom()
{
    Q_EMIT m_timelineTabs->fitZoom();
}

void MainWindow::slotSetZoom(int value, bool zoomOnMouse)
{
    value = qBound(0, value, 20);
    Q_EMIT m_timelineTabs->changeZoom(value, zoomOnMouse);
    updateZoomSlider(value);
}

void MainWindow::updateZoomSlider(int value)
{
    WunjoDoc *project = pCore->currentDoc();
    if (project) {
        project->setZoom(pCore->currentTimelineId(), value);
    }
    setTimelineZoom(value);
}

void MainWindow::setTimelineZoom(int value)
{
    m_timelineZoom = value;
    m_zoomOut->setEnabled(value < 20);
    m_zoomIn->setEnabled(value > 0);
    m_shell->setZoom(value);
}

void MainWindow::slotShowZoomSliderToolTip(int zoomlevel)
{
    Q_UNUSED(zoomlevel)
    m_shell->showZoomHint();
}


void MainWindow::customEvent(QEvent *e)
{
    if (e->type() == QEvent::User) {
        m_statusMessages->setMessage(static_cast<MltErrorEvent *>(e)->message(), MltError);
    }
}

void MainWindow::slotSnapRewind()
{
    if (m_projectMonitor->isActive()) {
        getCurrentTimeline()->controller()->gotoPreviousSnap();
    } else {
        m_clipMonitor->slotSeekToPreviousSnap();
    }
}

void MainWindow::slotSnapForward()
{
    if (m_projectMonitor->isActive()) {
        getCurrentTimeline()->controller()->gotoNextSnap();
    } else {
        m_clipMonitor->slotSeekToNextSnap();
    }
}

void MainWindow::slotGuideRewind()
{
    if (m_projectMonitor->isActive()) {
        getCurrentTimeline()->controller()->gotoPreviousGuide();
    } else {
        m_clipMonitor->slotSeekToPreviousSnap();
    }
}

void MainWindow::slotGuideForward()
{
    if (m_projectMonitor->isActive()) {
        getCurrentTimeline()->controller()->gotoNextGuide();
    } else {
        m_clipMonitor->slotSeekToNextSnap();
    }
}

void MainWindow::slotClipStart()
{
    if (m_projectMonitor->isActive()) {
        getCurrentTimeline()->controller()->seekCurrentClip(false);
    } else {
        m_clipMonitor->slotStart();
    }
}

void MainWindow::slotClipEnd()
{
    if (m_projectMonitor->isActive()) {
        getCurrentTimeline()->controller()->seekCurrentClip(true);
    } else {
        m_clipMonitor->slotEnd();
    }
}

void MainWindow::slotChangeTool(QAction *action)
{
    ToolType::ProjectTool activeTool = ToolType::SelectTool;

    // if(action == m_buttonSelectTool) covered by default value
    if (action == m_buttonRazorTool) {
        activeTool = ToolType::RazorTool;
    } else if (action == m_buttonSpacerTool) {
        activeTool = ToolType::SpacerTool;
    }
    if (action == m_buttonRippleTool) {
        activeTool = ToolType::RippleTool;
    }
    if (action == m_buttonRollTool) {
        activeTool = ToolType::RollTool;
    }
    if (action == m_buttonSlipTool) {
        activeTool = ToolType::SlipTool;
    }
    if (action == m_buttonSlideTool) {
        activeTool = ToolType::SlideTool;
    }
    if (action == m_buttonMulticamTool) {
        activeTool = ToolType::MulticamTool;
    };
    slotSetTool(activeTool);
}

void MainWindow::slotChangeEdit(QAction *action)
{
    TimelineMode::EditMode mode = TimelineMode::NormalEdit;
    if (action == m_overwriteEditTool) {
        mode = TimelineMode::OverwriteEdit;
    } else if (action == m_insertEditTool) {
        mode = TimelineMode::InsertEdit;
    }
    getCurrentTimeline()->model()->setEditMode(mode);
    showToolMessage();
    if (mode == TimelineMode::InsertEdit) {
        // Disable spacer tool in insert mode
        if (m_buttonSpacerTool->isChecked()) {
            m_buttonSelectTool->setChecked(true);
            slotSetTool(ToolType::SelectTool);
        }
        m_buttonSpacerTool->setEnabled(false);
    } else {
        m_buttonSpacerTool->setEnabled(true);
    }
}

void MainWindow::disableMulticam()
{
    if (m_activeTool == ToolType::MulticamTool) {
        m_buttonSelectTool->setChecked(true);
        slotSetTool(ToolType::SelectTool);
    }
}

ToolType::ProjectTool MainWindow::activeTool()
{
    return m_activeTool;
}

void MainWindow::slotSetTool(ToolType::ProjectTool tool)
{
    if (m_activeTool == ToolType::MulticamTool) {
        // End multicam operation
        pCore->monitorManager()->switchMultiTrackView(false);
        pCore->monitorManager()->slotStopMultiTrackMode();
    }
    m_activeTool = tool;
    Q_EMIT pCore->activeToolChanged();
    if (pCore->currentDoc()) {
        showToolMessage();
        getCurrentTimeline()->controller()->updateTrimmingMode();
    }
    if (m_activeTool == ToolType::MulticamTool) {
        // Start multicam operation
        pCore->monitorManager()->switchMultiTrackView(true);
        pCore->monitorManager()->slotStartMultiTrackMode();
    }
}

void MainWindow::showToolMessage()
{
    QString message;
    QString toolLabel;
    if (m_buttonSelectTool->isChecked()) {
#ifdef Q_OS_WIN
        message = xi18nc("@info:whatsthis",
                         "<shortcut>Shift drag</shortcut> for rubber-band selection, <shortcut>Shift click</shortcut> for multiple "
                         "selection, <shortcut>Meta drag</shortcut> to move a grouped clip to another track, <shortcut>Ctrl drag</shortcut> to pan");
#else
        message = xi18nc("@info:whatsthis",
                         "<shortcut>Shift drag</shortcut> for rubber-band selection, <shortcut>Shift click</shortcut> for multiple "
                         "selection, <shortcut>Meta + Alt drag</shortcut> to move a grouped clip to another track, <shortcut>Ctrl drag</shortcut> to pan");
#endif
        toolLabel = i18n("Select");
    } else if (m_buttonRazorTool->isChecked()) {
        message = xi18nc("@info:whatsthis", "<shortcut>Shift</shortcut> to preview cut frame");
        toolLabel = i18n("Razor");
    } else if (m_buttonSpacerTool->isChecked()) {
        message =
            xi18nc("@info:whatsthis",
                   "<shortcut>Ctrl</shortcut> to apply on current track only, <shortcut>Shift</shortcut> to also move guides. You can combine both modifiers.");
        toolLabel = i18n("Spacer");
    } else if (m_buttonSlipTool->isChecked()) {
        message = xi18nc("@info:whatsthis", "<shortcut>Click</shortcut> on an item to slip, <shortcut>Shift click</shortcut> for multiple selection");
        toolLabel = i18nc("Timeline Tool", "Slip");
    } /*else if (m_buttonSlideTool->isChecked()) { // TODO implement Slide
        toolLabel = i18nc("Timeline Tool", "Slide");
    }*/
    else if (m_buttonRippleTool->isChecked()) {
        message = xi18nc("@info:whatsthis", "<shortcut>Shift drag</shortcut> for rubber-band selection, <shortcut>Shift click</shortcut> for multiple "
                                            "selection, <shortcut>Alt click</shortcut> to select an item in a group, <shortcut>Ctrl drag</shortcut> to pan");
        toolLabel = i18nc("Timeline Tool", "Ripple");
    } /*else if (m_buttonRollTool->isChecked()) { // TODO implement Slide
        toolLabel = i18nc("Timeline Tool", "Roll");
    }*/
    else if (m_buttonMulticamTool->isChecked()) {
        message =
            xi18nc("@info:whatsthis", "<shortcut>Click</shortcut> on a track view in the project monitor to perform a lift of all tracks except active one");
        toolLabel = i18n("Multicam");
    }
    TimelineMode::EditMode mode = TimelineMode::NormalEdit;
    if (getCurrentTimeline() && getCurrentTimeline()->model()) {
        mode = getCurrentTimeline()->model()->editMode();
    }

    // Store the current edit mode for palette updates
    m_currentEditMode = mode;

    if (mode != TimelineMode::NormalEdit) {
        if (!toolLabel.isEmpty()) {
            toolLabel.append(QStringLiteral(" | "));
        }
        if (mode == TimelineMode::InsertEdit) {
            toolLabel.append(i18n("Insert"));
        } else if (mode == TimelineMode::OverwriteEdit) {
            toolLabel.append(i18n("Overwrite"));
        }
    }

    applyToolMessageStyling();

    m_shell->setToolLabel(toolLabel);
    m_statusMessages->setKeyMap(message);
}

void MainWindow::setWidgetKeyBinding(const QString &mess)
{
    m_statusMessages->setKeyMap(mess);
}

void MainWindow::showKeyBinding(const QString &text)
{
    m_statusMessages->setTmpKeyMap(text);
}

void MainWindow::slotCopy()
{
    if (EditorWorkspace::hasFocus(m_effectStackDock)) {
        m_assetPanel->sendStandardCommand(KStandardAction::Copy);
    } else if (EditorWorkspace::hasFocus(m_effectListDock) && m_effectList2->infoPanelIsFocused()) {
        m_effectList2->processCopy();
    } else if (EditorWorkspace::hasFocus(m_compositionListDock) && m_compositionList->infoPanelIsFocused()) {
        m_compositionList->processCopy();
    } else {
        getCurrentTimeline()->controller()->copyItem();
    }
}

void MainWindow::slotCut()
{
    if (!EditorWorkspace::hasFocus(m_effectStackDock)) {
        getCurrentTimeline()->controller()->cutItem();
    }
}

void MainWindow::slotPaste()
{
    if (EditorWorkspace::hasFocus(m_effectStackDock)) {
        m_assetPanel->sendStandardCommand(KStandardAction::Paste);
    } else {
        getCurrentTimeline()->controller()->pasteItem();
    }
}

void MainWindow::slotPasteEffects()
{
    getCurrentTimeline()->controller()->pasteEffects();
}

void MainWindow::slotClipInTimeline(const QString &clipId, const QList<int> &ids)
{
    Q_UNUSED(clipId)
    MenuModel *inTimelineMenu = commandMenu(QStringLiteral("clip_in_timeline"));
    QList<QAction *> actionList;
    for (int i = 0; i < ids.count(); ++i) {
        ObjectId oid(WunjoObjectType::TimelineClip, ids.at(i), pCore->currentTimelineId());
        QString track = getCurrentTimeline()->controller()->getTrackNameFromIndex(pCore->getItemTrack(oid));
        QString start = pCore->currentDoc()->timecode().getTimecodeFromFrames(pCore->getItemPosition(oid));
        int j = 0;
        QAction *a = new QAction(track + QStringLiteral(": ") + start, inTimelineMenu);
        a->setData(ids.at(i));
        connect(a, &QAction::triggered, this, &MainWindow::slotSelectClipInTimeline);
        while (j < actionList.count()) {
            if (actionList.at(j)->text() > a->text()) {
                break;
            }
            j++;
        }
        actionList.insert(j, a);
    }
    QList<QAction *> list = inTimelineMenu->actions();
    unplugActionList(QStringLiteral("timeline_occurences"));
    qDeleteAll(list);
    plugActionList(QStringLiteral("timeline_occurences"), actionList);

    if (actionList.isEmpty()) {
        inTimelineMenu->setEnabled(false);
    } else {
        inTimelineMenu->setEnabled(true);
    }
}

void MainWindow::raiseBin(bool unconditionally)
{
    Bin *bin = activeBin();
    if (bin) {
        EditorDock *dock = EditorWorkspace::dock(bin);
        if (!unconditionally) {
            if (dock && dock->asDockWidgetController()->isTabbed()) {
                if (dock->asGroupController()->containsDockWidget(m_clipMonitorDock->asDockWidgetController())) {
                    return;
                }
            }
        }
        bin->focusBinView();
        dock->open();
        dock->setAsCurrentTab();
    }
}

void MainWindow::focusTimeline()
{
    auto tl = getCurrentTimeline();
    if (tl) {
        tl->focusPanel();
        Q_EMIT tl->controller()->selectionChanged();
    }
}

void MainWindow::slotClipInProjectTree(ObjectId ownerId, bool seekToStart)
{
    QString binId;
    if (ownerId.type != WunjoObjectType::TimelineClip) {
        int cid = getCurrentTimeline()->controller()->getMainSelectedClip();
        if (cid == -1) {
            return;
        }
        ownerId = ObjectId(WunjoObjectType::TimelineClip, cid, pCore->currentTimelineId());
        binId = getCurrentTimeline()->controller()->getClipBinId(cid);
    } else {
        binId = pCore->currentDoc()->getTimeline(ownerId.uuid)->getClipBinId(ownerId.itemId);
    }
    // If we have multiple bins, check first if a visible bin contains it
    raiseBin();
    int start = pCore->getItemIn(ownerId);
    int duration = pCore->getItemDuration(ownerId);
    int pos = m_projectMonitor->position();
    int itemPos = pCore->getItemPosition(ownerId);
    bool containsPos = (pos >= itemPos && pos < itemPos + duration);
    double speed = pCore->getClipSpeed(ownerId);
    if (containsPos) {
        pos -= itemPos - start;
    }
    if (!qFuzzyCompare(speed, 1.)) {
        if (speed > 0.) {
            // clip has a speed effect, adjust zone
            start = qRound(start * speed);
            duration = qRound(duration * speed);
            if (containsPos) {
                pos = qRound(pos * speed);
            }
        } else if (speed < 0.) {
            int max = getCurrentTimeline()->controller()->clipMaxDuration(ownerId.itemId);
            if (max > 0) {
                int invertedPos = itemPos + duration - m_projectMonitor->position();
                start = qRound((max - (start + duration)) * -speed);
                duration = qRound(duration * -speed);
                if (containsPos) {
                    pos = start + qRound(invertedPos * -speed);
                }
            }
        }
    }
    QPoint zone(start, start + duration - 1);
    if (!containsPos || seekToStart) {
        pos = start;
    }
    activeBin()->selectClipById(binId, pos, zone, true);
}

void MainWindow::slotSelectClipInTimeline()
{
    pCore->monitorManager()->activateMonitor(Wunjo::ProjectMonitor);
    auto *action = qobject_cast<QAction *>(sender());
    int clipId = action->data().toInt();
    getCurrentTimeline()->controller()->focusItem(clipId);
}

void MainWindow::slotResizeItemStart()
{
    getCurrentTimeline()->controller()->setInPoint(m_activeTool == ToolType::RippleTool);
}

void MainWindow::slotResizeItemEnd()
{
    getCurrentTimeline()->controller()->setOutPoint(m_activeTool == ToolType::RippleTool);
}

void MainWindow::slotSplitAV()
{
    getCurrentTimeline()->controller()->splitAV();
}

void MainWindow::slotSwitchClip()
{
    getCurrentTimeline()->controller()->switchEnableState();
}

void MainWindow::slotSetAudioAlignReference()
{
    getCurrentTimeline()->controller()->setAudioRef();
}

void MainWindow::slotAlignAudio()
{
    getCurrentTimeline()->controller()->alignAudio();
}

void MainWindow::slotSetTimecodeReference()
{
    getCurrentTimeline()->controller()->setTimecodeRef();
}

void MainWindow::slotAlignTimecode()
{
    getCurrentTimeline()->controller()->alignTimecode();
}

void MainWindow::slotUpdateTimelineView(QAction *action)
{
    int viewMode = action->data().toInt();
    WunjoSettings::setAudiotracksbelow(viewMode);
    getCurrentTimeline()->model()->_resetView();
}

void MainWindow::loadClipActions()
{
    unplugActionList(QStringLiteral("add_effect"));
    const auto effects = m_effectsMenu->actions();
    plugActionList(QStringLiteral("add_effect"), effects);

    QList<QAction *> clipJobActions = getExtraActions(QStringLiteral("clipjobs"));
    unplugActionList(QStringLiteral("clip_jobs"));
    plugActionList(QStringLiteral("clip_jobs"), clipJobActions);

    QList<QAction *> atcActions = getExtraActions(QStringLiteral("audiotranscoderslist"));
    unplugActionList(QStringLiteral("audio_transcoders_list"));
    plugActionList(QStringLiteral("audio_transcoders_list"), atcActions);

    QList<QAction *> tcActions = getExtraActions(QStringLiteral("transcoderslist"));
    unplugActionList(QStringLiteral("transcoders_list"));
    plugActionList(QStringLiteral("transcoders_list"), tcActions);
}

void MainWindow::loadDockActions()
{
    QList<QAction *> list = m_commands.categoryActions(QStringLiteral("interface"));
    // Sort actions
    QMap<QString, QAction *> sorted;
    QMap<QString, QAction *> bins;
    QMap<QString, QAction *> scopes;
    QStringList sortedList;
    QStringList binsList;
    QStringList scopesList;
    // KXMLGUI needs the previous list intact to recompute the insertion index.
    unplugActionList(QStringLiteral("dock_actions"));
    delete m_binsListMenu;
    delete m_scopesListMenu;
    m_scopesListMenu = new MenuModel(i18n("Scopes"), this);
    QAction *a = m_scopesListMenu->menuAction();
    a->setData(i18n("Scopes"));
    list << a;

    // Group bins
    if (m_binWidgets.size() > 1) {
        m_binsListMenu = new MenuModel(i18n("Project Bins"), this);
        a = m_binsListMenu->menuAction();
        a->setData(m_binsListMenu->menuAction()->text());
        list << a;
    } else {
        m_binsListMenu = nullptr;
    }

    // Group scopes
    QStringList scopesNames = m_scopesManager->getScopesNames();
    // TODO: move audiospectrum's creation to ScopeManager
    scopesNames << QStringLiteral("audiospectrum");

    for (QAction *a : std::as_const(list)) {
        if (a->objectName().startsWith(QStringLiteral("raise_"))) {
            continue;
        }
        const QString actionName = a->data().toString();
        if (m_binsListMenu && actionName.contains(QLatin1String("project_bin"))) {
            bins.insert(actionName, a);
            binsList << actionName;
            continue;
        }
        if (scopesNames.contains(actionName.section(QLatin1Char('#'), 1))) {
            scopes.insert(actionName, a);
            scopesList << actionName;
            continue;
        }
        sorted.insert(actionName, a);
        sortedList << actionName;
    }
    QList<QAction *> orderedList;
    QCollator order;
    std::sort(sortedList.begin(), sortedList.end(), order);
    for (const QString &text : std::as_const(sortedList)) {
        orderedList << sorted.value(text);
    }
    QList<QAction *> orderedBinList;
    binsList.sort(Qt::CaseInsensitive);
    for (const QString &text : std::as_const(binsList)) {
        orderedBinList << bins.value(text);
    }
    if (m_binsListMenu) {
        m_binsListMenu->addActions(orderedBinList);
    }
    QList<QAction *> orderedScopesList;
    scopesList.sort(Qt::CaseInsensitive);
    for (const QString &text : std::as_const(scopesList)) {
        orderedScopesList << scopes.value(text);
    }
    m_scopesListMenu->addActions(orderedScopesList);

    plugActionList(QStringLiteral("dock_actions"), orderedList);
}

void MainWindow::buildDynamicActions()
{
    for (auto *category : std::as_const(m_extraCategories)) {
        qDeleteAll(category->actions());
        delete category;
    }
    m_extraCategories.clear();

    auto cjobs = new KActionCategory(i18n("Clip Jobs"), m_extraActions);
    QAction *action;
    auto jobValues = ClipJobSettings::customJobs();
    if (EffectsRepository::get()->exists(QLatin1String("vidstab"))) {
        jobValues.insert(QStringLiteral("stabilize;v"), i18n("Stabilize"));
    }
    jobValues.insert(QStringLiteral("scenesplit;v"), i18n("Automatic Scene Split…"));
    if (WunjoSettings::producerslist().contains(QLatin1String("timewarp"))) {
        jobValues.insert(QStringLiteral("timewarp;av"), i18n("Duplicate Clip with Speed Change…"));
    }
    QMapIterator<QString, QString> k(jobValues);
    while (k.hasNext()) {
        k.next();
        action = new QAction(k.value(), m_extraActions);
        action->setData(k.key());
        if (k.key() == QLatin1String("stabilize;v")) {
            connect(action, &QAction::triggered, this, [this]() { StabilizeTask::start(this); });
        } else if (k.key() == QLatin1String("scenesplit;v")) {
            connect(action, &QAction::triggered, this, [&]() { SceneSplitTask::start(this); });
        } else if (k.key() == QLatin1String("timewarp;av")) {
            connect(action, &QAction::triggered, this, [&]() { SpeedTask::start(this); });
        } else {
            connect(action, &QAction::triggered, this, [&, jobId = k.key().section(QLatin1Char(';'), 0, 0)]() { CustomJobTask::start(this, jobId); });
        }
        cjobs->addAction(action->text(), action);
    }
    action = new QAction(QIcon::fromTheme(QStringLiteral("configure")), i18n("Configure Clip Jobs…"), m_extraActions);
    cjobs->addAction(action->text(), action);
    connect(action, &QAction::triggered, this, [this]() { manageClipJobs(); });
    m_extraCategories.insert(QStringLiteral("clipjobs"), cjobs);

    // transcoders
    auto ts = new KActionCategory(i18n("Transcoders"), m_extraActions);
    auto ats = new KActionCategory(i18n("Extract Audio"), m_extraActions);
    KSharedConfigPtr config = KSharedConfig::openConfig(QStringLiteral("transcodingrc"), KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    KConfigGroup transConfig(config, "Transcoding");
    // read the entries
    QMap<QString, QString> profiles = transConfig.entryMap();
    QMapIterator<QString, QString> i(profiles);
    while (i.hasNext()) {
        i.next();
        QStringList transList;
        transList << i.value().split(QLatin1Char(';'));
        auto *a = new QAction(i.key(), m_extraActions);
        a->setData(transList);
        if (transList.count() > 1) {
            a->setToolTip(transList.at(1));
        }
        connect(a, &QAction::triggered, [&, a]() {
            QStringList transcodeData = a->data().toStringList();
            std::vector<QString> ids = pCore->activeBin()->selectedClipsIds(true);
            QMap<QString, QVector<int>> clipStreamSelection;
            QString clipId;
            if (transcodeData.count() > 2 && transcodeData.at(2) == QLatin1String("audio")) {
                // Audio extract, check if we have multi stream clips
                QMap<QString, int> clipStreamCount;
                for (const QString &id : ids) {
                    if (id.contains(QLatin1Char('/'))) {
                        clipId = id.section(QLatin1Char('/'), 0, 0);
                    } else {
                        clipId = id;
                    }
                    std::shared_ptr<ProjectClip> clip = pCore->projectItemModel()->getClipByBinID(clipId);
                    if (clip->audioStreamsCount() > 1) {
                        clipStreamSelection.insert(clipId, clip->activeFfmpegStreams());
                    }
                }
            }
            const QString tData = transcodeData.first();
            int clipIn = -1;
            int clipOut = -1;
            for (const QString &id : ids) {
                if (id.contains(QLatin1Char('/'))) {
                    clipId = id.section(QLatin1Char('/'), 0, 0);
                    clipIn = id.section(QLatin1Char('/'), 1, 1).toInt();
                    clipOut = id.section(QLatin1Char('/'), 2, 2).toInt();
                } else {
                    clipId = id;
                    clipIn = -1;
                    clipOut = -1;
                }
                std::shared_ptr<ProjectClip> clip = pCore->projectItemModel()->getClipByBinID(clipId);
                TranscodeSeek::TranscodeInfo info;
                info.url = clip->clipUrl();
                info.type = clip->clipType();
                if (clip->statusReady()) {
                    info.vCodec = clip->videoCodecProperty(QStringLiteral("pix_fmt"));
                }
                info.fps_info = clip->fpsInfo();
                if (clipStreamSelection.contains(clipId)) {
                    // Extract selected audio streams only, create one task per stream
                    QVector<int> selectedStreams = clipStreamSelection.value(clipId);
                    for (auto &ix : selectedStreams) {
                        QString args;
                        QString suffix;
                        if (ix == -1) {
                            // Merge all audio streams
                            args = QStringLiteral("-filter_complex amerge=inputs=%1 ").arg(clip->audioStreamsCount());
                            args.append(QStringLiteral("-ac %1 ").arg(clip->audioChannels()));
                            suffix = i18n("-merged");
                        } else {
                            args = QStringLiteral("-map 0:a:%1 ").arg(ix);
                            suffix = i18n("-stream-%1", ix);
                        }
                        args.append(tData);
                        TranscodeTask::start(ObjectId(WunjoObjectType::BinClip, clipId.toInt(), QUuid()), suffix, QString(), args, info, clipIn, clipOut,
                                             false, clip.get());
                    }
                } else {
                    TranscodeTask::start(ObjectId(WunjoObjectType::BinClip, clipId.toInt(), QUuid()), QString(), QString(), tData, info, clipIn, clipOut,
                                         false, clip.get());
                }
            }
        });
        if (transList.count() > 2 && transList.at(2) == QLatin1String("audio")) {
            // This is an audio transcoding action
            ats->addAction(i.key(), a);
        } else {
            ts->addAction(i.key(), a);
        }
    }
    m_extraCategories.insert(QStringLiteral("transcoderslist"), ts);
    m_extraCategories.insert(QStringLiteral("audiotranscoderslist"), ats);
    updateDockMenu();
}

void MainWindow::updateDockMenu()
{
    // addDock registers each action, including secondary bins.
    loadDockActions();
}

QList<QAction *> MainWindow::getExtraActions(const QString &name) const
{
    if (!m_extraCategories.contains(name)) {
        return QList<QAction *>();
    }
    return m_extraCategories.value(name)->actions();
}

void MainWindow::slotTranscode(const QStringList &urls)
{
    if (urls.isEmpty()) {
        return;
    }
    auto session = std::make_unique<TranscodeSession>(urls);
    const auto folder = pCore->activeBin()->getCurrentFolder();
    connect(session.get(), &TranscodeSession::converted, this, [this, folder](const QUrl &, const QUrl &output) {
        slotAddProjectClip(output, folder);
    });
    ProjectDialog::open(Core::sharedQmlEngine(), editorWindow(), pCore->currentDoc(), QStringLiteral("TranscodeWindow"), std::move(session));
}

void MainWindow::slotFriendlyTranscode(const QString &binId, bool checkProfile)
{
    std::shared_ptr<ProjectClip> clip = pCore->projectItemModel()->getClipByBinID(binId);
    if (clip == nullptr) {
        qDebug() << "// NO CLIP FOUND FOR BIN ID: " << binId;
        return;
    }
    QStringList urls = {clip->url()};
    // Prepare clip properties
    QMap<QString, QString> sourceProps;
    sourceProps.insert(QStringLiteral("resource"), clip->url());
    sourceProps.insert(QStringLiteral("wunjo:originalurl"), clip->url());
    sourceProps.insert(QStringLiteral("wunjo:clipname"), clip->clipName());
    sourceProps.insert(QStringLiteral("wunjo:proxy"), clip->getProducerProperty(QStringLiteral("wunjo:proxy")));
    sourceProps.insert(QStringLiteral("_fullreload"), QStringLiteral("1"));
    TranscodeSession session(urls);
    connect(&session, &TranscodeSession::converted, this, [binId, sourceProps](const QUrl &, const QUrl &url) {
        QMap<QString, QString> newProps;
        newProps.insert(QStringLiteral("resource"), url.toLocalFile());
        newProps.insert(QStringLiteral("wunjo:originalurl"), url.toLocalFile());
        newProps.insert(QStringLiteral("wunjo:clipname"), url.fileName());
        newProps.insert(QStringLiteral("wunjo:proxy"), QStringLiteral("-"));
        newProps.insert(QStringLiteral("_fullreload"), QStringLiteral("1"));
        QMetaObject::invokeMethod(pCore->activeBin(), "slotEditClipCommand", Qt::QueuedConnection, Q_ARG(QString, binId), Q_ARG(stringMap, sourceProps),
                                  Q_ARG(stringMap, newProps));
    });
    ProjectDialog::exec(Core::sharedQmlEngine(), editorWindow(), QStringLiteral("TranscodeWindow"), &session);
    if (checkProfile) {
        pCore->bin()->slotCheckProfile(binId);
    }
}

void MainWindow::slotTranscodeClip()
{
    const QString dialogFilter = FileFilter::Builder().defaultCategories().toQFilter();
    QString clipFolder = KRecentDirs::dir(QStringLiteral(":WunjoClipFolder"));
    QStringList urls = FilePicker::openMany(i18nc("@title:window", "Files to Transcode"), clipFolder, dialogFilter);
    if (urls.isEmpty()) {
        return;
    }
    slotTranscode(urls);
}

void MainWindow::slotSetDocumentRenderProfile(const QMap<QString, QString> &props)
{
    WunjoDoc *project = pCore->currentDoc();
    bool modified = false;
    QMapIterator<QString, QString> i(props);
    while (i.hasNext()) {
        i.next();
        if (project->getDocumentProperty(i.key()) == i.value()) {
            continue;
        }
        project->setDocumentProperty(i.key(), i.value());
        modified = true;
    }
    if (modified) {
        project->setModified();
    }
}

void MainWindow::slotUpdateTimecodeFormat(int ix)
{
    WunjoSettings::setFrametimecode(ix == 1);
    Q_EMIT pCore->updateProjectTimecode();
    m_clipMonitor->updateTimecodeFormat();
    m_projectMonitor->updateTimecodeFormat();
    Q_EMIT getCurrentTimeline()->controller()->frameFormatChanged();
    m_timeFormatButton->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
}

void MainWindow::applyToolMessageStyling()
{
    m_shell->setToolMode(m_currentEditMode == TimelineMode::InsertEdit, m_currentEditMode == TimelineMode::OverwriteEdit);
}


bool MainWindow::handleEscape()
{
    if (pCore->isMediaCapturing()) {
        pCore->switchCapture();
        return true;
    }
    if (pCore->isMediaMonitoring()) {
        slotShowTrackRec(false);
        return true;
    }
    if (!m_commandStack || !m_commandStack->activeStack() || !m_commandStack->activeStack()->canUndo()) {
        return false;
    }
    if (m_activeTool != ToolType::SelectTool) {
        m_buttonSelectTool->trigger();
    } else {
        getCurrentTimeline()->model()->requestClearSelection();
    }
    return true;
}

void MainWindow::slotRemoveFocus()
{
    if (handleEscape()) {
        return;
    }
    getCurrentTimeline()->focusPanel();
}

void MainWindow::slotShutdown()
{
    pCore->currentDoc()->setModified(false);
    // Ask the session to shut the machine down. Every desktop exposes this over
    // D-Bus and each one differently; the tools below reach the same services
    // without the application having to speak a bus, and cover the three
    // platforms with one code path.
#if defined(Q_OS_WIN)
    QProcess::startDetached(QStringLiteral("shutdown"), {QStringLiteral("/s"), QStringLiteral("/t"), QStringLiteral("0")});
#elif defined(Q_OS_MAC)
    QProcess::startDetached(QStringLiteral("osascript"), {QStringLiteral("-e"), QStringLiteral("tell app \"System Events\" to shut down")});
#else
    // systemctl asks logind, which is what the desktops' own prompts end up
    // calling. It refuses politely when the user may not power the machine off.
    if (!QProcess::startDetached(QStringLiteral("systemctl"), {QStringLiteral("poweroff")})) {
        pCore->displayMessage(i18n("Could not ask the system to shut down."), ErrorMessage);
    }
#endif
}

void MainWindow::slotSwitchMonitors()
{
    pCore->monitorManager()->slotSwitchMonitors(!m_clipMonitor->isActive());
    if (m_projectMonitor->isActive()) {
        focusTimeline();
    } else {
        Bin *bin = activeBin();
        if (bin) {
            bin->focusBinView();
        }
    }
}

void MainWindow::slotFocusTimecode()
{
    if (m_clipMonitor->isActive()) {
        m_clipMonitor->focusTimecode();
    } else if (m_projectMonitor) {
        m_projectMonitor->focusTimecode();
    }
}

void MainWindow::slotSwitchMonitorOverlay(QAction *action)
{
    if (pCore->monitorManager()->isActive(Wunjo::ClipMonitor)) {
        m_clipMonitor->switchMonitorInfo(action->data().toInt());
    } else {
        m_projectMonitor->switchMonitorInfo(action->data().toInt());
    }
}

void MainWindow::slotSwitchDropFrames(bool drop)
{
    WunjoSettings::setMonitor_dropframes(drop);
    m_clipMonitor->restart();
    m_projectMonitor->restart();
}

void MainWindow::slotInsertZoneToTree()
{
    if (!m_clipMonitor->isActive() || m_clipMonitor->currentController() == nullptr) {
        return;
    }
    QPoint info = m_clipMonitor->getZoneInfo();
    QString id;
    // clip monitor counts the frame after the out point as the zone out, so we
    // need to subtract 1 to get the actual last frame
    pCore->projectItemModel()->requestAddBinSubClip(id, info.x(), info.y() - 1, {}, m_clipMonitor->activeClipId());
}

void MainWindow::slotUpdateProxySettings()
{
    WunjoDoc *project = pCore->currentDoc();
    if (m_renderWidget) {
        m_renderWidget->updateProxyConfig(project->useProxy());
    }
    for (auto &b : m_binWidgets) {
        b->refreshProxySettings();
    }
}

void MainWindow::slotArchiveProject()
{
    WunjoDoc *doc = pCore->currentDoc();
    pCore->projectManager()->prepareSave();
    QString sceneData = pCore->projectManager()->projectSceneList(doc->url().adjusted(QUrl::RemoveFilename | QUrl::StripTrailingSlash).toLocalFile()).first;
    if (sceneData.isEmpty()) {
        Prompt::error(editorWindow(), i18n("Project file could not be saved for archiving."));
        return;
    }
    ArchiveController archive(ProjectArchive::Plan::current(sceneData, doc->extractCompositionLumas(), doc->extractExternalEffectFiles()));
    ProjectDialog::exec(Core::sharedQmlEngine(), editorWindow(), QStringLiteral("ArchiveWindow"), &archive);
    if (archive.success()) {
        m_statusMessages->setMessage(i18n("Project was successfully archived."), OperationCompletedMessage);
    }
}

void MainWindow::slotDownloadResources()
{
    m_onlineResourcesDock->open();
    m_onlineResourcesDock->setAsCurrentTab();
}

void MainWindow::slotProcessImportKeyframes(GraphicsRectItem type, const QString &tag, const QString &keyframes)
{
    Q_UNUSED(keyframes)
    Q_UNUSED(tag)
    if (type == AVWidget) {
        // This data should be sent to the effect stack
        // TODO REFAC reimplement
        // m_effectStack->setKeyframes(tag, data);
    } else if (type == TransitionWidget) {
        // This data should be sent to the transition stack
        // TODO REFAC reimplement
        // m_effectStack->transitionConfig()->setKeyframes(tag, data);
    } else {
        // Error
    }
}

void MainWindow::slotAlignPlayheadToMousePos()
{
    pCore->monitorManager()->activateMonitor(Wunjo::ProjectMonitor);
    getCurrentTimeline()->controller()->seekToMouse();
}

void MainWindow::triggerKey(QKeyEvent *ev)
{
    if (m_commands.triggerMonitorShortcut(*ev)) {
        ev->accept();
        return;
    }
    ev->ignore();
}

EditorDock *MainWindow::addDock(const QString &title, const QString &objectName, EditorSurface *surface, KDDockWidgets::Location area,
                                                          EditorDock *otherDockWidget, const QSize preferredSize)
{
    auto dock = new EditorDock(objectName);
    qDebug() << "Building dock: " << objectName;
    Q_ASSERT(surface);
    dock->setTitle(title);
    dock->setObjectName(objectName);
    surface->setObjectName(objectName);
    surface->setParent(dock);
    dock->setGuestItem(surface);
    auto *dockAction = new QAction(title, dock);
    dockAction->setCheckable(true);
    dockAction->setChecked(dock->isOpen());
    connect(dock, &EditorDock::isOpenChanged, dockAction, &QAction::setChecked);
    connect(dock, &EditorDock::titleChanged, dockAction, [dock, dockAction]() { dockAction->setText(dock->title()); });
    connect(dockAction, &QAction::triggered, dock, [dock](bool open) {
        if (open) {
            dock->open();
            dock->setAsCurrentTab();
        } else {
            dock->close();
        }
    });
    dockAction->setData(QStringLiteral("%1#%2").arg(title, objectName));
    if (area == KDDockWidgets::Location_None) {
        // Add widget as tab
        qDebug() << "Creating dock: " << objectName;
        Q_ASSERT(otherDockWidget != nullptr);
        otherDockWidget->addDockWidgetAsTab(dock, preferredSize);
    } else {
        mainDockWindow->addDockWidget(dock, area, otherDockWidget, preferredSize);
    }
    auto *guiActions = m_commands.category(QStringLiteral("interface"), i18n("Interface"));
    guiActions->addAction(objectName, dockAction);
    const QString actionText = KLocalizedString::removeAcceleratorMarker(dockAction->text());
    QAction *action = new QAction(i18n("Raise %1", actionText), this);
    action->setData(QStringLiteral("_raise"));
    connect(action, &QAction::triggered, this, [dock]() {
        dock->open();
        dock->setAsCurrentTab();
        dock->setFocus(Qt::OtherFocusReason);
    });
    action->setParent(dock);
    guiActions->addAction("raise_" + dock->objectName(), action);
    return dock;
}

bool MainWindow::isMixedTabbed() const
{
    return m_mixerDock->asDockWidgetController()->isTabbed();
    return false;
}

void MainWindow::slotUpdateMonitorOverlays(int id, int code)
{
    MenuModel *monitorOverlay = commandMenu(QStringLiteral("monitor_config_overlay"));
    if (!monitorOverlay) {
        return;
    }
    QList<QAction *> actions = monitorOverlay->actions();
    for (QAction *ac : std::as_const(actions)) {
        int mid = ac->data().toInt();
        if (mid == Monitor::InfoOverlay || mid == Monitor::ClipJobsOverlay) {
            ac->setVisible(id == Wunjo::ClipMonitor);
        }
        ac->setChecked(code & mid);
    }
}

void MainWindow::raiseMonitor(bool clipMonitor, bool raise)
{
    if (clipMonitor) {
        // A bin click already has a visible source monitor in the editing layout.
        // Explicit requests to raise the monitor still open its own dock.
        if (!raise && pCore->bin()->rootObject()->property("combined").toBool()) {
            return;
        }
        if (raise) {
            m_clipMonitorDock->open();
        }
        m_clipMonitorDock->setAsCurrentTab();
    } else {
        if (raise) {
            m_projectMonitorDock->open();
        }
        m_projectMonitorDock->setAsCurrentTab();
    }
}

void MainWindow::slotToggleAutoPreview(bool enable)
{
    WunjoSettings::setAutopreview(enable);
    if (enable && getCurrentTimeline()) {
        getCurrentTimeline()->controller()->startPreviewRender();
    }
}

void MainWindow::showTimelineToolbarMenu(const QPointF &pos)
{
    auto *menu = new MenuModel(this);
    menu->addAction(actionCollection()->action(KStandardAction::name(KStandardAction::ConfigureToolbars)));
    auto *contextSize = menu->addMenu(i18n("Icon Size"));
    auto *sizeGroup = new QActionGroup(contextSize);
    const int currentSize = m_layout->iconSize();
    const int defaultSize = m_layout->defaultIconSize();
    QAction *a = new QAction(i18nc("@item:inmenu Icon size", "Default"), contextSize);
    a->setData(defaultSize);
    a->setCheckable(true);
    if (defaultSize == currentSize) {
        a->setChecked(true);
    }
    a->setActionGroup(sizeGroup);
    contextSize->addAction(a);
    KIconTheme *theme = KIconLoader::global()->theme();
    QList<int> avSizes;
    if (theme) {
        avSizes = theme->querySizes(KIconLoader::Toolbar);
    }

    std::sort(avSizes.begin(), avSizes.end());

    if (avSizes.count() < 10) {
        // Fixed or threshold type icons
        for (int it : avSizes) {
            QString text;
            if (it < 19) {
                text = i18n("Small (%1x%2)", it, it);
            } else if (it < 25) {
                text = i18n("Medium (%1x%2)", it, it);
            } else if (it < 35) {
                text = i18n("Large (%1x%2)", it, it);
            } else {
                text = i18n("Huge (%1x%2)", it, it);
            }

            // save the size in the contextIconSizes map
            auto *sizeAction = new QAction(text, contextSize);
            sizeAction->setData(it);
            sizeAction->setCheckable(true);
            sizeAction->setActionGroup(sizeGroup);
            if (it == currentSize) {
                sizeAction->setChecked(true);
            }
            contextSize->addAction(sizeAction);
        }
    } else {
        // Scalable icons.
        const int progression[] = {16, 22, 32, 48, 64, 96, 128, 192, 256};

        for (int i : progression) {
            for (int it : avSizes) {
                if (it >= i) {
                    QString text;
                    if (it < 19) {
                        text = i18n("Small (%1x%2)", it, it);
                    } else if (it < 25) {
                        text = i18n("Medium (%1x%2)", it, it);
                    } else if (it < 35) {
                        text = i18n("Large (%1x%2)", it, it);
                    } else {
                        text = i18n("Huge (%1x%2)", it, it);
                    }

                    // save the size in the contextIconSizes map
                    auto *sizeAction = new QAction(text, contextSize);
                    sizeAction->setData(it);
                    sizeAction->setCheckable(true);
                    sizeAction->setActionGroup(sizeGroup);
                    if (it == currentSize) {
                        sizeAction->setChecked(true);
                    }
                    contextSize->addAction(sizeAction);
                    break;
                }
            }
        }
    }
    connect(contextSize, &MenuModel::triggered, this, &MainWindow::setTimelineToolbarIconSize);
    QuickMenu::popupTemporary(menu, m_timelineTabs->rootObject(), pos);
}

void MainWindow::setTimelineToolbarIconSize(QAction *a)
{
    if (!a) {
        return;
    }
    int size = a->data().toInt();
    m_layout->setIconSize(size);
}

void MainWindow::slotManageCache()
{
    auto *doc = pCore->currentDoc();
    if (!doc) {
        return;
    }
    ProjectCache project(doc, nullptr);
    CacheManager cache(doc, &project);
    connect(&project, &ProjectCache::disableProxies, this, &MainWindow::slotDisableProxies);
    connect(&project, &ProjectCache::disablePreview, this, [this] { slotClearPreviewRender(false); });

    QQuickView view(Core::sharedQmlEngine(), nullptr);
    view.setTransientParent(editorWindow());
    view.setModality(Qt::ApplicationModal);
    view.setTitle(i18n("Manage Cache Data"));
    view.setResizeMode(QQuickView::SizeRootObjectToView);
    view.setMinimumSize(QSize(580, 480));
    view.resize(QSize(720, 616).boundedTo(view.screen()->availableSize() * 0.95));
    view.setInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(&cache)},
                               {QStringLiteral("project"), QVariant::fromValue(&project)},
                               {QStringLiteral("hasProject"), pCore->bin()->hasUserClip()}});
    view.loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("ManageCache"));
    if (!view.rootObject()) {
        qWarning() << view.errors();
        return;
    }
    QEventLoop loop;
    connect(doc, &QObject::destroyed, &view, &QWindow::close);
    connect(&view, &QWindow::visibleChanged, &loop, [&loop](bool visible) {
        if (!visible) {
            loop.quit();
        }
    });
    view.show();
    if (view.isVisible()) {
        loop.exec();
    }
}

void MainWindow::slotUpdateCompositing(bool checked)
{
    getCurrentTimeline()->controller()->switchCompositing(checked);
    pCore->currentDoc()->setModified();
}

void MainWindow::slotUpdateCompositeAction(bool enable)
{
    m_compositeAction->setChecked(enable);
}

void MainWindow::showMenuBar(bool show)
{
    if (!show) {
        Prompt::information(editorWindow(), i18n("This will hide the menu bar completely. You can show it again by typing Ctrl+M."),
                            i18n("Hide menu bar"), QStringLiteral("show-menubar-warning"));
    }
    m_shell->setMenuVisible(show);
    KSharedConfig::openConfig()->group("MainWindow").writeEntry("MenuBar", show ? "Enabled" : "Disabled");
}

TimelineWidget *MainWindow::getCurrentTimeline() const
{
    return m_timelineTabs->getCurrentTimeline();
}

TimelineWidget *MainWindow::getTimeline(const QUuid uuid) const
{
    return m_timelineTabs->getTimeline(uuid);
}

void MainWindow::getSequenceProperties(const QUuid &uuid, QMap<QString, QString> &props)
{
    TimelineWidget *w = getTimeline(uuid);
    if (w) {
        w->controller()->getSequenceProperties(props);
    }
}

bool MainWindow::hasTimeline() const
{
    return m_timelineTabs != nullptr;
}

void MainWindow::closeTimelineTab(const QUuid uuid, bool onDeletion, bool checkActiveClosed)
{
    m_timelineTabs->closeTimelineTab(uuid, checkActiveClosed);
    if (onDeletion) {
        resetSubtitles(uuid);
    }
}

const QStringList MainWindow::openedSequences() const
{
    if (m_timelineTabs) {
        return m_timelineTabs->openedSequences();
    }
    return QStringList();
}

void MainWindow::resetTimelineTracks()
{
    TimelineWidget *current = getCurrentTimeline();
    if (current) {
        current->controller()->resetTrackHeight();
    }
}

void MainWindow::slotRemapItemTime()
{
    TimelineWidget *current = getCurrentTimeline();
    if (current) {
        current->controller()->remapItemTime(-1);
    }
}

void MainWindow::slotEditItemSpeed()
{
    TimelineWidget *current = getCurrentTimeline();
    if (current) {
        current->controller()->changeItemSpeed(-1, -1);
    }
}

void MainWindow::slotSwitchTimelineZone(bool active)
{
    pCore->currentDoc()->setDocumentProperty(QStringLiteral("enableTimelineZone"), active ? QStringLiteral("1") : QStringLiteral("0"));
    Q_EMIT getCurrentTimeline()->controller()->useRulerChanged();
    QSignalBlocker blocker(m_useTimelineZone);
    m_useTimelineZone->setActive(active);
}

void MainWindow::slotGrabItem()
{
    getCurrentTimeline()->controller()->grabCurrent();
}

void MainWindow::slotAudioZoomIn()
{
    if (WunjoSettings::normalizechannels()) {
        WunjoSettings::setNormalizechannels(false);
    }
    if (WunjoSettings::waveformScaler() < 5) {
        WunjoSettings::setWaveformScaler(WunjoSettings::waveformScaler() * 2);
    }
    slotNormalizeAudioChannel(true);
}

void MainWindow::slotAudioZoomOut()
{
    if (WunjoSettings::normalizechannels()) {
        WunjoSettings::setNormalizechannels(false);
    }
    if (WunjoSettings::waveformScaler() > 1) {
        WunjoSettings::setWaveformScaler(WunjoSettings::waveformScaler() / 2);
    }
    slotNormalizeAudioChannel(true);
}

void MainWindow::slotAudioZoomReset()
{
    if (WunjoSettings::normalizechannels()) {
        WunjoSettings::setNormalizechannels(false);
    }
    WunjoSettings::setWaveformScaler(1);
    slotNormalizeAudioChannel(true);

}

void MainWindow::slotAudioZoomCycle()
{
    if (WunjoSettings::normalizechannels()) {
        WunjoSettings::setNormalizechannels(false);
    }
    if (WunjoSettings::waveformScaler() < 5) {
        WunjoSettings::setWaveformScaler(WunjoSettings::waveformScaler() * 2);
    } else {
        WunjoSettings::setWaveformScaler(1);
    }
    slotNormalizeAudioChannel(true);
}

void MainWindow::updateAudioWaveformActionIcon()
{
    // TODO: remove icon check once we require KF > 6.1
    QString waveformIconName = QIcon::hasThemeIcon(QStringLiteral("waveform")) ? QStringLiteral("waveform") : QStringLiteral("wunjo-show-audiothumb");
    if (WunjoSettings::waveformScaler() > 1 && WunjoSettings::audiothumbnails()) {
        int iconSize = QApplication::style()->pixelMetric(QStyle::PM_SmallIconSize);
        QImage img = QIcon::fromTheme(waveformIconName).pixmap(iconSize, iconSize).toImage();
        KIconEffect::toMonochrome(img, Qt::red, Qt::red, 1.0);
        m_buttonAudioThumbs->setIcon(QIcon(QPixmap::fromImage(img)));
    } else {
        m_buttonAudioThumbs->setIcon(QIcon::fromTheme(waveformIconName));
    }
}

void MainWindow::slotCollapse()
{
    if (EditorWorkspace::hasFocus(pCore->bin())) {
        pCore->bin()->expandCurrent();
    } else if (EditorWorkspace::hasFocus(m_effectStackDock)) {
        m_assetPanel->collapseCurrentEffect();
    } else {
        getCurrentTimeline()->controller()->collapseActiveTrack();
    }
}

void MainWindow::slotCollapseAll()
{
    if (EditorWorkspace::hasFocus(pCore->bin())) {
        pCore->bin()->expandAll();
    } else if (EditorWorkspace::hasFocus(m_effectStackDock)) {
        Q_EMIT m_assetPanel->slotSwitchCollapseAll();
    } else {
        getCurrentTimeline()->controller()->collapseAllTracks();
    }
}

void MainWindow::slotExpandClip()
{
    getCurrentTimeline()->controller()->expandActiveClip();
}

bool MainWindow::timelineVisible() const
{
    return m_timelineTabs && m_timelineTabs->isVisible();
}

void MainWindow::slotActivateAudioTrackSequence()
{
    auto *action = qobject_cast<QAction *>(sender());
    const QList<int> trackIds = getCurrentTimeline()->model()->getTracksIds(true);
    int trackPos = qBound(0, action->data().toInt(), trackIds.count() - 1);
    int tid = trackIds.at(trackPos);
    getCurrentTimeline()->controller()->setActiveTrack(tid);
}

void MainWindow::slotActivateVideoTrackSequence()
{
    auto *action = qobject_cast<QAction *>(sender());
    const QList<int> trackIds = getCurrentTimeline()->model()->getTracksIds(false);
    int trackPos = qBound(0, action->data().toInt(), trackIds.count() - 1);
    int tid = trackIds.at(trackIds.count() - 1 - trackPos);
    getCurrentTimeline()->controller()->setActiveTrack(tid);
    if (m_activeTool == ToolType::MulticamTool) {
        pCore->monitorManager()->slotPerformMultiTrackMode();
    }
}

void MainWindow::slotActivateTarget()
{
    auto *action = qobject_cast<QAction *>(sender());
    if (action) {
        int ix = action->data().toInt();
        getCurrentTimeline()->controller()->assignCurrentTarget(ix);
    }
}

void MainWindow::resetSubtitles(const QUuid &uuid)
{
    // Hide subtitle track
    m_buttonSubtitleEditTool->setChecked(false);
    WunjoSettings::setShowSubtitles(false);
    pCore->subtitleWidget()->setModel(nullptr);
    if (pCore->currentDoc()) {
        std::shared_ptr<TimelineItemModel> timeline = pCore->currentDoc()->getTimeline(uuid);
        if (timeline && timeline->hasSubtitleModel()) {
            auto subModel = timeline->getSubtitleModel();
            QMap<std::pair<int, QString>, QString> currentSubs = subModel->getSubtitlesList();
            QMapIterator<std::pair<int, QString>, QString> i(currentSubs);
            while (i.hasNext()) {
                i.next();
                const QString workPath = pCore->currentDoc()->subTitlePath(uuid, i.key().first, false);
                QFile workFile(workPath);
                if (workFile.exists()) {
                    workFile.remove();
                }
            }
        }
    }
}

void MainWindow::slotShowSubtitles(bool show)
{
    const QUuid uuid = getCurrentTimeline()->model()->uuid();
    WunjoSettings::setShowSubtitles(show);
    if (getCurrentTimeline()->model()->hasSubtitleModel()) {
        getCurrentTimeline()->connectSubtitleModel(false);
    } else {
        QMap<QString, QString> props = QMap<QString, QString>();
        slotEditSubtitle(props);
    }
    pCore->currentDoc()->setSequenceProperty(uuid, QStringLiteral("hidesubtitle"), show ? 0 : 1);
}

void MainWindow::slotInitSubtitle(const QMap<QString, QString> &subProperties, const QUuid &uuid)
{
    std::shared_ptr<TimelineItemModel> timeline = pCore->currentDoc()->getTimeline(uuid);
    Q_ASSERT(!timeline->hasSubtitleModel());
    std::shared_ptr<SubtitleModel> subtitleModel = timeline->createSubtitleModel();
    // Starting a new subtitle for this project
    pCore->subtitleWidget()->setModel(subtitleModel);
    subtitleModel->loadProperties(subProperties);
    if (uuid == pCore->currentTimelineId() && pCore->currentDoc()->getSequenceProperty(uuid, QStringLiteral("hidesubtitle")).toInt() == 0) {
        WunjoSettings::setShowSubtitles(true);
        m_buttonSubtitleEditTool->setChecked(true);
        getCurrentTimeline()->connectSubtitleModel(true);
    }
}

void MainWindow::slotEditSubtitle(const QMap<QString, QString> &subProperties)
{
    bool hasSubtitleModel = getCurrentTimeline()->hasSubtitles();
    if (!hasSubtitleModel) {
        std::shared_ptr<SubtitleModel> subtitleModel = getCurrentTimeline()->model()->createSubtitleModel();
        // Starting a new subtitle for this project
        pCore->subtitleWidget()->setModel(subtitleModel);
        m_buttonSubtitleEditTool->setChecked(true);
        WunjoSettings::setShowSubtitles(true);
        if (!subProperties.isEmpty()) {
            subtitleModel->loadProperties(subProperties);
            // Load the disabled / locked state of the subtitle
            Q_EMIT getCurrentTimeline()->controller()->subtitlesLockedChanged();
            Q_EMIT getCurrentTimeline()->controller()->subtitlesDisabledChanged();
        }
        getCurrentTimeline()->connectSubtitleModel(true);
        // Update subtitle track combo list
        Q_EMIT getCurrentTimeline()->controller()->subtitlesListChanged();
    } else {
        WunjoSettings::setShowSubtitles(m_buttonSubtitleEditTool->isChecked());
        getCurrentTimeline()->connectSubtitleModel(false);
    }
}

void MainWindow::slotAddSubtitle(const QString &text)
{
    showSubtitleTrack();
    getCurrentTimeline()->model()->getSubtitleModel()->addSubtitle(-1, 0, text);
}

void MainWindow::slotDisableSubtitle()
{
    getCurrentTimeline()->controller()->switchSubtitleDisable();
}

void MainWindow::slotLockSubtitle()
{
    getCurrentTimeline()->controller()->switchSubtitleLock();
}

void MainWindow::showSubtitleTrack()
{
    if (!getCurrentTimeline()->hasSubtitles() || !m_buttonSubtitleEditTool->isChecked()) {
        m_buttonSubtitleEditTool->setChecked(true);
        slotEditSubtitle();
    }
}

void MainWindow::slotImportSubtitle()
{
    showSubtitleTrack();
    getCurrentTimeline()->controller()->importSubtitle();
}

void MainWindow::slotManageSubtitle()
{
    showSubtitleTrack();
    getCurrentTimeline()->controller()->subtitlesMenuActivated(-1);
}

void MainWindow::slotExportSubtitle()
{
    if (!getCurrentTimeline()->hasSubtitles()) {
        pCore->displayMessage(i18n("No subtitles in current project"), ErrorMessage);
        return;
    }
    getCurrentTimeline()->controller()->exportSubtitle();
}

void MainWindow::slotSpeechRecognition()
{
    if (!getCurrentTimeline()->hasSubtitles()) {
        slotEditSubtitle();
    }
    getCurrentTimeline()->controller()->subtitleSpeechRecognition();
}

void MainWindow::slotCopyDebugInfo()
{
    // General note for this function: since the information targets developers, we don't want it to be translated

    QString debuginfo;
    QString packageType;
    switch (pCore->packageType()) {
    case LinuxPackageType::AppImage:
        packageType = QStringLiteral("AppImage");
        break;
    case LinuxPackageType::Flatpak:
        packageType = QStringLiteral("Flatpak");
        break;
    case LinuxPackageType::Snap:
        packageType = QStringLiteral("Snap");
        break;
    default:
        packageType = QStringLiteral("Unknown/Default");
        break;
    }
    QList<KAboutComponent> components = KAboutData::applicationData().components();
    for (auto &c : components) {
        debuginfo.append(QStringLiteral("%1: %2\n").arg(c.name(), c.version()));
    }
    debuginfo.append(QStringLiteral("Package Type: %1\n").arg(packageType));
    debuginfo.append(QStringLiteral("Qt: %1 (built against %2 %3)\n").arg(QString::fromLocal8Bit(qVersion()), QT_VERSION_STR, QSysInfo::buildAbi()));
    debuginfo.append(QStringLiteral("Frameworks: %2\n").arg(KCoreAddons::versionString()));
    debuginfo.append(QStringLiteral("System: %1\n").arg(QSysInfo::prettyProductName()));
    debuginfo.append(QStringLiteral("Kernel: %1 %2\n").arg(QSysInfo::kernelType(), QSysInfo::kernelVersion()));
    debuginfo.append(QStringLiteral("CPU: %1\n").arg(QSysInfo::currentCpuArchitecture()));
    debuginfo.append(QStringLiteral("Windowing System: %1\n").arg(QGuiApplication::platformName()));
    if (m_clipMonitor) {
        debuginfo.append(QStringLiteral("GPU: %1\n").arg(m_clipMonitor->getGPUInfo().join(QLatin1Char('/'))));
    }
    debuginfo.append(QStringLiteral("Movit (GPU): %1\n").arg(WunjoSettings::gpu_accel() ? QStringLiteral("enabled") : QStringLiteral("disabled")));
    debuginfo.append(QStringLiteral("Track Compositing: %1\n").arg(TransitionsRepository::get()->getCompositingTransition()));
    QClipboard *clipboard = QApplication::clipboard();
    clipboard->setText(debuginfo);
}

bool MainWindow::eventFilter(QObject *object, QEvent *event)
{
    switch (event->type()) {
    case QEvent::ApplicationPaletteChange:
        if (object != this && object != editorWindow()) {
            break;
        }
        // The bundled icons use stroke:currentColor + a ColorScheme-Text style
        // that KIconLoader rewrites from the active scheme. Drop cached renders
        // and notify consumers so icons recolor (white↔dark) on a theme switch.
        QPixmapCache::clear();
        for (auto grp : {KIconLoader::Desktop, KIconLoader::Toolbar, KIconLoader::MainToolbar, KIconLoader::Small, KIconLoader::Panel, KIconLoader::Dialog}) {
            KIconLoader::global()->emitChange(grp);
        }
        if (m_assetPanel) {
            m_assetPanel->clear();
        }
        if (m_clipMonitor) {
            m_clipMonitor->refreshPalette();
        }
        if (m_projectMonitor) {
            m_projectMonitor->refreshPalette();
        }
        if (m_timelineTabs) {
            if (getCurrentTimeline() && getCurrentTimeline()->controller()) {
                getCurrentTimeline()->controller()->resetView();
            }
        }
        applyToolMessageStyling();

        Q_EMIT pCore->updatePalette();
        break;
    default:
        break;
    }
    return QObject::eventFilter(object, event);
}

void MainWindow::slotRemoveBinDock(const QString &name)
{
    EditorDock *toDelete = nullptr;
    int ix = 0;
    for (auto &b : m_binWidgets) {
        if (b->dockName() == name) {
            toDelete = EditorWorkspace::dock(b);
            m_binWidgets.takeAt(ix);
            break;
        }
        ix++;
    }
    if (toDelete) {
        toDelete->deleteLater();
    }
    if (!m_windowClosing) {
        WunjoSettings::setBinsCount(m_binWidgets.size());
        updateDockMenu();
    }
}

void MainWindow::addBin(Bin *bin, const QString &binName, bool updateCount, const QString &objectName)
{
    connect(bin, &Bin::findInTimeline, this, &MainWindow::slotClipInTimeline, Qt::DirectConnection);
    connect(bin, &Bin::setupTargets, this, [&](bool hasVideo, QMap<int, QString> audioStreams) {
        if (getCurrentTimeline() && getCurrentTimeline()->controller()) {
            getCurrentTimeline()->controller()->setTargetTracks(hasVideo, audioStreams);
        }
    });
    m_binWidgets << bin;
    if (m_binWidgets.size() > 1) {
        // This is a secondary bin widget
        int ix = 2;
        // Ensure we have a unique id
        QStringList objectNames;
        for (auto &b : m_binWidgets) {
            auto *p = EditorWorkspace::dock(b);
            if (p) {
                objectNames << p->objectName();
            }
        }
        QString newBinName = objectName.isEmpty() ? QStringLiteral("project_bin_%1").arg(ix) : objectName;
        while (objectNames.contains(newBinName)) {
            ix++;
            newBinName = QStringLiteral("project_bin_%1").arg(ix);
        }
        EditorDock *binDock =
            addDock(binName.isEmpty() ? i18n("Project Bin %1", ix) : binName, newBinName, EditorWorkspace::surface(bin), KDDockWidgets::Location_None, m_projectBinDock);
        if (pCore->guiReady()) {
            bin->setupGeneratorMenu();
        }
        connect(bin, &Bin::requestShowClipProperties, getBin(), &Bin::showClipProperties, Qt::QueuedConnection);
        connect(bin, &Bin::requestBinClose, this, [this, binDock]() { Q_EMIT removeBinDock(binDock->objectName()); });
        binDock->open();
        binDock->setAsCurrentTab();
    }
    if (updateCount) {
        WunjoSettings::setBinsCount(m_binWidgets.size());
    }
    if (pCore->guiReady()) {
        updateDockMenu();
    }
}

void MainWindow::cleanBins()
{
    // Close secondary bins
    bool binHasFocus = false;
    while (m_binWidgets.size() > 1) {
        int ix = 0;
        auto bin = m_binWidgets.at(ix);
        if (!binHasFocus && (EditorWorkspace::hasFocus(bin))) {
            binHasFocus = true;
        }
        if (bin->isMainBin()) {
            ix = 1;
            bin = m_binWidgets.at(ix);
            if (!binHasFocus && (EditorWorkspace::hasFocus(bin))) {
                binHasFocus = true;
            }
        }
        auto toDelete = EditorWorkspace::dock(bin);
        m_binWidgets.takeAt(ix);
        delete toDelete;
    }

    // Clean main bins last
    for (auto &bin : m_binWidgets) {
        if (!bin->isMainBin()) {
            continue;
        }
        bin->cleanDocument();
    }
    // Ensure monitor is cleared
    if (!binHasFocus) {
        pCore->getMonitor(Wunjo::ClipMonitor)->refreshMonitor();
    }
}

void MainWindow::loadExtraBins(const QStringList binInfo)
{
    QString folderName;
    QStringList existingNames;
    pCore->lastActiveBin.clear();

    for (auto &bin : m_binWidgets) {
        EditorDock *dock = EditorWorkspace::dock(bin);
        if (!dock) {
            continue;
        }
        bool binFound = false;
        const QString dockName = dock->objectName() + QLatin1Char(':');
        for (const QString &info : binInfo) {
            if (info.startsWith(dockName)) {
                existingNames << bin->loadInfo(info.split(QLatin1Char(':')), existingNames);
                binFound = true;
                break;
            }
        }
        if (!binFound) {
            // Init bin with default settings
            existingNames << bin->loadInfo({}, existingNames);
        }
    }
}

const QStringList MainWindow::extraBinIds() const
{
    QStringList ids;
    for (auto &b : m_binWidgets) {
        ids << b->binInfoToString();
    }
    return ids;
}

void MainWindow::folderRenamed(const QString &binId, const QString &folderName)
{
    for (auto &b : m_binWidgets) {
        // Find out dock widget
        if (b->rootFolderId() == binId) {
            EditorDock *dock = EditorWorkspace::dock(b);
            if (dock) {
                dock->setTitle(folderName);
            }
            break;
        }
    }
}

void MainWindow::blockBins(bool block)
{
    for (auto &b : m_binWidgets) {
        b->blockBin(block);
    }
}

Bin *MainWindow::getBin()
{
    if (m_binWidgets.isEmpty()) {
        return nullptr;
    }
    return m_binWidgets.first();
}

Bin *MainWindow::activeBin()
{
    if (!pCore->lastActiveBin.isEmpty()) {
        for (auto &bin : m_binWidgets) {
            if (bin->dockName() == pCore->lastActiveBin) {
                return bin;
            }
        }
    }
    for (auto *bin : std::as_const(m_binWidgets)) {
        if (EditorWorkspace::hasFocus(bin)) {
            return bin;
        }
    }
    return m_binWidgets.first();
}

int MainWindow::binCount() const
{
    if (m_binWidgets.isEmpty()) {
        return 0;
    }
    return m_binWidgets.count();
}

void MainWindow::checkForNewVersion()
{
    if (!WunjoSettings::checkForUpdate()) {
        return;
    }
    // At most once a week. The interval is deliberately long: this exists so
    // people hear about a release eventually, not so the application phones
    // home on every launch.
    const QDateTime last = WunjoSettings::lastUpdateCheck();
    if (last.isValid() && last.daysTo(QDateTime::currentDateTime()) < 7) {
        return;
    }
    // Written before the answer arrives, not after: a machine that is offline
    // every Monday would otherwise retry on every single startup.
    WunjoSettings::setLastUpdateCheck(QDateTime::currentDateTime());

    static const QString releasesApi = QStringLiteral("https://api.github.com/repos/wladradchenko/wunjo.wladradchenko.ru/releases/latest");
    auto *manager = new QNetworkAccessManager(this);
    QNetworkRequest request{QUrl(releasesApi)};
    request.setRawHeader("Accept", "application/vnd.github+json");
    // GitHub refuses requests without one, and an honest agent is how they can
    // tell this traffic apart if it ever misbehaves.
    request.setHeader(QNetworkRequest::UserAgentHeader, QStringLiteral("WunjoMake/%1").arg(QStringLiteral(WUNJO_VERSION)));
    QNetworkReply *reply = manager->get(request);
    connect(reply, &QNetworkReply::finished, this, [this, reply, manager]() {
        reply->deleteLater();
        manager->deleteLater();
        if (reply->error() != QNetworkReply::NoError) {
            // No network, rate limited, no releases yet: all of them mean "ask
            // again next week", and none of them are the user's problem.
            return;
        }
        const QJsonObject release = QJsonDocument::fromJson(reply->readAll()).object();
        if (release.value(QStringLiteral("draft")).toBool() || release.value(QStringLiteral("prerelease")).toBool()) {
            return;
        }
        // Dates, not version numbers. Whether a release is newer than this
        // build is a fact; whether "3.0.0" sorts before some future tag is a
        // promise about numbering that a re-tag, a hotfix branch or a change of
        // scheme would quietly break. Version numbers are only what gets shown.
        const QDate published = QDateTime::fromString(release.value(QStringLiteral("published_at")).toString(), Qt::ISODate).date();
        const QDate built = QDate::fromString(QStringLiteral(WUNJO_BUILD_DATE), Qt::ISODate);
        if (!published.isValid() || !built.isValid() || published <= built) {
            return;
        }
        const QString latest = QStringUtils::versionFromReleaseTag(release.value(QStringLiteral("tag_name")).toString());
        const QString current = QStringLiteral(WUNJO_VERSION);
        if (latest.isEmpty() || latest == current) {
            // The current release may have been published days after it was built.
            return;
        }
        const QString page = release.value(QStringLiteral("html_url")).toString();
        QAction *updateAction = new QAction(i18n("Go to download page"), this);
        connect(updateAction, &QAction::triggered, this, [page]() {
            QDesktopServices::openUrl(QUrl(page.isEmpty() ? QStringLiteral("https://wunjo.online/product/make#install") : page));
        });
        QAction *abortAction = new QAction(i18n("Never check again"), this);
        connect(abortAction, &QAction::triggered, this, []() { WunjoSettings::setCheckForUpdate(false); });
        Q_EMIT pCore->displayBinMessage(i18n("Wunjo Make %1 is available — you are running %2.", latest, current), KMessageWidget::Information,
                                        {updateAction, abortAction}, true, BinMessage::BinCategory::UpdateMessage);
    });
}

void MainWindow::checkMaxCacheSize()
{
    if (WunjoSettings::lastCacheCheck().daysTo(QDateTime::currentDateTime()) < 12) {
        return;
    }
    WunjoSettings::setLastCacheCheck(QDateTime::currentDateTime());
    // Check cached data size
    if (WunjoSettings::maxcachesize() <= 0 || pCore->currentDoc() == nullptr) {
        return;
    }
    bool ok;
    QDir cacheDir = pCore->currentDoc()->getCacheDir(SystemCacheRoot, &ok);
    if (!ok) {
        return;
    }
    QDir backupFolder(QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + QStringLiteral("/.backup"));
    QList<QDir> toAdd;
    QList<QDir> toRemove;
    if (cacheDir.exists()) {
        toAdd << cacheDir;
    }
    if (backupFolder.exists()) {
        toAdd << cacheDir;
    }
    if (cacheDir.cd(QStringLiteral("knewstuff"))) {
        toRemove << cacheDir;
        cacheDir.cdUp();
    }
    if (cacheDir.cd(QStringLiteral("attica"))) {
        toRemove << cacheDir;
        cacheDir.cdUp();
    }
    if (cacheDir.cd(QStringLiteral("proxy"))) {
        toRemove << cacheDir;
        cacheDir.cdUp();
    }
    pCore->displayMessage(i18n("Checking cached data size"), InformationMessage);
    while (!toAdd.isEmpty()) {
        QDir dir = toAdd.takeFirst();
        m_totalCacheJobs++;
        QFutureWatcher<KIO::filesize_t> *watcher = new QFutureWatcher<KIO::filesize_t>(this);
        connect(watcher, &QFutureWatcherBase::finished, this, [this, watcher] {
            KIO::filesize_t size = watcher->result();
            m_totalCacheSize += size;
            m_totalCacheJobs--;
            watcher->deleteLater();
            if (m_totalCacheJobs == 0 && m_totalCacheSize > KIO::filesize_t(1048576) * WunjoSettings::maxcachesize()) {
                slotManageCache();
            }
        });
        QFuture<KIO::filesize_t> future = QtConcurrent::run(&MainWindow::fetchFolderSize, this, dir.absolutePath());
        watcher->setFuture(future);
    }
    while (!toRemove.isEmpty()) {
        QDir dir = toRemove.takeFirst();
        m_totalCacheJobs++;
        QFutureWatcher<KIO::filesize_t> *watcher = new QFutureWatcher<KIO::filesize_t>(this);
        connect(watcher, &QFutureWatcherBase::finished, this, [this, watcher] {
            KIO::filesize_t size = watcher->result();
            m_totalCacheSize -= size;
            m_totalCacheJobs--;
            watcher->deleteLater();
            if (m_totalCacheJobs == 0 && m_totalCacheSize > KIO::filesize_t(1048576) * WunjoSettings::maxcachesize()) {
                slotManageCache();
            }
        });
        QFuture<KIO::filesize_t> future = QtConcurrent::run(&MainWindow::fetchFolderSize, this, dir.absolutePath());
        watcher->setFuture(future);
    }
}

void MainWindow::manageClipJobs(AbstractTask::JOBTYPE type, QWindow *owner)
{
    ClipJobSettings dialog(type == AbstractTask::SPEEDJOB ? QStringLiteral("timewarp") : QStringLiteral("stabilize"));
    ProjectDialog::exec(Core::sharedQmlEngine(), owner ? owner : editorWindow(), QStringLiteral("ClipJobManagerWindow"), &dialog);
    // Rebuild list of clip jobs
    buildDynamicActions();
    loadClipActions();
}

TimelineWidget *MainWindow::openTimeline(const QUuid &uuid, int ix, const QString &tabName, std::shared_ptr<TimelineItemModel> timelineModel,
                                         bool openInMonitor)
{
    // Create a new timeline tab
    WunjoDoc *project = pCore->currentDoc();
    TimelineWidget *timeline =
        m_timelineTabs->addTimeline(uuid, ix, tabName, timelineModel, pCore->monitorManager()->projectMonitor()->getControllerProxy(), openInMonitor);
    slotSetZoom(project->zoom(uuid).x(), false);
    if (openInMonitor) {
        m_projectMonitor->slotLoadClipZone(project->zone(uuid));
    }
    getTimeline(uuid)->controller()->setZone(project->zone(uuid), false);
    getTimeline(uuid)->controller()->setScrollPos(project->getSequenceProperty(uuid, QStringLiteral("scrollPos")).toInt());
    return timeline;
}

void MainWindow::seekIfCurrent(const QUuid uuid, int pos)
{
    if (getCurrentTimeline()->getUuid() == uuid) {
        pCore->monitorManager()->projectMonitor()->slotSeek(pos);
    }
}

bool MainWindow::raiseTimeline(const QUuid &uuid)
{
    return m_timelineTabs->raiseTimeline(uuid);
}

void MainWindow::connectTimeline()
{
    qDebug() << "::::::::::: connecting timeline: " << getCurrentTimeline()->getUuid() << ", DUR: " << getCurrentTimeline()->controller()->duration();
    if (!getCurrentTimeline()->model()) {
        qDebug() << "::::::::::: TIMELINE HAS NO MODEL";
    }
    // We just switched timeline, ensure a monitor effects view does not remain from previous
    m_projectMonitor->resetScene();
    const QUuid uuid = getCurrentTimeline()->getUuid();
    pCore->projectManager()->setActiveTimeline(uuid);
    connect(m_projectMonitor, &Monitor::multitrackView, getCurrentTimeline()->controller(), &TimelineController::slotMultitrackView, Qt::UniqueConnection);
    connect(m_projectMonitor, &Monitor::activateTrack, getCurrentTimeline()->controller(), &TimelineController::activateTrackAndSelect, Qt::UniqueConnection);
    connect(getCurrentTimeline()->controller(), &TimelineController::timelineClipSelected, this, [&](bool selected) {
        m_loopClip->setEnabled(selected);
        Q_EMIT pCore->library()->enableAddSelection(selected);
    });
    connect(pCore->library(), &LibraryWidget::saveTimelineSelection, getCurrentTimeline()->controller(), &TimelineController::saveTimelineSelection,
            Qt::UniqueConnection);
    getCurrentTimeline()->controller()->clipActions = m_commands.categoryActions(QStringLiteral("timelineselection"));
    connect(getCurrentTimeline()->controller(), &TimelineController::durationChanged, pCore->projectManager(), &ProjectManager::adjustProjectDuration);
    connect(pCore.get(), &Core::processDragEnd, getCurrentTimeline(), &TimelineWidget::endDrag);
    pCore->monitorManager()->activateMonitor(Wunjo::ProjectMonitor);

    WunjoDoc *project = pCore->currentDoc();
    setTimelineZoom(project->zoom(uuid).x());
    pCore->monitorManager()->projectMonitor()->adjustRulerSize(getCurrentTimeline()->model()->duration() - 1, project->getFilteredGuideModel(uuid));
    pCore->monitorManager()->projectMonitor()->loadZone(getCurrentTimeline()->controller()->zoneIn(), getCurrentTimeline()->controller()->zoneOut());

    connect(project, &WunjoDoc::docModified, this, &MainWindow::slotUpdateDocumentState);
    slotUpdateDocumentState(project->isModified());

    // Timeline preview
    QAction *previewRender = actionCollection()->action(QStringLiteral("prerender_timeline_zone"));
    if (previewRender) {
        previewRender->setEnabled(true);
    }
    QAction *disablePreview = actionCollection()->action(QStringLiteral("disable_preview"));
    if (getCurrentTimeline()->model()->hasTimelinePreview()) {
        disablePreview->setEnabled(true);
    } else {
        disablePreview->setEnabled(false);
    }
    disablePreview->blockSignals(true);
    disablePreview->setChecked(false);
    disablePreview->blockSignals(false);

    // update track compositing
    bool compositing = project->getSequenceProperty(uuid, QStringLiteral("compositing"), QStringLiteral("1")).toInt() > 0;
    Q_EMIT project->updateCompositionMode(compositing);

    // Ensure the active timeline has an opaque black background for compositing
    getCurrentTimeline()->model()->makeTransparentBg(false);
    // Initialize audio mixer
    getCurrentTimeline()->model()->rebuildMixer();

    // Audio record actions
    connect(pCore.get(), &Core::recordAudio, getCurrentTimeline()->controller(), &TimelineController::switchRecording, Qt::DirectConnection);

    // switch to active subtitle model
    pCore->subtitleWidget()->setModel(getCurrentTimeline()->model()->getSubtitleModel());
    bool hasSubtitleModel = getCurrentTimeline()->hasSubtitles();
    Q_EMIT getCurrentTimeline()->controller()->subtitlesLockedChanged();
    Q_EMIT getCurrentTimeline()->controller()->subtitlesDisabledChanged();
    bool showSubs = project->getSequenceProperty(uuid, QStringLiteral("hidesubtitle")).toInt() == 0;
    WunjoSettings::setShowSubtitles(showSubs && hasSubtitleModel);
    getCurrentTimeline()->connectSubtitleModel(hasSubtitleModel);
    m_buttonSubtitleEditTool->setChecked(showSubs && hasSubtitleModel);
    pCore->projectManager()->updateSequenceOffset(uuid);
    if (hasSubtitleModel) {
        // Restore style
        getCurrentTimeline()->model()->getSubtitleModel()->loadProperties({});
        slotShowSubtitles(showSubs);
    }
    // Display timeline guides in the guides list
    pCore->guidesList()->setModel(project->getGuideModel(uuid), project->getFilteredGuideModel(uuid));
    if (m_renderWidget) {
        slotCheckRenderStatus();
        m_renderWidget->setGuides(project->getGuideModel(uuid));
        m_renderWidget->showRenderDuration();
    }
}

void MainWindow::disconnectTimeline(TimelineWidget *timeline, bool onClose)
{
    m_projectMonitor->refreshMonitorTimer.stop();
    // Save current tab timeline position
    if (pCore->currentDoc()) {
        // pCore->currentDoc()->position = pCore->getTimelinePosition();
        //  disconnect(pCore->currentDoc(), &WunjoDoc::docModified, this, &MainWindow::slotUpdateDocumentState);
    }
    if (!onClose) {
        // Ensure the active timeline has an transparent black background for embedded compositing
        timeline->model()->makeTransparentBg(true);
        if (!pCore->currentDoc()->loading) {
            // Update audio thumb if necessary
            const QUuid uuid = timeline->getUuid();
            const QString binId = pCore->projectItemModel()->getSequenceId(uuid);
            getBin()->rebuildAudioThumb(binId);
        }
    }
    disconnect(timeline->controller(), &TimelineController::durationChanged, pCore->projectManager(), &ProjectManager::adjustProjectDuration);
    disconnect(m_projectMonitor, &Monitor::multitrackView, timeline->controller(), &TimelineController::slotMultitrackView);
    disconnect(m_projectMonitor, &Monitor::activateTrack, timeline->controller(), &TimelineController::activateTrackAndSelect);
    disconnect(pCore->library(), &LibraryWidget::saveTimelineSelection, timeline->controller(), &TimelineController::saveTimelineSelection);
    timeline->controller()->clipActions = QList<QAction *>();
    disconnect(pCore.get(), &Core::processDragEnd, timeline, &TimelineWidget::endDrag);
    pCore->monitorManager()->projectMonitor()->setProducer(QUuid(), nullptr, -2);
    // Audio record actions
    disconnect(pCore.get(), &Core::recordAudio, timeline->controller(), &TimelineController::switchRecording);
}

// Static
QProcessEnvironment MainWindow::getCleanEnvironement()
{
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    qDebug() << "::: GOT ENV: " << env.value("LD_LIBRARY_PATH") << ", PATH: " << env.value("PATH") << "\n\nXDG:\n" << env.value("XDG_DATA_DIRS");
    QStringList libPath = env.value(QStringLiteral("LD_LIBRARY_PATH")).split(QLatin1Char(':'), Qt::SkipEmptyParts);
    QStringList updatedLDPath;
    for (auto &s : libPath) {
        if (!s.startsWith(QStringLiteral("/tmp/.mount_"))) {
            updatedLDPath << s;
        }
    }
    if (updatedLDPath.isEmpty()) {
        env.remove(QStringLiteral("LD_LIBRARY_PATH"));
    } else {
        env.insert(QStringLiteral("LD_LIBRARY_PATH"), updatedLDPath.join(QLatin1Char(':')));
    }
    // Path
    libPath = env.value(QStringLiteral("PATH")).split(QLatin1Char(':'), Qt::SkipEmptyParts);
    updatedLDPath.clear();
    for (auto &s : libPath) {
        if (!s.startsWith(QStringLiteral("/tmp/.mount_"))) {
            updatedLDPath << s;
        }
    }
    if (updatedLDPath.isEmpty()) {
        env.remove(QStringLiteral("PATH"));
    } else {
        env.insert(QStringLiteral("PATH"), updatedLDPath.join(QLatin1Char(':')));
    }
    // XDG
    libPath = env.value(QStringLiteral("XDG_DATA_DIRS")).split(QLatin1Char(':'), Qt::SkipEmptyParts);
    updatedLDPath.clear();
    for (auto &s : libPath) {
        if (!s.startsWith(QStringLiteral("/tmp/.mount_"))) {
            updatedLDPath << s;
        }
    }
    if (updatedLDPath.isEmpty()) {
        env.remove(QStringLiteral("XDG_DATA_DIRS"));
    } else {
        env.insert(QStringLiteral("XDG_DATA_DIRS"), updatedLDPath.join(QLatin1Char(':')));
    }
    env.remove(QStringLiteral("QT_QPA_PLATFORM"));
    return env;
}

void MainWindow::appHelpActivated()
{
    // Don't use default help, show our website
    // QDesktopServices::openUrl(QUrl(QStringLiteral("help:wunjo")));
    const QString helpUrl = QStringLiteral("https://docs.wunjo.online/make/");
    if (pCore->packageType() == LinuxPackageType::AppImage) {
        qDebug() << "::::: LAUNCHING APPIMAGE BROWSER.........";
        QProcessEnvironment env = getCleanEnvironement();
        QProcess process;
        process.setProcessEnvironment(env);
        QString openPath = QStandardPaths::findExecutable(QStringLiteral("xdg-open"));
        qDebug() << "------------\nFOUND OPEN PATH: " << openPath;
        process.setProgram(openPath.isEmpty() ? QStringLiteral("xdg-open") : openPath);
        process.setArguments({helpUrl});
        process.startDetached();
    } else {
        QDesktopServices::openUrl(QUrl(helpUrl));
    }
}

void MainWindow::slotCreateSequenceFromSelection()
{
    pCore->projectManager()->slotCreateSequenceFromSelection();
}

void MainWindow::slotCopyAndCreateSequenceFromSelection()
{
    pCore->projectManager()->slotCopyAndCreateSequenceFromSelection();
}

ObjectId MainWindow::effectStackOwner()
{
    return m_assetPanel->effectStackOwner();
}

bool MainWindow::effectIsMasterOnly(const QString &assetId) const
{
    if (m_effectList2) {
        return m_effectList2->isMasterOnly(assetId);
    }
    return false;
}

void MainWindow::reloadAssetPanel()
{
    ObjectId owner = m_assetPanel->effectStackOwner();
    if (owner.type == WunjoObjectType::NoItem) {
        return;
    }
    m_assetPanel->clearAssetPanel(-1);
    pCore->showEffectStackFromId(owner);
}

bool MainWindow::hasRunningTask() const
{
    return m_assetPanel->hasRunningTask();
}

bool MainWindow::hasRunningRenderTask() const
{
    if (m_renderWidget) {
        return m_renderWidget->isRendering();
    }
    return false;
}

KIO::filesize_t MainWindow::fetchFolderSize(const QString path)
{
    // KIO::DirectorySizeJob doesn't work on Windows, so use Qt only
    KIO::filesize_t totalSize = 0;
    const auto flags = QDirListing::IteratorFlag::FilesOnly | QDirListing::IteratorFlag::Recursive;
    for (const auto &dirEntry : QDirListing(path, flags)) {
        totalSize += dirEntry.size();
    }
    return totalSize;
}

#ifdef DEBUG_MAINW
#undef DEBUG_MAINW
#endif

void MainWindow::slotCreateRangeMarkerFromZone()
{
    if (!getCurrentTimeline() || !pCore->currentDoc()) {
        return;
    }

    if (pCore->monitorManager()->clipMonitor()->isActive()) {
        pCore->monitorManager()->clipMonitor()->slotCreateRangeMarkerFromZone();
    } else {
        pCore->monitorManager()->projectMonitor()->slotCreateRangeMarkerFromZone();
    }
}

void MainWindow::slotCreateRangeMarkerFromZoneQuick()
{
    if (!getCurrentTimeline() || !pCore->currentDoc()) {
        return;
    }

    if (pCore->monitorManager()->clipMonitor()->isActive()) {
        pCore->monitorManager()->clipMonitor()->slotCreateRangeMarkerFromZoneQuick();
    } else {
        pCore->monitorManager()->projectMonitor()->slotCreateRangeMarkerFromZoneQuick();
    }
}

void MainWindow::slotEditToolbars()
{
    auto *settings = new CommandSettings(m_layout);
    settings->open(editorWindow(), false);
}
