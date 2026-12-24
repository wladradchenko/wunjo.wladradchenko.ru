/*
SPDX-FileCopyrightText: 2012 Till Theato <root@ttill.de>
SPDX-FileCopyrightText: 2014 Jean-Baptiste Mardelle <jb@kdenlive.org>
This file is part of Wunjo. See www.wunjo.online.

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "layouts/editorcommands.h"
#include "widgets/quickmenu.h"
#include "bin.h"
#include <QItemSelectionModel>
#include "dialogs/userprompt.h"
#include "bin/sequenceclip.h"
#include "bincommands.h"
#include "clipcreator.hpp"
#include "core.h"
#include "dialogs/clipcreationdialog.h"
#include "project/dialogs/clipjobsettings.h"
#include "dialogs/settings/wunjosettingsdialog.h"
#include "dialogs/textbasededit.h"
#include "doc/documentchecker.h"
#include "doc/docundostack.hpp"
#include "doc/wunjodoc.h"
#include "doc/kthumb.h"
#include "effects/effectstack/model/abstracteffectitem.hpp"
#include "effects/effectstack/model/effectitemmodel.hpp"
#include "effects/effectstack/model/effectstackmodel.hpp"
#include "filefilter.h"
#include "glaxnimatelauncher.h"
#include "motion/motionworkspace.h"
#include "scene3d/sceneworkspace.h"
#include "jobs/abstracttask.h"
#include "jobs/audiolevels/audiolevelstask.h"
#include "jobs/cachetask.h"
#include "jobs/cliploadtask.h"
#include "jobs/taskmanager.h"
#include "jobs/transcodetask.h"
#include "wunjo_debug.h"
#include "wunjosettings.h"
#include "macros.hpp"
#include "mainwindow.h"
#include "mediabrowser.h"
#include "mltcontroller/clipcontroller.h"
#include "mltcontroller/clippropertiescontroller.h"
#include "model/markerlistmodel.hpp"
#include "monitor/monitor.h"
#include "monitor/monitormanager.h"
#include "playlistclip.h"
#include "playlistsubclip.h"
#include "profiles/profilemodel.hpp"
#include "project/dialogs/guideslist.h"
#include "project/dialogs/transcodechoice.h"
#include "project/dialogs/slideshowdialog.h"
#include "project/invaliddialog.h"
#include "project/projectmanager.h"
#include "projectclip.h"
#include "projectfolder.h"
#include "projectitemmodel.h"
#include "projectbincontrols.h"
#include "projectbinview.h"
#include "projectsortproxymodel.h"
#include "projectsubclip.h"
#include "tagwidget.hpp"
#include "timeline2/model/timelineitemmodel.hpp"
#include "titler/titleeditor.h"
#include <QPainter>
#include "undohelper.hpp"
#include "utils/thumbnailcache.hpp"
#include "xml/xml.hpp"

#include <KColorScheme>
#include <KIO/ApplicationLauncherJob>
#include <KIO/FileCopyJob>
#include <KIO/OpenFileManagerWindowJob>
#include <KIconTheme>
#include <KService>

#include <QCryptographicHash>
#include <QBuffer>
#include "project/dialogs/clipjobdialog.h"
#include "project/dialogs/projectdialog.h"
#include <QDrag>
#include <QFile>
#include "project/dialogs/filepicker.h"
#include "widgets/menumodel.h"
#include "widgets/kdemenus.h"
#include <QMimeData>
#include <QQmlComponent>
#include "widgets/panelpointerfilter.h"
#include <QQuickItem>
#include <QShortcut>
#include <QQuickWindow>
#include "widgets/quickpanel.h"
#include <QUndoCommand>
#include <QUrl>
#include <QtConcurrent/QtConcurrentRun>

#include <memory>
#include <optional>
#include <utility>

Bin::Bin(std::shared_ptr<ProjectItemModel> model, QObject *parent, bool isMainBin, BinViewType type)
    : ProjectBinPanel(EditorWorkspace::panelParent(parent))
    , isLoading(false)
    , shouldCheckProfile(false)
    , m_isMainBin(isMainBin)
    , m_itemModel(model)
    , m_doc(nullptr)
    , m_extractAudioAction(nullptr)
    , m_transcodeAction(nullptr)
    , m_clipsActionsMenu(nullptr)
    , m_inTimelineAction(nullptr)
    , m_listType(type == BinUnknownView ? BinViewType(WunjoSettings::binMode()) : type)
    , m_baseIconSize(160, 90)
    , m_propertiesDock(nullptr)
    , m_propertiesPanel(nullptr)
    , m_blankThumb()
    , m_filterTagGroup(this)
    , m_filterRateGroup(this)
    , m_filterUsageGroup(this)
    , m_filterTypeGroup(this)
    , m_invalidClipDialog(nullptr)
    , m_gainedFocus(false)
    , m_audioDuration(0)
    , m_processedAudio(0)
{
    new PanelPointerFilter(m_viewport, [this](QEvent *event) {
        return handlePanelEvent(event);
    });
    connect(rootObject(), SIGNAL(noticeDismissed()), this, SLOT(slotResetInfoMessage()));
    connect(m_tagsWidget, &TagWidget::switchTag, this, &Bin::switchTag);
    connect(m_tagsWidget, &TagWidget::updateProjectTags, this, &Bin::updateTags);
    QAction *findAction = KStandardAction::find(this, SLOT(focusSearch()), this);
    auto *find = new QShortcut(QKeySequence::Find, rootObject());
    find->setContext(Qt::WidgetWithChildrenShortcut);
    connect(find, &QShortcut::activated, findAction, &QAction::trigger);
    findAction->setShortcutContext(Qt::WidgetWithChildrenShortcut);
    connect(this, &Bin::refreshPanel, this, &Bin::doRefreshPanel);

    m_zoom = WunjoSettings::bin_zoom();

    // View type
    m_listTypeAction = new KSelectAction(QIcon::fromTheme(QStringLiteral("view-list-tree")), i18n("View Mode"), this);
    QAction *treeViewAction = m_listTypeAction->addAction(QIcon::fromTheme(QStringLiteral("view-list-tree")), i18n("Tree View"));
    treeViewAction->setData(BinTreeView);
    if (m_listType == treeViewAction->data().toInt()) {
        m_listTypeAction->setCurrentAction(treeViewAction);
    }
    QAction *iconViewAction = m_listTypeAction->addAction(QIcon::fromTheme(QStringLiteral("view-list-icons")), i18n("Icon View"));
    iconViewAction->setData(BinIconView);
    if (m_listType == iconViewAction->data().toInt()) {
        m_listTypeAction->setCurrentAction(iconViewAction);
    }
    // A secondary bin owns local view actions. Registering them globally would
    // replace the main bin's actions and lose their shortcuts on close.
    auto *commands = pCore->commands().actionCollection();
    if (m_isMainBin) {
        commands->addAction(QStringLiteral("bin_view_mode"), m_listTypeAction);
        commands->setShortcutsConfigurable(m_listTypeAction, false);
        commands->addAction(QStringLiteral("bin_view_mode_tree"), treeViewAction);
        commands->addAction(QStringLiteral("bin_view_mode_icon"), iconViewAction);
        auto *profileAction = new QAction(i18n("Adjust Profile to Current Clip"), this);
        connect(profileAction, &QAction::triggered, this, &Bin::adjustProjectProfileToItem);
        commands->addAction(QStringLiteral("project_adjust_profile"), profileAction);
    }

    // Sort menu
    m_sortDescend = new QAction(i18n("Descending"), this);
    m_sortDescend->setCheckable(true);
    m_sortDescend->setChecked(WunjoSettings::binSorting() > 99);
    connect(m_sortDescend, &QAction::triggered, this, [&]() {
        if (m_sortGroup->checkedAction()) {
            int actionData = m_sortGroup->checkedAction()->data().toInt();
            if ((m_itemView != nullptr) && m_listType == BinTreeView) {
                auto *view = m_itemView;
                view->header()->setSort(actionData, m_sortDescend->isChecked() ? Qt::DescendingOrder : Qt::AscendingOrder);
            } else {
                m_proxyModel->sort(actionData, m_sortDescend->isChecked() ? Qt::DescendingOrder : Qt::AscendingOrder);
            }
            WunjoSettings::setBinSorting(actionData + (m_sortDescend->isChecked() ? 100 : 0));
        }
    });

    auto *sortAction = new MenuModel(i18n("Sort By"), this);
    int binSort = WunjoSettings::binSorting() % 100;
    m_sortGroup = new QActionGroup(sortAction);
    QAction *sortByName = new QAction(i18n("Name"), m_sortGroup);
    sortByName->setCheckable(true);
    sortByName->setData(0);
    sortByName->setChecked(binSort == 0);
    QAction *sortByDate = new QAction(i18n("Date"), m_sortGroup);
    sortByDate->setCheckable(true);
    sortByDate->setData(1);
    sortByDate->setChecked(binSort == 1);
    QAction *sortByDesc = new QAction(i18n("Description"), m_sortGroup);
    sortByDesc->setCheckable(true);
    sortByDesc->setData(2);
    sortByDesc->setChecked(binSort == 2);
    QAction *sortByType = new QAction(i18n("Type"), m_sortGroup);
    sortByType->setCheckable(true);
    sortByType->setData(3);
    sortByType->setChecked(binSort == 3);
    QAction *sortByDuration = new QAction(i18n("Duration"), m_sortGroup);
    sortByDuration->setCheckable(true);
    sortByDuration->setData(5);
    sortByDuration->setChecked(binSort == 5);
    QAction *sortByInsert = new QAction(i18n("Insert Order"), m_sortGroup);
    sortByInsert->setCheckable(true);
    sortByInsert->setData(6);
    sortByInsert->setChecked(binSort == 6);
    QAction *sortByRating = new QAction(i18n("Rating"), m_sortGroup);
    sortByRating->setCheckable(true);
    sortByRating->setData(7);
    sortByRating->setChecked(binSort == 7);
    sortAction->addAction(sortByName);
    sortAction->addAction(sortByDate);
    sortAction->addAction(sortByDuration);
    sortAction->addAction(sortByRating);
    sortAction->addAction(sortByType);
    sortAction->addAction(sortByInsert);
    sortAction->addAction(sortByDesc);
    sortAction->addSeparator();
    sortAction->addAction(m_sortDescend);
    connect(m_sortGroup, &QActionGroup::triggered, this, [&](QAction *ac) {
        int actionData = ac->data().toInt();
        if ((m_itemView != nullptr) && m_listType == BinTreeView) {
            auto *view = m_itemView;
            view->header()->setSort(actionData, m_sortDescend->isChecked() ? Qt::DescendingOrder : Qt::AscendingOrder);
        } else {
            m_proxyModel->sort(actionData, m_sortDescend->isChecked() ? Qt::DescendingOrder : Qt::AscendingOrder);
        }
        WunjoSettings::setBinSorting(actionData + (m_sortDescend->isChecked() ? 100 : 0));
    });

    auto *disableEffects = commands->action(QStringLiteral("disable_bin_effects"));
    if (m_isMainBin || !disableEffects) {
        disableEffects = new QAction(QIcon::fromTheme(QStringLiteral("tools-wizard")), i18n("Disable Bin Effects"), this);
        disableEffects->setData(QStringLiteral("disable_bin_effects"));
        disableEffects->setCheckable(true);
        connect(disableEffects, &QAction::triggered, this, [this](bool disable) { setBinEffectsEnabled(!disable); });
        commands->addAction(QStringLiteral("disable_bin_effects"), disableEffects);
    }

    QAction *hoverPreview = new QAction(i18n("Show Video Preview in Thumbnails"), this);
    hoverPreview->setCheckable(true);
    hoverPreview->setChecked(WunjoSettings::hoverPreview());
    connect(hoverPreview, &QAction::triggered, [](bool checked) { WunjoSettings::setHoverPreview(checked); });

    m_listTypeAction->setToolBarMode(KSelectAction::MenuMode);
    connect(m_listTypeAction, &KSelectAction::actionTriggered, this, &Bin::slotInitView);

    // Settings menu
    auto *settingsMenu = new MenuModel(i18n("Options"), this);
    auto *settingsAction = settingsMenu->menuAction();
    settingsAction->setIcon(QIcon::fromTheme(QStringLiteral("application-menu")));
    settingsAction->setWhatsThis(xi18nc("@info:whatsthis", "Opens a menu to configure the project bin (e.g. view mode, sort, show rating)."));
    new QuickMenu(settingsMenu, [this](QQuickItem *slot) {
        auto *zoom = new QuickPanel(Core::sharedQmlEngine(), slot);
        zoom->setInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(this)}});
        zoom->loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("BinZoom"));
    });
    settingsMenu->addMenu(KdeMenus::forAction(m_listTypeAction));
    settingsMenu->addMenu(sortAction);

    // Column show / hide actions
    m_showDate = new QAction(i18n("Show Date"), this);
    m_showDate->setCheckable(true);
    m_showDate->setData(1);
    connect(m_showDate, &QAction::triggered, this, &Bin::slotShowColumn);
    m_showDesc = new QAction(i18n("Show Description"), this);
    m_showDesc->setCheckable(true);
    m_showDesc->setData(2);
    connect(m_showDesc, &QAction::triggered, this, &Bin::slotShowColumn);
    m_showRating = new QAction(i18n("Show Rating"), this);
    m_showRating->setCheckable(true);
    m_showRating->setData(7);
    connect(m_showRating, &QAction::triggered, this, &Bin::slotShowColumn);

    settingsMenu->addAction(m_showDate);
    settingsMenu->addAction(m_showDesc);
    settingsMenu->addAction(m_showRating);
    settingsMenu->addAction(disableEffects);
    settingsMenu->addAction(hoverPreview);
    settingsMenu->addSeparator();
    m_openInBin = addBinAction(QStringLiteral("add_bin"), i18n("Open Current Folder In New Bin"), QIcon::fromTheme(QStringLiteral("document-open")));
    connect(m_openInBin, &QAction::triggered, this, &Bin::slotOpenNewBin);
    settingsMenu->addAction(m_openInBin);

    // Show tags panel
    m_tagAction = new QAction(QIcon::fromTheme(QStringLiteral("tag")), i18n("Tags Panel"), this);
    m_tagAction->setCheckable(true);
    connect(m_tagAction, &QAction::toggled, this, [this](bool visible) { rootObject()->setProperty("tagsVisible", visible); });

    // Filter menu
    m_filterTagGroup.setExclusive(false);
    m_filterRateGroup.setExclusive(false);
    m_filterUsageGroup.setExclusive(true);
    m_filterTypeGroup.setExclusive(false);
    m_filterMenu = new MenuModel(i18n("Filter"), this);
    m_filterAction = new QAction(QIcon::fromTheme(QStringLiteral("view-filter")), i18n("Filter"), this);
    m_filterAction->setCheckable(true);
    connect(m_filterAction, &QAction::triggered, this, [this](bool toggle) {
        if (!toggle) {
            m_proxyModel->slotClearSearchFilters();
            return;
        }
        slotApplyFilters(true);
    });

    connect(m_filterMenu, &MenuModel::triggered, this, [this](QAction *action) {
        if (action->data().toString().isEmpty()) {
            // Clear filters action
            QSignalBlocker bk(m_filterMenu);
            QList<QAction *> list = m_filterMenu->actions();
            list << m_filterTypeGroup.actions();
            for (QAction *ac : std::as_const(list)) {
                ac->setChecked(false);
            }
            m_filterUsageGroup.actions().constFirst()->setChecked(true);
            m_proxyModel->slotClearSearchFilters();
            m_filterAction->setChecked(false);
            return;
        }
        slotApplyFilters(false);
    });

    m_tagAction->setCheckable(true);

    QAction *close = nullptr;
    if (!m_isMainBin) {
        // Add close action
        close = new QAction(QIcon::fromTheme(QStringLiteral("dialog-close")), i18n("Close Current Bin"), this);
        connect(close, &QAction::triggered, this, &Bin::requestBinClose);
        settingsMenu->addAction(close);
    } else {
        m_jobsAction = new QAction(this);
        m_jobsAction->setVisible(false);
        m_jobsMenu = new MenuModel(this);
        connect(&pCore->taskManager, &TaskManager::jobCount, this, &Bin::updateJobCount);
        m_cancelJobs = new QAction(i18n("Cancel All Jobs"), this);
        m_cancelJobs->setCheckable(false);
        m_discardCurrentClipJobs = new QAction(i18n("Cancel Current Clip Jobs"), this);
        m_discardCurrentClipJobs->setCheckable(false);
        m_discardPendingJobs = new QAction(i18n("Cancel Pending Jobs"), this);
        m_discardPendingJobs->setCheckable(false);
        m_jobsMenu->addAction(m_cancelJobs);
        m_jobsMenu->addAction(m_discardCurrentClipJobs);
        m_jobsMenu->addAction(m_discardPendingJobs);

        connect(m_discardCurrentClipJobs, &QAction::triggered, this, [&]() {
            const QString currentId = pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId();
            if (!currentId.isEmpty()) {
                pCore->taskManager.discardJobs(ObjectId(WunjoObjectType::BinClip, currentId.toInt(), QUuid()), AbstractTask::NOJOBTYPE, true);
            }
        });
        connect(m_cancelJobs, &QAction::triggered, [&]() { pCore->taskManager.slotCancelJobs(); });
        connect(m_discardPendingJobs, &QAction::triggered, [&]() {
            // TODO: implement pending only deletion
            pCore->taskManager.slotCancelJobs();
        });
        connect(this, &Bin::requestUpdateSequences, [this](QMap<QUuid, std::pair<int, int>> sequences) {
            QMapIterator<QUuid, std::pair<int, int>> s(sequences);
            while (s.hasNext()) {
                s.next();
                updateSequenceClip(s.key(), s.value(), -1, true);
            }
        });
    }
    m_headerInfo = QByteArray::fromBase64(WunjoSettings::treeviewheaders().toLatin1());
    if (m_isMainBin) {
        m_propertiesPanel = new QuickPanel(Core::sharedQmlEngine(), EditorWorkspace::panelParent(parent));
        m_propertiesPanel->loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("ClipPropertiesHost"));
    }
    replaceView(false);
    m_messageTimer.setSingleShot(true);
    m_messageTimer.setInterval(3000);
    connect(&m_messageTimer, &QTimer::timeout, this, &Bin::slotResetInfoMessage);
    connect(this, &Bin::requesteInvalidRemoval, this, &Bin::slotQueryRemoval);
    connect(m_itemModel.get(), &QAbstractItemModel::rowsInserted, this, &Bin::updateClipsCount);
    connect(m_itemModel.get(), &QAbstractItemModel::rowsRemoved, this, &Bin::updateClipsCount);
    connect(this, &Bin::displayBinMessage, this, &Bin::doDisplaySimpleMessage);
    wheelAccumulatedDelta = 0;
    setupMenu();

    m_controls->addControl(m_addClip, m_addClipMenu, ProjectBinControls::SplitMenu);
    m_controls->addControl(m_upAction);
    m_controls->addControl(m_createFolderAction);
    m_controls->addControl(m_deleteAction);
    m_controls->addControl(m_tagAction);
    m_controls->addControl(settingsAction, settingsMenu, ProjectBinControls::Menu);
    m_controls->addControl(m_filterAction, m_filterMenu, ProjectBinControls::SplitMenu);
    if (close) {
        m_controls->addControl(close);
    }
    if (m_jobsAction) {
        m_controls->addControl(m_jobsAction, m_jobsMenu, ProjectBinControls::Menu);
    }
}

void Bin::clearProperties()
{
    delete m_properties.data();
}

Bin::~Bin()
{
    unload();
    if (m_isMainBin) {
        disconnect(&pCore->taskManager, &TaskManager::jobCount, this, &Bin::updateJobCount);
        pCore->taskManager.slotCancelJobs(true);
        blockSignals(true);
        if (m_proxyModel) {
            m_proxyModel->selectionModel()->blockSignals(true);
        }
        m_propertiesPanel = nullptr;
        abortOperations();
        m_itemModel->clean(true);
    } else {
        blockSignals(true);
        if (m_proxyModel) {
            m_proxyModel->selectionModel()->blockSignals(true);
        }
    }
}

EditorDock *Bin::clipPropertiesDock()
{
    return m_propertiesDock;
}

void Bin::abortOperations()
{
    slotResetInfoMessage();
    blockSignals(true);
    if (m_propertiesPanel) {
        clearProperties();
    }
    delete m_itemView;
    m_itemView = nullptr;
    blockSignals(false);
}

bool Bin::handlePanelEvent(QEvent *event)
{
    if (!m_itemView || !m_itemView->rootObject() || !m_viewport->isVisible()) {
        return false;
    }
    if (event->type() == QEvent::ContextMenu) {
        auto *menu = static_cast<QContextMenuEvent *>(event);
        if (!m_viewport->contains(m_viewport->mapFromGlobal(menu->globalPos()))) {
            return false;
        }
        contextMenuEvent(menu);
        return true;
    }
    if (event->isPointerEvent()) {
        auto *pointer = static_cast<QPointerEvent *>(event);
        if (pointer->pointCount() && !m_viewport->contains(m_viewport->mapFromScene(pointer->point(0).position()))) {
            if (event->type() == QEvent::MouseButtonRelease) {
                m_itemView->forwardEvent(event);
            } else if (event->type() == QEvent::MouseMove) {
                QEvent leave(QEvent::Leave);
                m_itemView->forwardEvent(&leave);
            }
            return false;
        }
    }
    return processViewEvent(event) || m_itemView->forwardEvent(event);
}

bool Bin::processViewEvent(QEvent *event)
{
    if (m_itemView && m_itemView->isEditing()) {
        return false;
    }
    if (m_itemView && (event->type() == QEvent::MouseButtonRelease || event->type() == QEvent::MouseButtonDblClick)) {
        const auto *mouse = static_cast<QMouseEvent *>(event);
        if (!m_itemView->inViewport(m_viewport->mapFromScene(mouse->position()).toPoint())) {
            return false;
        }
    }
    if (event->type() == QEvent::MouseButtonRelease) {
        if (m_gainedFocus) {
            auto *mouseEvent = static_cast<QMouseEvent *>(event);
            if (m_itemView) {
                QModelIndex idx = m_itemView->indexAt(m_viewport->mapFromScene(mouseEvent->position()).toPoint());
                m_gainedFocus = false;
                if (idx.isValid() && m_proxyModel) {
                    std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(idx));
                    if (item->itemType() == AbstractProjectItem::ClipItem) {
                        auto clip = std::static_pointer_cast<ProjectClip>(item);
                        if (clip && clip->statusReady()) {
                            editMasterEffect(item);
                        }
                    } else if (item->itemType() == AbstractProjectItem::SubClipItem) {
                        auto clip = std::static_pointer_cast<ProjectSubClip>(item)->getMasterClip();
                        if (clip && clip->statusReady()) {
                            editMasterEffect(item);
                        }
                    }
                } else {
                    editMasterEffect(nullptr);
                }
            }
            // make sure we discard the focus indicator
            m_gainedFocus = false;
        }
        return false;
    }
    if (event->type() == QEvent::MouseButtonDblClick) {
        auto *mouseEvent = static_cast<QMouseEvent *>(event);
        if (m_itemView) {
            QModelIndex idx = m_itemView->indexAt(m_viewport->mapFromScene(mouseEvent->position()).toPoint());
            if (!idx.isValid()) {
                const auto scene = m_itemView->motionAt(m_viewport->mapFromScene(mouseEvent->position()).toPoint());
                if (!scene.isEmpty()) {
                    MotionWorkspace::current()->show(scene);
                } else {
                    slotAddClip();
                }
            } else {
                slotItemDoubleClicked(idx, m_viewport->mapFromScene(mouseEvent->position()).toPoint(), mouseEvent->modifiers());
            }
        } else {
            qCDebug(WUNJO_LOG) << " +++++++ NO VIEW-------!!";
        }
        return true;
    }
    if (event->type() == QEvent::Wheel) {
        auto *e = static_cast<QWheelEvent *>(event);
        if ((e != nullptr) && e->modifiers() == Qt::ControlModifier) {
            wheelAccumulatedDelta += e->angleDelta().y();
            if (abs(wheelAccumulatedDelta) >= QWheelEvent::DefaultDeltasPerStep) {
                slotZoomView(wheelAccumulatedDelta > 0);
            }
            // Q_EMIT zoomView(e->delta() > 0);
            return true;
        }
    }
    return false;
}

void Bin::refreshIcons()
{
    for (auto *menu : {m_filterMenu, m_jobsMenu, m_menu, m_folderContextMenu, m_clipsActionsMenu}) {
        if (menu && !menu->menuAction()->icon().name().isEmpty()) {
            menu->menuAction()->setIcon(QIcon::fromTheme(menu->menuAction()->icon().name()));
        }
    }
}

void Bin::slotSaveHeaders()
{
    if ((m_itemView != nullptr) && m_listType == BinTreeView) {
        // save current treeview state (column width)
        auto *view = m_itemView;
        m_headerInfo = view->header()->save();
        WunjoSettings::setTreeviewheaders(m_headerInfo.toBase64());
    }
}

void Bin::updateSortingAction(int ix)
{
    if (ix == WunjoSettings::binSorting()) {
        return;
    }
    int index = ix % 100;
    const QList<QAction *> acts = m_sortGroup->actions();
    for (QAction *ac : acts) {
        if (ac->data().toInt() == index) {
            ac->setChecked(true);
            ac->trigger();
        }
    }
    if ((ix > 99) != m_sortDescend->isChecked()) {
        m_sortDescend->trigger();
    }
}

void Bin::slotZoomView(bool zoomIn)
{
    wheelAccumulatedDelta = 0;
    if (m_itemModel->rowCount() == 0) {
        // Don't zoom on empty bin
        return;
    }
    int progress = (zoomIn) ? 1 : -1;
    slotSetIconSize(m_zoom + progress);
}

void Bin::slotAddClip(bool directory)
{
    // Check if we are in a folder
    const QString parentFolder = getCurrentFolder();
    ClipCreationDialog::createClipsCommand(m_doc, parentFolder, m_itemModel, directory, m_readyCallBack);
    m_readyCallBack = [](const QString &) {};
    m_suggestedDuration = -1;
    pCore->window()->raiseBin();
}

std::shared_ptr<ProjectClip> Bin::getFirstSelectedClip()
{
    const QModelIndexList indexes = m_proxyModel->selectionModel()->selectedIndexes();
    if (indexes.isEmpty()) {
        return std::shared_ptr<ProjectClip>();
    }
    for (const QModelIndex &ix : indexes) {
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
        if (item->itemType() == AbstractProjectItem::ClipItem) {
            auto clip = std::static_pointer_cast<ProjectClip>(item);
            if (clip) {
                return clip;
            }
        }
    }
    return nullptr;
}

void Bin::slotDeleteClip()
{
    const QModelIndexList indexes = m_proxyModel->selectionModel()->selectedIndexes();
    std::vector<std::shared_ptr<AbstractProjectItem>> items;
    bool included = false;
    bool usedFolder = false;
    QList<QUuid> sequences;
    auto checkInclusion = [](bool accum, std::shared_ptr<TreeItem> item) {
        return accum || std::static_pointer_cast<AbstractProjectItem>(item)->isIncludedInTimeline();
    };
    for (const QModelIndex &ix : indexes) {
        if (!ix.isValid() || ix.column() != 0) {
            continue;
        }
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
        if (!item) {
            qDebug() << "Suspicious: item not found when trying to delete";
            continue;
        }
        included = included || item->accumulate(false, checkInclusion);
        // Check if we are deleting non-empty folders:
        usedFolder = usedFolder || item->childCount() > 0;
        if (item->itemType() == AbstractProjectItem::FolderItem) {
            QList<std::shared_ptr<ProjectClip>> children = std::static_pointer_cast<ProjectFolder>(item)->childClips();
            for (auto &c : children) {
                if (c->clipType() == ClipType::Timeline) {
                    const QUuid uuid = c->getSequenceUuid();
                    sequences << uuid;
                }
            }

        } else if (item->itemType() == AbstractProjectItem::ClipItem) {
            auto c = std::static_pointer_cast<ProjectClip>(item);
            if (c->clipType() == ClipType::Timeline) {
                const QUuid uuid = c->getSequenceUuid();
                sequences << uuid;
            }
        }
        items.push_back(item);
    }
    if (!sequences.isEmpty()) {
        if (sequences.count() == m_itemModel->sequenceCount()) {
            Prompt::error(ownerWindow(), i18n("You cannot delete all sequences of a project"));
            return;
        }
        if (Prompt::confirm(ownerWindow(), i18n("Deleting sequences cannot be undone")) != Prompt::Primary) {
            return;
        }
        for (auto seq : std::as_const(sequences)) {
            pCore->projectManager()->closeTimeline(seq, true);
        }
    }
    if (included && (Prompt::confirm(ownerWindow(), i18n("This will delete all selected clips from the timeline")) != Prompt::Primary)) {
        return;
    }
    if (usedFolder && (Prompt::confirm(ownerWindow(), i18n("This will delete all folder content")) != Prompt::Primary)) {
        return;
    }
    if (!sequences.isEmpty()) {
        // Clear undostack as it contains references to deleted timeline models
        pCore->undoStack()->clear();
    }
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };
    // Ensure we don't delete a parent before a child
    // std::sort(items.begin(), items.end(), [](std::shared_ptr<AbstractProjectItem> a, std::shared_ptr<AbstractProjectItem>b) { return a->depth() > b->depth();
    // });
    QStringList notDeleted;
    if (items.size() > 1) {
        // If we delete more than 1 item, ensure we won't select an item to be deleted'
        m_proxyModel->selectionModel()->clearSelection();
    }
    for (const auto &item : items) {
        if (!m_itemModel->requestBinClipDeletion(item, undo, redo)) {
            notDeleted << item->name();
        }
    }
    if (!notDeleted.isEmpty()) {
        Prompt::errorList(ownerWindow(), i18n("Some items could not be deleted. Maybe there are instances on locked tracks?"), notDeleted);
    }
    pCore->pushUndo(undo, redo, i18n("Delete bin Clips"));
}

void Bin::slotReloadClip()
{
    qDebug() << "---------\nRELOADING CLIP\n----------------";
    const QModelIndexList indexes = m_proxyModel->selectionModel()->selectedIndexes();
    for (const QModelIndex &ix : indexes) {
        if (!ix.isValid() || ix.column() != 0) {
            continue;
        }
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
        std::shared_ptr<ProjectClip> currentItem = nullptr;
        if (item->itemType() == AbstractProjectItem::ClipItem) {
            currentItem = std::static_pointer_cast<ProjectClip>(item);
        } else if (item->itemType() == AbstractProjectItem::SubClipItem || item->itemType() == AbstractProjectItem::SubSequenceItem) {
            currentItem = std::static_pointer_cast<ProjectSubClip>(item)->getMasterClip();
        }
        if (currentItem) {
            openClipInMonitor(std::shared_ptr<ProjectClip>());
            if (currentItem->clipStatus() == FileStatus::StatusMissing || currentItem->clipStatus() == FileStatus::StatusProxyOnly) {
                // Don't attempt to reload missing clip
                // Check if source file is available
                const QString sourceUrl = currentItem->url();
                if (!QFile::exists(sourceUrl)) {
                    Q_EMIT displayBinMessage(i18n("Missing source clip"), KMessageWidget::Warning);
                    return;
                }
            }
            if (currentItem->clipType() == ClipType::Playlist) {
                // Check if a clip inside playlist is missing
                const QString path = currentItem->url();
                QFile f(path);
                QDomDocument doc;
                if (path.endsWith(QLatin1String(".mlt"))) {
                    // MLT Playlist
                    // TODO: check that file paths are correct
                } else if (!Xml::docContentFromFile(doc, path, false)) {
                    // Wunjo project file
                    DocumentChecker d(QUrl::fromLocalFile(path), doc);
                    if (!d.hasErrorInProject() && doc.documentElement().hasAttribute(QStringLiteral("modified"))) {
                        QString backupFile = path + QStringLiteral(".backup");
                        KIO::FileCopyJob *copyjob = KIO::file_copy(QUrl::fromLocalFile(path), QUrl::fromLocalFile(backupFile));
                        if (copyjob->exec()) {
                            if (!f.open(QIODevice::WriteOnly | QIODevice::Text)) {
                                Prompt::error(ownerWindow(), i18n("Unable to write to file %1", path));
                            } else {
                                QTextStream out(&f);
                                out << doc.toString();
                                f.close();
                                Prompt::information(
                                    ownerWindow(),
                                    i18n("Your project file was modified by Wunjo.\nTo make sure you do not lose data, a backup copy called %1 was created.",
                                         backupFile));
                            }
                        }
                    }
                } else {
                    Prompt::error(ownerWindow(), i18n("Unable to parse file %1", path));
                }
            }
            currentItem->reloadProducer(false, false, true);
        }
    }
}

bool Bin::replaceSingleClip(const QString clipId, const QString &newUrl)
{
    if (newUrl.isEmpty() || !QFile::exists(newUrl)) {
        Q_EMIT displayBinMessage(i18n("Cannot replace clip with invalid file %1", QFileInfo(newUrl).fileName()), KMessageWidget::Information);
        return false;
    }
    std::shared_ptr<ProjectClip> currentItem = getBinClip(clipId);
    if (currentItem) {
        QMap<QString, QString> sourceProps;
        QMap<QString, QString> newProps;
        sourceProps.insert(QStringLiteral("resource"), currentItem->url());
        sourceProps.insert(QStringLiteral("wunjo:originalurl"), currentItem->url());
        sourceProps.insert(QStringLiteral("wunjo:clipname"), currentItem->clipName());
        sourceProps.insert(QStringLiteral("wunjo:proxy"), currentItem->getProducerProperty(QStringLiteral("wunjo:proxy")));
        sourceProps.insert(QStringLiteral("_fullreload"), QStringLiteral("1"));
        newProps.insert(QStringLiteral("resource"), newUrl);
        newProps.insert(QStringLiteral("wunjo:originalurl"), newUrl);
        const QString scene = MotionWorkspace::sceneIdFromMedia(newUrl);
        const bool sameScene = !scene.isEmpty() && scene == MotionWorkspace::sceneIdFromMedia(currentItem->url());
        newProps.insert(QStringLiteral("wunjo:clipname"), sameScene ? currentItem->clipName() : QFileInfo(newUrl).fileName());
        newProps.insert(QStringLiteral("wunjo:proxy"), QStringLiteral("-"));
        newProps.insert(QStringLiteral("_fullreload"), QStringLiteral("1"));
        // Check if replacement clip is long enough
        if (currentItem->hasLimitedDuration() && currentItem->isIncludedInTimeline()) {
            // Clip is used in timeline, make sure length is similar
            std::unique_ptr<Mlt::Producer> replacementProd(new Mlt::Producer(pCore->getProjectProfile(), newUrl.toUtf8().constData()));
            int currentDuration = int(currentItem->frameDuration());
            if (replacementProd->is_valid()) {
                int replacementDuration = replacementProd->get_length();
                if (replacementDuration < currentDuration) {
                    if (Prompt::confirm(
                            ownerWindow(),
                            i18n("You are replacing a clip with a shorter one, this might cause issues in timeline.\nReplacement is %1 frames shorter.",
                                 (currentDuration - replacementDuration))) != Prompt::Primary) {
                        return false;
                    }
                    // Ensure all instances use a correct duration
                    currentItem->limitMaxDuration(replacementDuration - 1);
                }
            } else {
                Prompt::error(ownerWindow(), i18n("The selected file %1 is invalid.", newUrl));
                return false;
            }
        }
        slotEditClipCommand(currentItem->clipId(), sourceProps, newProps);
        return true;
    } else {
        Q_EMIT displayBinMessage(i18n("Cannot find original clip to be replaced"), KMessageWidget::Information);
    }
    return false;
}

void Bin::slotInsertAtTimecode()
{
    std::shared_ptr<ProjectClip> clip = getFirstSelectedClip();
    if (!clip) return;
    pCore->projectManager()->insertAtTimecode(clip->binId());
}

void Bin::slotReplaceClipInTimeline()
{
    // Check if we have 2 selected clips
    const QModelIndexList indexes = m_proxyModel->selectionModel()->selectedIndexes();
    QModelIndex activeIndex = m_proxyModel->selectionModel()->currentIndex();
    std::shared_ptr<AbstractProjectItem> selectedItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(activeIndex));
    std::shared_ptr<AbstractProjectItem> secondaryItem = nullptr;
    for (const QModelIndex &ix : indexes) {
        if (!ix.isValid() || ix.column() != 0 || ix == activeIndex) {
            continue;
        }
        if (secondaryItem != nullptr) {
            // More than 2 clips selected, abort
            secondaryItem = nullptr;
            break;
        }
        secondaryItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
    }
    if (selectedItem == nullptr || secondaryItem == nullptr || selectedItem->itemType() != AbstractProjectItem::ClipItem ||
        secondaryItem->itemType() != AbstractProjectItem::ClipItem) {
        Prompt::information(ownerWindow(), i18n("You need to select 2 clips (the replacement clip and the original clip) for timeline replacement."));
        return;
    }
    // Check that we don't try to embed a sequence onto itself
    auto selected = std::static_pointer_cast<ProjectClip>(selectedItem);
    if (selected->timelineInstances().isEmpty()) {
        Prompt::information(ownerWindow(), i18n("The current clip <b>%1</b> is not inserted in the active timeline.", selected->clipName()));
        return;
    }
    auto secondary = std::static_pointer_cast<ProjectClip>(secondaryItem);
    if (secondary->clipType() == ClipType::Timeline && secondary->getSequenceUuid() == pCore->currentTimelineId()) {
        Prompt::information(ownerWindow(), i18n("You cannot insert the sequence <b>%1</b> into itself.", secondary->clipName()));
        return;
    }
    std::pair<bool, bool> hasAV = {selected->hasAudio(), selected->hasVideo()};
    std::pair<bool, bool> secondaryHasAV = {secondary->hasAudio(), secondary->hasVideo()};
    std::pair<bool, bool> replacementAV = {false, false};
    if (secondaryHasAV.first && hasAV.first) {
        // Both clips have audio
        replacementAV.first = true;
        if (secondaryHasAV.second && hasAV.second) {
            // Both clips have video, ask what user wants
            replacementAV.second = true;
        }
    } else if (secondaryHasAV.second && hasAV.second) {
        replacementAV.second = true;
    }
    qDebug() << "ANALYSIS RESULT:\nMASTER: " << hasAV << "\nSECONDARY: " << secondaryHasAV << "\nRESULT: " << replacementAV;
    if (replacementAV.first == false && replacementAV.second == false) {
        Prompt::information(ownerWindow(),
                            i18n("The selected clips %1 and %2 don't match, cannot replace audio nor video", selected->clipName(), secondary->clipName()));
        return;
    }
    int sourceDuration = selected->frameDuration();
    int replaceDuration = secondary->frameDuration();
    const QString message =
        sourceDuration == replaceDuration
            ? i18n("Replacing instances of clip <b>%1</b><br/>in active timeline\nwith clip <b>%2</b>", selected->clipName().toHtmlEscaped(),
                   secondary->clipName().toHtmlEscaped())
            : i18n("Replacing instances of clip <b>%1</b> (%2)<br/>in active timeline\nwith clip <b>%3</b> (%4)", selected->clipName().toHtmlEscaped(),
                   selected->getStringDuration(), secondary->clipName().toHtmlEscaped(), secondary->getStringDuration());
    ClipJobDialog draft({{QStringLiteral("message"), message},
                         {QStringLiteral("audio"), replacementAV.first},
                         {QStringLiteral("video"), replacementAV.second},
                         {QStringLiteral("difference"), replaceDuration - sourceDuration}});
    ProjectDialog::exec(Core::sharedQmlEngine(), ownerWindow(), QStringLiteral("ReplaceInstancesWindow"), &draft);
    if (draft.result()) {
        pCore->projectManager()->replaceTimelineInstances(selected->clipId(), secondary->clipId(), draft.result()->value(QStringLiteral("audio")).toBool(),
                                                          draft.result()->value(QStringLiteral("video")).toBool());
    }
}

void Bin::slotReplaceClip()
{
    const QModelIndexList indexes = m_proxyModel->selectionModel()->selectedIndexes();
    QModelIndex activeSelection = m_proxyModel->selectionModel()->currentIndex();
    for (const QModelIndex &ix : indexes) {
        if (!ix.isValid() || ix.column() != 0) {
            continue;
        }
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
        std::shared_ptr<ProjectClip> currentItem = nullptr;
        if (item->itemType() == AbstractProjectItem::ClipItem) {
            currentItem = std::static_pointer_cast<ProjectClip>(item);
            if (ix == activeSelection) {
                qDebug() << "==== FOUND ACTIVE CLIP: " << currentItem->clipUrl();
            } else {
                qDebug() << "==== FOUND SELECTED CLIP: " << currentItem->clipUrl();
            }
        } else if (item->itemType() == AbstractProjectItem::SubClipItem || item->itemType() == AbstractProjectItem::SubSequenceItem) {
            currentItem = std::static_pointer_cast<ProjectSubClip>(item)->getMasterClip();
        }
        if (currentItem) {
            openClipInMonitor(std::shared_ptr<ProjectClip>());
            auto filter = FileFilter::Builder().setCategories({FileFilter::AllSupported}).toQFilter();
            QString fileName = FilePicker::open(i18nc("@title:window", "Open Replacement for %1", currentItem->clipName()),
                                                            QFileInfo(currentItem->url()).absolutePath(), filter);
            if (!fileName.isEmpty()) {
                QMap<QString, QString> sourceProps;
                QMap<QString, QString> newProps;
                std::pair<bool, bool> hasAV = {currentItem->hasAudio(), currentItem->hasVideo()};
                sourceProps.insert(QStringLiteral("resource"), currentItem->url());
                sourceProps.insert(QStringLiteral("wunjo:originalurl"), currentItem->url());
                sourceProps.insert(QStringLiteral("wunjo:clipname"), currentItem->clipName());
                sourceProps.insert(QStringLiteral("wunjo:proxy"), currentItem->getProducerProperty(QStringLiteral("wunjo:proxy")));
                sourceProps.insert(QStringLiteral("_fullreload"), QStringLiteral("1"));
                newProps.insert(QStringLiteral("resource"), fileName);
                newProps.insert(QStringLiteral("wunjo:originalurl"), fileName);
                newProps.insert(QStringLiteral("wunjo:clipname"), QFileInfo(fileName).fileName());
                newProps.insert(QStringLiteral("wunjo:proxy"), QStringLiteral("-"));
                newProps.insert(QStringLiteral("_fullreload"), QStringLiteral("1"));
                // Check if replacement clip is long enough
                if (currentItem->hasLimitedDuration() && currentItem->isIncludedInTimeline()) {
                    // Clip is used in timeline, make sure length is similar
                    std::unique_ptr<Mlt::Producer> replacementProd(new Mlt::Producer(pCore->getProjectProfile(), fileName.toUtf8().constData()));
                    int currentDuration = int(currentItem->frameDuration());
                    if (replacementProd->is_valid()) {
                        const QString service(replacementProd->get("mlt_service"));
                        std::pair<bool, bool> replacementHasAV;
                        if (service == QLatin1String("xml")) {
                            // Playlist or .wmproj project file, get frame to check for AV
                            std::unique_ptr<Mlt::Frame> frm(replacementProd->get_frame());
                            replacementHasAV = {frm->get_int("test_audio") == 0, frm->get_int("test_image") == 0};
                        } else {
                            replacementProd->probe();
                            replacementHasAV = {(replacementProd->property_exists("audio_index") && replacementProd->get_int("audio_index") > -1),
                                                (replacementProd->property_exists("video_index") && replacementProd->get_int("video_index") > -1)};
                        }
                        if (hasAV != replacementHasAV) {
                            replacementProd.reset();
                            QString message;
                            std::pair<bool, bool> replaceAV = {false, false};
                            if (hasAV.first && hasAV.second) {
                                if (!replacementHasAV.second) {
                                    // Original clip has audio and video, replacement has only audio
                                    replaceAV.first = true;
                                    message = i18n("Replacement clip does not contain a video stream. Do you want to replace only the audio component of this "
                                                   "clip in the active timeline ?");
                                } else if (!replacementHasAV.first) {
                                    // Original clip has audio and video, replacement has only video
                                    replaceAV.second = true;
                                    message = i18n("Replacement clip does not contain an audio stream. Do you want to replace only the video component of this "
                                                   "clip in the active timeline ?");
                                }
                                if (replaceAV.first == false && replaceAV.second == false) {
                                    Prompt::information(ownerWindow(),
                                                        i18n("You cannot replace a clip with a different type of clip (audio/video not matching)."));
                                    return;
                                }
                                if (Prompt::choose(nullptr, message, {}, i18n("Replace in timeline"), i18n("Cancel")) == Prompt::Secondary) {
                                    return;
                                }
                                // Replace only one component.
                                QString folder = QStringLiteral("-1");
                                auto containingFolder = std::static_pointer_cast<ProjectFolder>(currentItem->parent());
                                if (containingFolder) {
                                    folder = containingFolder->clipId();
                                }
                                Fun undo = []() { return true; };
                                Fun redo = []() { return true; };
                                std::function<void(const QString &)> callBack = [replaceAudio = replaceAV.first,
                                                                                 sourceId = currentItem->clipId()](const QString &binId) {
                                    qDebug() << "::: READY TO REPLACE: " << sourceId << ", WITH: " << binId;
                                    if (!binId.isEmpty()) {
                                        pCore->projectManager()->replaceTimelineInstances(sourceId, binId, replaceAudio, !replaceAudio);
                                    }
                                    return true;
                                };
                                (void)ClipCreator::createClipFromFile(fileName, folder, m_itemModel, undo, redo, callBack);
                                pCore->pushUndo(undo, redo, i18nc("@action", "Add clip"));
                            } else if ((hasAV.first && !replacementHasAV.first) || (hasAV.second && !replacementHasAV.second)) {
                                Prompt::information(ownerWindow(), i18n("You cannot replace a clip with a different type of clip (audio/video not matching)."));
                            }
                            return;
                        }
                        int replacementDuration = replacementProd->get_length();
                        if (replacementDuration < currentDuration) {
                            if (Prompt::confirm(
                                    ownerWindow(),
                                    i18n("You are replacing a clip with a shorter one, this might cause issues in timeline.\nReplacement is %1 frames shorter.",
                                         (currentDuration - replacementDuration))) != Prompt::Primary) {
                                continue;
                            }
                            // Ensure all instances use a correct duration
                            currentItem->limitMaxDuration(replacementDuration - 1);
                        }
                    } else {
                        Prompt::error(ownerWindow(), i18n("The selected file %1 is invalid.", fileName));
                        continue;
                    }
                }
                slotEditClipCommand(currentItem->clipId(), sourceProps, newProps);
            }
        }
    }
}

void Bin::slotLocateClip()
{
    const QModelIndexList indexes = m_proxyModel->selectionModel()->selectedIndexes();
    for (const QModelIndex &ix : indexes) {
        if (!ix.isValid() || ix.column() != 0) {
            continue;
        }
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
        std::shared_ptr<ProjectClip> currentItem = nullptr;
        if (item->itemType() == AbstractProjectItem::ClipItem) {
            currentItem = std::static_pointer_cast<ProjectClip>(item);
        } else if (item->itemType() == AbstractProjectItem::SubClipItem || item->itemType() == AbstractProjectItem::SubSequenceItem) {
            currentItem = std::static_pointer_cast<ProjectSubClip>(item)->getMasterClip();
        }
        if (currentItem) {
            QUrl url = QUrl::fromLocalFile(currentItem->url()); //.adjusted(QUrl::RemoveFilename);
            bool exists = QFile(url.toLocalFile()).exists();
            if (currentItem->hasUrl() && exists) {
                pCore->highlightFileInExplorer({url});
                qCDebug(WUNJO_LOG) << "  / / " + url.toString();
            } else {
                if (!exists) {
                    pCore->displayMessage(i18n("Could not locate %1", url.toString()), MessageType::ErrorMessage, 300);
                }
                return;
            }
        }
    }
}

void Bin::slotDuplicateClip()
{
    const QModelIndexList indexes = m_proxyModel->selectionModel()->selectedIndexes();
    QList<std::shared_ptr<AbstractProjectItem>> items;
    for (const QModelIndex &ix : indexes) {
        if (!ix.isValid() || ix.column() != 0) {
            continue;
        }
        items << m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
    }
    int ix = 0;
    QString lastId;
    for (const auto &item : std::as_const(items)) {
        ix++;
        if (item->itemType() == AbstractProjectItem::ClipItem) {
            std::function<void(const QString &)> callBack = [sourceId = item->clipId(), selectItem = (ix == items.count()), this](const QString &binId) {
                if (!binId.isEmpty()) {
                    auto source_clip = m_itemModel->getClipByBinID(sourceId);
                    auto new_clip = m_itemModel->getClipByBinID(binId);
                    if (source_clip && new_clip) {
                        new_clip->getEffectStack()->importEffects(source_clip->getEffectStack(), PlaylistState::Disabled);
                    }
                    if (selectItem) {
                        selectClipById(binId);
                    }
                    if (new_clip && new_clip->clipType() == ClipType::Timeline) {
                        // For duplicated timeline clips, we need to build the timelinemodel otherwise the producer is not correctly saved
                        const QUuid uuid = new_clip->getSequenceUuid();
                        return pCore->projectManager()->openTimeline(binId, -1, uuid, -1, true);
                    }
                }
                return true;
            };
            auto currentItem = std::static_pointer_cast<ProjectClip>(item);
            QString id;
            if (currentItem) {
                if (currentItem->clipType() == ClipType::Timeline) {
                    const QUuid uuid = currentItem->getSequenceUuid();
                    if (m_doc->getTimelinesUuids().contains(uuid)) {
                        // Sync last changes for this timeline if it is opened
                        m_doc->storeGroups(uuid);
                        pCore->projectManager()->syncTimeline(uuid, true);
                    }
                    QTemporaryFile src(QDir::temp().absoluteFilePath(QStringLiteral("XXXXXX.mlt")));
                    src.setAutoRemove(false);
                    if (!src.open()) {
                        pCore->displayMessage(i18n("Could not create temporary file in %1", QDir::temp().absolutePath()), MessageType::ErrorMessage, 500);
                        return;
                    }
                    // Save playlist to disk
                    currentItem->cloneProducerToFile(src.fileName());
                    // extract xml
                    QDomDocument xml = ClipCreator::getXmlFromUrl(src.fileName());
                    if (xml.isNull()) {
                        pCore->displayMessage(i18n("Duplicating sequence failed"), MessageType::ErrorMessage, 500);
                        return;
                    }
                    QDomDocument doc;
                    if (!Xml::docContentFromFile(doc, src.fileName(), false)) {
                        return;
                    }
                    QReadLocker lock(&pCore->xmlMutex);
                    const QByteArray result = doc.toString().toUtf8();
                    std::shared_ptr<Mlt::Producer> xmlProd(new Mlt::Producer(pCore->getProjectProfile(), "xml-string", result.constData()));
                    lock.unlock();
                    Fun undo = []() { return true; };
                    Fun redo = []() { return true; };
                    xmlProd->set("wunjo:clipname", i18n("%1 (copy)", currentItem->clipName()).toUtf8().constData());
                    xmlProd->set("wunjo:sequenceproperties.documentuuid", m_doc->uuid().toString().toUtf8().constData());
                    Mlt::Properties props(xmlProd->get_properties());
                    props.clear("wunjo:control_uuid");
                    m_itemModel->requestAddBinClip(id, xmlProd, item->parent()->clipId(), undo, redo, callBack);
                    pCore->pushUndo(undo, redo, i18n("Duplicate clip"));
                } else {
                    QDomDocument doc;
                    QDomElement xml = currentItem->toXml(doc);
                    if (!xml.isNull()) {
                        QString currentName = Xml::getXmlProperty(xml, QStringLiteral("wunjo:clipname"));
                        if (currentName.isEmpty()) {
                            QUrl url = QUrl::fromLocalFile(Xml::getXmlProperty(xml, QStringLiteral("resource")));
                            if (url.isValid()) {
                                currentName = url.fileName();
                            }
                        }
                        if (!currentName.isEmpty()) {
                            currentName.append(i18nc("append to clip name to indicate a copied idem", " (copy)"));
                            Xml::setXmlProperty(xml, QStringLiteral("wunjo:clipname"), currentName);
                        }
                        if (currentItem->clipType() == ClipType::Text) {
                            // Remove unique id
                            Xml::removeXmlProperty(xml, QStringLiteral("wunjo:uniqueId"));
                        }
                        Xml::removeXmlProperty(xml, QStringLiteral("wunjo:control_uuid"));
                        m_itemModel->requestAddBinClip(id, xml, item->parent()->clipId(), i18n("Duplicate clip"), callBack);
                    }
                }
            }
        } else if (item->itemType() == AbstractProjectItem::SubClipItem) {
            auto currentItem = std::static_pointer_cast<ProjectSubClip>(item);
            // TODO: manage sequence subclips
            QPoint clipZone = currentItem->zone();
            QString id;
            m_itemModel->requestAddBinSubClip(id, clipZone.x(), clipZone.y(), {}, currentItem->getMasterClip()->clipId());
            lastId = id;
        }
    }
    if (!lastId.isEmpty()) {
        selectClipById(lastId);
    }
}

void Bin::cleanDocument()
{
    blockSignals(true);
    rootObject()->setEnabled(false);
    // Cleanup references in the clip properties dialog
    Q_EMIT requestShowClipProperties(nullptr);

    if (m_proxyModel) {
        m_proxyModel->selectionModel()->blockSignals(true);
    }
    delete m_itemView;
    m_itemView = nullptr;
    if (pCore->closing) {
        m_proxyModel.reset();
    }

    // Cleanup previous project
    if (m_isMainBin) {
        m_itemModel->clean();
    }
    if (m_propertiesPanel) {
        m_propertiesPanel->rootObject()->setProperty("clipId", QString());
        clearProperties();
    }
    isLoading = false;
    shouldCheckProfile = false;
    m_doc = nullptr;
    if (m_isMainBin) {
        pCore->textEditWidget()->openClip(nullptr);
    }
}

const QString Bin::setDocument(WunjoDoc *project, const QString &id)
{
    if (m_doc) {
        // Bin already initialized
        return QString();
    }
    m_doc = project;
    QString folderName;
    updateJobCount(0);
    int iconHeight = int(QFontInfo(QGuiApplication::font()).pixelSize() * 3.5);
    m_baseIconSize = QSize(int(iconHeight * pCore->getCurrentDar()), iconHeight);
    rootObject()->setEnabled(true);
    blockSignals(false);
    if (m_proxyModel) {
        m_proxyModel->selectionModel()->blockSignals(false);
    }
    // reset filtering
    m_controls->setSearchText({});
    m_controls->setMediaType(ProjectBinControls::All);
    m_filterAction->setChecked(false);
    m_filterAction->setToolTip(i18n("Filter"));
    connect(m_proxyAction, &QAction::toggled, m_doc, [&](bool doProxy) { m_doc->slotProxyCurrentItem(doProxy); });

    // connect(m_itemModel, SIGNAL(dataChanged(QModelIndex,QModelIndex)), m_itemView
    // connect(m_itemModel, SIGNAL(updateCurrentItem()), this, SLOT(autoSelect()));
    qDebug() << "++++++++++ ININT VIEW WITH TYPE: " << m_listType;
    slotInitView(nullptr);
    bool binEffectsDisabled = getDocumentProperty(QStringLiteral("disablebineffects")).toInt() == 1;
    const QString sorting = getDocumentProperty(QStringLiteral("binsort"));
    if (!sorting.isEmpty()) {
        int binSorting = sorting.toInt();
        updateSortingAction(binSorting);
    }
    // Set media browser url
    if (m_isMainBin) {
        QString url = getDocumentProperty(QStringLiteral("browserurl"));
        if (!url.isEmpty()) {
            if (QFileInfo(url).isRelative()) {
                url.prepend(m_doc->documentRoot());
            }
            pCore->mediaBrowser()->setUrl(QUrl::fromLocalFile(url));
        }
    }
    QAction *disableEffects = pCore->commands().action(QStringLiteral("disable_bin_effects"));
    if (disableEffects) {
        if (binEffectsDisabled != disableEffects->isChecked()) {
            QSignalBlocker effectBk(disableEffects);
            disableEffects->setChecked(binEffectsDisabled);
        }
    }
    if (!id.isEmpty() && id != QLatin1String("-1")) {
        // Open view in a specific folder
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getItemByBinId(id);
        if (item) {
            auto parentIx = m_itemModel->getIndexFromItem(item);
            m_itemView->setRootIndex(m_proxyModel->mapFromSource(parentIx));
            folderName = item->name();
            m_upAction->setEnabled(true);
            m_upAction->setVisible(true);
        }
    }

    // setBinEffectsEnabled(!binEffectsDisabled, false);
    QMap<int, QStringList> projectTags = m_doc->getProjectTags();
    m_tagsWidget->rebuildTags(projectTags);
    rebuildFilters(projectTags.size());
    return folderName;
}

void Bin::rebuildFilters(int tagsCount)
{
    m_filterMenu->clear();

    m_filterMenu->addAction(QIcon::fromTheme(QStringLiteral("edit-clear")), i18n("Clear Filters"));

    // Actions belong to the menu so a rebuild also clears the action groups.
    const auto addFilter = [](MenuModel *menu, QActionGroup &group, const QString &label, const QVariant &value, const QIcon &icon = {}) {
        auto *action = menu->addAction(icon, label);
        action->setActionGroup(&group);
        action->setData(value);
        action->setCheckable(true);
        return action;
    };

    m_filterMenu->addSeparator();
    addFilter(m_filterMenu, m_filterTagGroup, i18n("No Tags"), QStringLiteral("#"));
    for (int i = 1; i <= tagsCount; ++i) {
        if (auto *tag = pCore->commands().action(QStringLiteral("tag_%1").arg(i))) {
            addFilter(m_filterMenu, m_filterTagGroup, tag->text(), tag->data(), tag->icon());
        }
    }

    m_filterMenu->addSeparator();
    const auto star = QIcon::fromTheme(QStringLiteral("favorite"));
    for (int i = 0; i < 6; ++i) {
        addFilter(m_filterMenu, m_filterRateGroup, i18np("%1 Star", "%1 Stars", i), QStringLiteral(".%1").arg(2 * i), star);
    }

    m_filterMenu->addSeparator();
    auto *usage = m_filterMenu->addMenu(i18n("Filter by Usage"));
    addFilter(usage, m_filterUsageGroup, i18n("All Clips"), ProjectSortProxyModel::All)->setChecked(true);
    addFilter(usage, m_filterUsageGroup, i18n("Unused Clips"), ProjectSortProxyModel::Unused);
    addFilter(usage, m_filterUsageGroup, i18n("Used Clips"), ProjectSortProxyModel::Used);

    m_filterMenu->addSeparator();
    auto *types = m_filterMenu->addMenu(i18n("Filter by Type"));
    const auto addType = [&](ClipType::ProducerType type, const QString &label, const QString &icon) {
        addFilter(types, m_filterTypeGroup, label, type, QIcon::fromTheme(icon));
    };
    addType(ClipType::AV, i18n("AV Clip"), QStringLiteral("video-x-generic"));
    addType(ClipType::Video, i18n("Mute Video"), QStringLiteral("video-x-matroska"));
    addType(ClipType::Audio, i18n("Audio"), QStringLiteral("audio-x-generic"));
    addType(ClipType::Image, i18n("Image"), QStringLiteral("image-jpeg"));
    addType(ClipType::SlideShow, i18n("Slideshow"), QStringLiteral("wunjo-add-slide-clip"));
    addType(ClipType::Playlist, i18n("Playlist"), QStringLiteral("video-mlt-playlist"));
    addType(ClipType::Timeline, i18n("Sequences"), QStringLiteral("video-mlt-playlist"));
    addType(ClipType::Text, i18n("Title"), QStringLiteral("draw-text"));
    addType(ClipType::TextTemplate, i18n("Title Template"), QStringLiteral("draw-text"));
    addType(ClipType::Color, i18n("Color"), QStringLiteral("wunjo-add-color-clip"));
}

void Bin::slotApplyFilters(bool fromFilterButton)
{
    QList<QAction *> list = m_filterMenu->actions();
    QList<int> rateFilters;
    QList<int> typeFilters;
    ProjectSortProxyModel::UsageFilter usageFilter = ProjectSortProxyModel::UsageFilter(m_filterUsageGroup.checkedAction()->data().toInt());
    QStringList tagFilters;
    for (QAction *ac : std::as_const(list)) {
        if (ac->isChecked()) {
            QString actionData = ac->data().toString();
            if (actionData.startsWith(QLatin1Char('#'))) {
                // Filter by tag
                tagFilters << actionData;
            } else if (actionData.startsWith(QLatin1Char('.'))) {
                // Filter by rating
                rateFilters << actionData.remove(0, 1).toInt();
            }
        }
    }
    // Type actions
    list = m_filterTypeGroup.actions();
    for (QAction *ac : std::as_const(list)) {
        if (ac->isChecked()) {
            typeFilters << ac->data().toInt();
        }
    }
    if (!rateFilters.isEmpty() || !tagFilters.isEmpty() || !typeFilters.isEmpty() || usageFilter != ProjectSortProxyModel::All) {
        m_filterAction->setChecked(true);
    } else {
        if (fromFilterButton) {
            doDisplayMessage(i18n("Select an option in the menu to enable filtering"), KMessageWidget::Information, {}, false, BinMessage::TimedMessage);
        }
        m_filterAction->setChecked(false);
    }
    m_proxyModel->slotSetFilters(tagFilters, rateFilters, typeFilters, usageFilter);
}

void Bin::createClip(const QDomElement &xml)
{
    // Check if clip should be in a folder
    QString groupId = ProjectClip::getXmlProperty(xml, QStringLiteral("wunjo:folderid"));
    std::shared_ptr<ProjectFolder> parentFolder = m_itemModel->getFolderByBinId(groupId);
    if (!parentFolder) {
        parentFolder = m_itemModel->getRootFolder();
    }
    QString path = Xml::getXmlProperty(xml, QStringLiteral("resource"));
    if (path.endsWith(QStringLiteral(".mlt")) || path.endsWith(QStringLiteral(".wmproj"))) {
        QDomDocument doc;
        if (!Xml::docContentFromFile(doc, path, false)) {
            return;
        }
        DocumentChecker d(QUrl::fromLocalFile(path), doc);
        if (!d.hasErrorInProject() && doc.documentElement().hasAttribute(QStringLiteral("modified"))) {
            QString backupFile = path + QStringLiteral(".backup");
            KIO::FileCopyJob *copyjob = KIO::file_copy(QUrl::fromLocalFile(path), QUrl::fromLocalFile(backupFile));
            if (copyjob->exec()) {
                QFile f(path);
                if (!f.open(QIODevice::WriteOnly | QIODevice::Text)) {
                    Prompt::error(ownerWindow(), i18n("Unable to write to file %1", path));
                } else {
                    QTextStream out(&f);
                    out << doc.toString();
                    f.close();
                    Prompt::information(
                        ownerWindow(),
                        i18n("Your project file was modified by Wunjo.\nTo make sure you do not lose data, a backup copy called %1 was created.", backupFile));
                }
            }
        }
    }
    QString id = Xml::getXmlProperty(xml, QStringLiteral("wunjo:id"));
    if (id.isEmpty()) {
        id = QString::number(m_itemModel->getFreeClipId());
    }
    auto newClip = ProjectClip::construct(id, xml, m_blankThumb, m_itemModel);
    parentFolder->appendChild(newClip);
}

void Bin::slotAddFolder()
{
    auto parentFolder = m_itemModel->getFolderByBinId(getCurrentFolder());
    qDebug() << "parent folder id" << parentFolder->clipId();
    QString newId;
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };
    m_itemModel->requestAddFolder(newId, i18n("Folder"), parentFolder->clipId(), undo, redo);
    pCore->pushUndo(undo, redo, i18n("Create bin folder"));
    if (m_listType == BinTreeView) {
        // Make sure parent folder is expanded
        if (parentFolder->clipId().toInt() > -1) {
            auto parentIx = m_itemModel->getIndexFromItem(parentFolder);
            auto *view = m_itemView;
            view->expand(m_proxyModel->mapFromSource(parentIx));
        }
    }

    // Edit folder name
    auto folder = m_itemModel->getFolderByBinId(newId);
    auto ix = m_itemModel->getIndexFromItem(folder);

    // Scroll to ensure folder is visible
    m_itemView->scrollTo(m_proxyModel->mapFromSource(ix));
    qDebug() << "selecting" << ix;
    if (ix.isValid()) {
        qDebug() << "ix valid";
        m_proxyModel->selectionModel()->clearSelection();
        int row = ix.row();
        const QModelIndex id = m_itemModel->index(row, 0, ix.parent());
        const QModelIndex id2 = m_itemModel->index(row, m_itemModel->columnCount() - 1, ix.parent());
        if (id.isValid() && id2.isValid()) {
            m_proxyModel->selectionModel()->select(QItemSelection(m_proxyModel->mapFromSource(id), m_proxyModel->mapFromSource(id2)),
                                                   QItemSelectionModel::Select);
        }
        m_itemView->edit(m_proxyModel->mapFromSource(ix));
    }
}

QModelIndex Bin::getIndexForId(const QString &id, bool folderWanted) const
{
    QModelIndexList items = m_itemModel->match(m_itemModel->index(0, 0), AbstractProjectItem::DataId, QVariant::fromValue(id), 1, Qt::MatchRecursive);
    for (int i = 0; i < items.count(); i++) {
        std::shared_ptr<AbstractProjectItem> currentItem = m_itemModel->getBinItemByIndex(items.at(i));
        AbstractProjectItem::PROJECTITEMTYPE type = currentItem->itemType();
        if (folderWanted && type == AbstractProjectItem::FolderItem) {
            // We found our folder
            return items.at(i);
        }
        if (!folderWanted && type == AbstractProjectItem::ClipItem) {
            // We found our clip
            return items.at(i);
        }
    }
    return {};
}

void Bin::selectAll()
{
    QModelIndex rootIndex = m_itemView->rootIndex();
    QModelIndex currentSelection = m_proxyModel->selectionModel()->currentIndex();
    if (currentSelection.isValid()) {
        std::shared_ptr<AbstractProjectItem> currentItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(currentSelection));
        if (currentItem) {
            std::shared_ptr<ProjectFolder> parentFolder = std::static_pointer_cast<ProjectFolder>(currentItem->getEnclosingFolder());
            if (parentFolder) {
                rootIndex = m_proxyModel->mapFromSource(getIndexForId(parentFolder->clipId(), true));
            }
        }
    }
    m_proxyModel->selectAll(rootIndex);
}

void Bin::selectClipById(const QString &clipId, int frame, const QPoint &zone, bool activateMonitor)
{
    if (pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId() != clipId) {
        std::shared_ptr<ProjectClip> clip = getBinClip(clipId);
        if (clip == nullptr) {
            return;
        }
        if (!zone.isNull()) {
            // We can only set zone after the clip is loaded
            m_activateClipZoneInfo.clipId = clip->clipId();
            m_activateClipZoneInfo.zone = zone;
            m_activateClipZoneInfo.seekFrame = frame;
        }
        selectClip(clip);
        return;
    }
    // Clip is already displayed, select and adjust zone
    std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(clipId);
    if (clip) {
        QModelIndex ix = m_itemModel->getIndexFromItem(clip);
        int row = ix.row();
        const QModelIndex id = m_itemModel->index(row, 0, ix.parent());
        const QModelIndex id2 = m_itemModel->index(row, m_itemModel->columnCount() - 1, ix.parent());
        if (id.isValid() && id2.isValid()) {
            m_proxyModel->selectionModel()->select(QItemSelection(m_proxyModel->mapFromSource(id), m_proxyModel->mapFromSource(id2)),
                                                   QItemSelectionModel::SelectCurrent);
        }
        m_itemView->scrollTo(m_proxyModel->mapFromSource(ix));
    }
    Monitor *monitor = pCore->getMonitor(Wunjo::ClipMonitor);
    if (!zone.isNull()) {
        monitor->slotLoadClipZone(zone);
    }
    if (activateMonitor) {
        if (frame > -1) {
            monitor->slotSeek(frame);
            monitor->refreshMonitor();
        } else {
            monitor->slotActivateMonitor();
        }
    }
}

void Bin::selectProxyModel(const QModelIndex &id)
{
    if (isLoading) {
        // return;
    }
    if (id.isValid()) {
        std::shared_ptr<AbstractProjectItem> currentItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(id));
        if (currentItem) {
            if (pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId(true) == currentItem->clipId(true)) {
                qDebug() << "//// COMPARING BIN CLIP ID - - - - - ALREADY OPENED";
                return;
            }
            QString clipService;
            // Set item as current so that it displays its content in clip monitor
            setCurrent(currentItem);
            AbstractProjectItem::PROJECTITEMTYPE itemType = currentItem->itemType();
            bool isClip = itemType == AbstractProjectItem::ClipItem;
            bool isFolder = itemType == AbstractProjectItem::FolderItem;
            std::shared_ptr<ProjectClip> clip = nullptr;
            if (isClip) {
                clip = std::static_pointer_cast<ProjectClip>(currentItem);
                m_tagsWidget->setTagData(clip->tags());
                m_deleteAction->setText(i18n("Delete Clip"));
                m_deleteAction->setWhatsThis(
                    xi18nc("@info:whatsthis", "Deletes the currently selected clips from the project bin and also from the timeline."));
                m_proxyAction->setText(i18n("Proxy Clip"));
            } else if (isFolder) {
                // A folder was selected, disable editing clip
                m_tagsWidget->setTagData();
                m_deleteAction->setText(i18n("Delete Folder"));
                m_proxyAction->setText(i18n("Proxy Folder"));
            } else if (itemType == AbstractProjectItem::SubClipItem || itemType == AbstractProjectItem::SubSequenceItem) {
                m_tagsWidget->setTagData(currentItem->tags());
                auto subClip = std::static_pointer_cast<ProjectSubClip>(currentItem);
                clip = subClip->getMasterClip();
                m_deleteAction->setText(i18n("Delete Clip"));
                m_deleteAction->setWhatsThis(
                    xi18nc("@info:whatsthis", "Deletes the currently selected clips from the project bin and also from the timeline."));
                m_proxyAction->setText(i18n("Proxy Clip"));
            }
            bool isImported = false;
            bool hasAudio = false;
            ClipType::ProducerType type = ClipType::Unknown;
            // don't need to wait for the clip to be ready to get its type
            if (clip) {
                type = clip->clipType();
            }
            if (clip && clip->statusReady()) {
                Q_EMIT requestShowClipProperties(clip, false);
                m_proxyAction->blockSignals(true);
                clipService = clip->getProducerProperty(QStringLiteral("mlt_service"));
                hasAudio = clip->hasAudio();
                m_proxyAction->setChecked(clip->hasProxy());
                m_proxyAction->blockSignals(false);
                if (clip->hasUrl()) {
                    isImported = true;
                }
                m_insertAtTimecodeAction->setEnabled(clip->hasTimecode());
            } else if (clip && clip->clipStatus() == FileStatus::StatusMissing) {
                m_openAction->setEnabled(false);
            } else {
                // Disable find in timeline option
                m_openAction->setEnabled(false);
            }
            m_editAction->setVisible(!isFolder);
            m_editAction->setEnabled(true);
            if (m_extractAudioAction) {
                m_extractAudioAction->menuAction()->setVisible(hasAudio);
                m_extractAudioAction->setEnabled(hasAudio);
            }
            m_openAction->setEnabled(type == ClipType::Image || type == ClipType::Audio || type == ClipType::TextTemplate || type == ClipType::Text ||
                                     type == ClipType::Animation || type == ClipType::Video || type == ClipType::AV);
            m_openAction->setVisible(!isFolder);
            m_duplicateAction->setEnabled(isClip);
            m_duplicateAction->setVisible(!isFolder);
            if (m_inTimelineAction) {
                m_inTimelineAction->setEnabled(isClip);
                m_inTimelineAction->setVisible(isClip);
            }
            m_locateAction->setEnabled(!isFolder && isImported);
            m_locateAction->setVisible(!isFolder && isImported);
            m_proxyAction->setEnabled(m_doc->useProxy() && !isFolder);
            m_reloadAction->setEnabled(isClip && type != ClipType::Timeline);
            m_reloadAction->setVisible(!isFolder);
            m_insertAtTimecodeAction->setVisible(!isFolder);
            m_replaceAction->setEnabled(isClip);
            m_replaceAction->setVisible(!isFolder);
            m_replaceInTimelineAction->setEnabled(isClip);
            m_replaceInTimelineAction->setVisible(!isFolder);
            if (m_clipsActionsMenu) {
                m_clipsActionsMenu->setEnabled(!isFolder);
                // Enable actions depending on clip type
                for (auto &a : m_clipsActionsMenu->actions()) {
                    qDebug() << "ACTION: " << a->text() << " = " << a->data().toString();
                    QString actionType = a->data().toString().section(QLatin1Char(';'), 1);
                    qDebug() << ":::: COMPARING ACTIONTYPE: " << actionType << " = " << type;
                    if (actionType.isEmpty()) {
                        a->setEnabled(true);
                    } else if (actionType.contains(QLatin1Char('v')) && (type == ClipType::AV || type == ClipType::Video)) {
                        a->setEnabled(true);
                    } else if (actionType.contains(QLatin1Char('a')) && (type == ClipType::AV || type == ClipType::Audio)) {
                        a->setEnabled(true);
                    } else if (actionType.contains(QLatin1Char('i')) && type == ClipType::Image) {
                        a->setEnabled(true);
                    } else {
                        a->setEnabled(false);
                    }
                }
                m_clipsActionsMenu->menuAction()->setVisible(!isFolder && (type == ClipType::AV || type == ClipType::Timeline || type == ClipType::Playlist ||
                                                                           type == ClipType::Image || type == ClipType::Video || type == ClipType::Audio));
            }
            m_transcodeAction->setEnabled(!isFolder);
            m_transcodeAction->setVisible(!isFolder && (type == ClipType::Playlist || type == ClipType::Timeline || type == ClipType::Text ||
                                                        clipService.contains(QStringLiteral("avformat"))));

            m_deleteAction->setEnabled(true);
            m_renameAction->setEnabled(true);
            updateClipsCount();
            if (isFolder) {
                clearMonitor();
            }
            return;
        }
    } else {
        // No item selected in bin
        clearMonitor();
    }
    m_editAction->setEnabled(false);
    if (m_clipsActionsMenu) {
        m_clipsActionsMenu->setEnabled(false);
    }
    if (m_extractAudioAction) {
        m_extractAudioAction->setEnabled(false);
    }
    m_transcodeAction->setEnabled(false);
    m_proxyAction->setEnabled(false);
    m_reloadAction->setEnabled(false);
    m_insertAtTimecodeAction->setEnabled(false);
    m_replaceAction->setEnabled(false);
    m_replaceInTimelineAction->setEnabled(false);
    m_locateAction->setEnabled(false);
    m_duplicateAction->setEnabled(false);
    m_openAction->setEnabled(false);
    m_deleteAction->setEnabled(false);
    m_renameAction->setEnabled(false);
    updateClipsCount();
}

void Bin::clearMonitor()
{
    Q_EMIT requestShowClipProperties(nullptr);
    Q_EMIT requestClipShow(nullptr);
    // clear effect stack first
    Q_EMIT pCore->requestShowBinEffectStack(QString(), nullptr, QSize(), false);
    // clear monitor
    Q_EMIT openClip(nullptr);
}

std::vector<QString> Bin::selectedClipsIds(bool allowSubClips, bool allowFolders)
{
    const QModelIndexList indexes = m_proxyModel->selectionModel()->selectedIndexes();
    std::vector<QString> ids;
    for (const QModelIndex &ix : indexes) {
        if (!ix.isValid() || ix.column() != 0) {
            continue;
        }
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
        if (item->itemType() == AbstractProjectItem::SubClipItem) {
            if (allowSubClips) {
                auto subClipItem = std::static_pointer_cast<ProjectSubClip>(item);
                ids.push_back(subClipItem->cutClipId());
            } else {
                ids.push_back(item->clipId());
            }
        } else if (item->itemType() == AbstractProjectItem::ClipItem || item->itemType() == AbstractProjectItem::SubSequenceItem) {
            ids.push_back(item->clipId());
        } else if (allowFolders && item->itemType() == AbstractProjectItem::FolderItem) {
            ids.push_back(item->clipId());
        }
    }
    return ids;
}

QList<std::shared_ptr<ProjectClip>> Bin::selectedClips()
{
    auto ids = selectedClipsIds();
    QList<std::shared_ptr<ProjectClip>> ret;
    for (const auto &id : ids) {
        ret.push_back(m_itemModel->getClipByBinID(id));
    }
    return ret;
}

void Bin::slotInitView(QAction *action)
{
    QString rootFolder;
    QString selectedItem;
    QStringList selectedItems;
    if (action) {
        QModelIndex currentSelection;
        if (m_itemView && m_proxyModel) {
            // Check currently selected item
            QModelIndexList indexes = m_proxyModel->selectionModel()->selectedIndexes();
            for (auto &ix : indexes) {
                if (!ix.isValid()) {
                    continue;
                }
                std::shared_ptr<AbstractProjectItem> currentItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
                if (currentItem) {
                    selectedItems << currentItem->clipId();
                }
            }
            currentSelection = m_proxyModel->selectionModel()->currentIndex();
            if (currentSelection.isValid()) {
                std::shared_ptr<AbstractProjectItem> currentItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(currentSelection));
                if (currentItem) {
                    selectedItem = currentItem->clipId();
                    std::shared_ptr<ProjectFolder> parentFolder = std::static_pointer_cast<ProjectFolder>(currentItem->getEnclosingFolder());
                    if (parentFolder) {
                        rootFolder = parentFolder->clipId();
                    }
                }
            }
        }
        if (m_proxyModel) {
            m_proxyModel->selectionModel()->clearSelection();
        }
        int viewType = action->data().toInt();
        if (m_isMainBin) {
            WunjoSettings::setBinMode(viewType);
        }
        if (viewType == m_listType) {
            return;
        }
        if (m_listType == BinTreeView) {
            // save current treeview state (column width)
            auto *view = m_itemView;
            m_headerInfo = view->header()->save();
            m_showDate->setEnabled(true);
            m_showDesc->setEnabled(true);
            m_showRating->setEnabled(true);
            m_upAction->setEnabled(false);
        }
        m_listType = static_cast<BinViewType>(viewType);
    }
    replaceView(m_listType == BinIconView);
    const bool tree = m_listType == BinTreeView;
    m_showDate->setEnabled(tree);
    m_showDesc->setEnabled(tree);
    m_showRating->setEnabled(tree);
    m_upAction->setVisible(!tree);
    connect(m_itemView, &ProjectBinView::performDrag, this, &Bin::performDrag, Qt::QueuedConnection);
    connect(m_itemView, &ProjectBinView::focusView, this, &Bin::slotGotFocus);
    connect(m_itemView, &ProjectBinView::displayBinFrame, this, &Bin::showBinFrame);
    m_iconSize = m_baseIconSize * ((m_listType == BinIconView ? qMax(1, m_zoom) : m_zoom) / 4.0);
    m_itemView->setIconSize(m_iconSize);
    QPixmap pix(m_iconSize);
    pix.fill(Qt::lightGray);
    m_blankThumb.addPixmap(pix);
    m_renameAction->setShortcutContext(Qt::WidgetWithChildrenShortcut);
    m_proxyModel = std::make_unique<ProjectSortProxyModel>(this);
    // Connect models
    m_proxyModel->setSourceModel(m_itemModel.get());
    connect(m_itemModel.get(), &QAbstractItemModel::dataChanged, m_proxyModel.get(), &ProjectSortProxyModel::slotDataChanged);
    connect(m_proxyModel.get(), &ProjectSortProxyModel::updateRating, this, [&](const QModelIndex &ix, uint rating) {
        const QModelIndex index = m_proxyModel->mapToSource(ix);
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(index);
        if (item) {
            uint previousRating = item->rating();
            Fun undo = [this, item, index, previousRating]() {
                item->setRating(previousRating);
                Q_EMIT m_itemModel->dataChanged(index, index, {AbstractProjectItem::DataRating});
                return true;
            };
            Fun redo = [this, item, index, rating]() {
                item->setRating(rating);
                Q_EMIT m_itemModel->dataChanged(index, index, {AbstractProjectItem::DataRating});
                return true;
            };
            redo();
            pCore->pushUndo(undo, redo, i18n("Edit rating"));
        } else {
            Q_EMIT displayBinMessage(i18n("Cannot set rating on this item"), KMessageWidget::Information);
        }
    });
    connect(m_proxyModel.get(), &ProjectSortProxyModel::selectModel, this, &Bin::selectProxyModel);
    auto *entries = m_itemView->entries();
    connect(entries, &ProjectBinViewModel::currentRowChanged, this, [this, entries, count = 0, selected = false]() mutable {
        const bool motionSelected = !entries->currentMotion().isEmpty();
        if (count != entries->motionCount() || selected != motionSelected) {
            count = entries->motionCount();
            selected = motionSelected;
            updateClipsCount();
        }
    });
    m_itemView->setProjectModel(m_proxyModel.get());
    m_itemView->setHasMedia(hasUserClip());
    connect(m_itemView, &ProjectBinView::itemClicked, this, [this](const QModelIndex &ix) {
        // Only a completed click on media should replace the bin with its preview.
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
        if (item && item->itemType() == AbstractProjectItem::ClipItem) {
            const auto scene = MotionWorkspace::sceneIdFromMedia(std::static_pointer_cast<ProjectClip>(item)->url());
            if (!scene.isEmpty() && MotionWorkspace::current()->previewFromBin(scene)) {
                return;
            }
        }
        if (item && item->itemType() != AbstractProjectItem::FolderItem) {
            Monitor *monitor = pCore->getMonitor(Wunjo::ClipMonitor);
            if (!monitor->isActive()) {
                monitor->slotActivateMonitor();
            }
            pCore->window()->raiseMonitor(true);
        }
    });
    // Reset drag type to normal
    m_itemModel->setDragType(PlaylistState::Disabled);

    // setup some default view specific parameters
    if (m_listType == BinTreeView) {
        auto *view = m_itemView;
        auto *header = view->header();
        header->restore(m_headerInfo, m_iconSize.width(), QFontInfo(QGuiApplication::font()).pixelSize());
        m_showDate->setChecked(header->isVisible(ProjectBinViewModel::Date));
        m_showDesc->setChecked(header->isVisible(ProjectBinViewModel::Description));
        m_showRating->setChecked(header->isVisible(ProjectBinViewModel::Rating));
        if (m_sortGroup->checkedAction()) {
            header->setSort(m_sortGroup->checkedAction()->data().toInt(), m_sortDescend->isChecked() ? Qt::DescendingOrder : Qt::AscendingOrder);
        }
        connect(header, &ProjectBinColumns::columnsChanged, this, &Bin::slotSaveHeaders);
        connect(header, &ProjectBinColumns::sortChanged, this, [this](int ix, Qt::SortOrder order) {
            QSignalBlocker bk(m_sortDescend);
            QSignalBlocker bk2(m_sortGroup);
            m_sortDescend->setChecked(order == Qt::DescendingOrder);
            QList<QAction *> actions = m_sortGroup->actions();
            for (auto ac : std::as_const(actions)) {
                if (ac->data().toInt() == ix) {
                    ac->setChecked(true);
                    break;
                }
            }
            WunjoSettings::setBinSorting(ix + (order == Qt::DescendingOrder ? 100 : 0));
        });
    } else if (m_listType == BinIconView) {
        if (!rootFolder.isEmpty()) {
            // Open view in a specific folder
            std::shared_ptr<AbstractProjectItem> folder = m_itemModel->getItemByBinId(rootFolder);
            auto parentIx = m_itemModel->getIndexFromItem(folder);
            m_itemView->setRootIndex(m_proxyModel->mapFromSource(parentIx));
            m_upAction->setEnabled(rootFolder != QLatin1String("-1"));
        }
    }
    if (!selectedItems.isEmpty()) {
        for (auto &item : selectedItems) {
            std::shared_ptr<AbstractProjectItem> clip = m_itemModel->getItemByBinId(item);
            QModelIndex ix = m_itemModel->getIndexFromItem(clip);
            int row = ix.row();
            const QModelIndex id = m_itemModel->index(row, 0, ix.parent());
            const QModelIndex id2 = m_itemModel->index(row, m_itemModel->columnCount() - 1, ix.parent());
            if (id.isValid() && id2.isValid()) {
                m_proxyModel->selectionModel()->select(QItemSelection(m_proxyModel->mapFromSource(id), m_proxyModel->mapFromSource(id2)),
                                                       QItemSelectionModel::Select);
            }
        }
    }
    m_itemView->focusPanel();
}

void Bin::slotSetIconSize(int size)
{
    size = qBound(0, size, 10);
    if (m_zoom != size) {
        m_zoom = size;
        Q_EMIT zoomChanged();
    }
    if (!m_itemView) {
        return;
    }
    WunjoSettings::setBin_zoom(size);
    m_iconSize = m_baseIconSize * ((m_listType == BinIconView ? qMax(1, size) : size) / 4.0);
    m_itemView->setIconSize(m_iconSize);
    QPixmap pix(m_iconSize);
    pix.fill(Qt::lightGray);
    m_blankThumb.addPixmap(pix);
}

void Bin::contextMenuEvent(QContextMenuEvent *event)
{
    bool enableClipActions = false;
    bool isFolder = false;
    bool clickInView = false;

    if (m_itemView) {
        const QPointF position = m_viewport->mapFromGlobal(event->globalPos());
        if (m_viewport->contains(position)) {
            clickInView = true;
            const auto motion = m_itemView->motionAt(position.toPoint());
            if (!motion.isEmpty()) {
                event->accept();
                if (!m_motionMenu) {
                    m_motionMenu = new MenuModel(this);
                    auto *mention = m_motionMenu->addAction(QIcon::fromTheme(QStringLiteral("edit-link")), i18n("Mention in Chat"));
                    connect(mention, &QAction::triggered, this, [this]() {
                        pCore->window()->mentionInChat(QStringLiteral("motion"), {m_motionMenu->property("sceneId").toString()});
                    });
                }
                m_motionMenu->setProperty("sceneId", motion);
                QuickMenu::popup(m_motionMenu, rootObject(), event->globalPos());
                return;
            }
            QModelIndex idx = m_itemView->indexAt(position.toPoint());
            if (idx.isValid()) {
                // User right clicked on a clip
                std::shared_ptr<AbstractProjectItem> currentItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(idx));
                if (currentItem) {
                    enableClipActions = true;
                    if (currentItem->itemType() == AbstractProjectItem::FolderItem) {
                        isFolder = true;
                    }
                }
            }
        }
    }
    if (!clickInView) {
        return;
    }

    // Show menu
    m_readyCallBack = [](const QString &) {};
    event->setAccepted(true);
    if (enableClipActions) {
        QuickMenu::popup(isFolder ? m_folderContextMenu : m_menu, rootObject(), event->globalPos());
        return;
    }

    // Only an empty-area context menu offers folder creation.
    m_addClipMenu->insertAction(m_addClip, m_createFolderAction);
    connect(m_addClipMenu, &MenuModel::aboutToHide, this, [this] { m_addClipMenu->removeAction(m_createFolderAction); }, Qt::SingleShotConnection);
    QuickMenu::popup(m_addClipMenu, rootObject(), event->globalPos());
}

void Bin::slotItemDoubleClicked(const QModelIndex &ix, const QPoint &pos, uint modifiers)
{
    if (!ix.isValid()) {
        return;
    }
    std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
    if (!item) {
        return;
    }
    if (m_listType == BinIconView) {
        if (item->childCount() > 0 || item->itemType() == AbstractProjectItem::FolderItem) {
            m_itemView->setRootIndex(ix);
            EditorWorkspace::dock(this)->setTitle(item->name());
            m_upAction->setVisible(true);
            m_upAction->setEnabled(true);
            // If item is a sequence, we still want to trigger the open sequence action
            if (item->clipType() != ClipType::Timeline) {
                return;
            }
        } else {
            if (!m_isMainBin && item->itemType() == AbstractProjectItem::FolderItem) {
                // Double click a folder in secondary bin will set it as bin root
                m_itemView->setRootIndex(ix);
                EditorWorkspace::dock(this)->setTitle(item->name());
                m_upAction->setVisible(true);
                m_upAction->setEnabled(true);
                return;
            }
            if (ix.column() == 0 && item->childCount() > 0) {
                QRect IconRect = m_itemView->visualRect(ix);
                IconRect.setWidth(m_itemView->iconSize().width());
                if (!pos.isNull() && (IconRect.contains(pos) || pos.y() > (IconRect.y() + IconRect.height() / 2))) {
                    auto *view = m_itemView;
                    bool expand = !view->isExpanded(ix);
                    // Expand all items on shift + double click
                    if (modifiers & Qt::ShiftModifier) {
                        if (expand) {
                            view->expandAll();
                        } else {
                            view->collapseAll();
                        }
                    } else {
                        view->setExpanded(ix, expand);
                    }
                    return;
                }
            }
        }
    }

    QRect IconRect = m_itemView->visualRect(ix);
    IconRect.setWidth(m_itemView->iconSize().width());
    if (!pos.isNull() && ((ix.column() == 2 && item->itemType() == AbstractProjectItem::ClipItem) ||
                          (!IconRect.contains(pos) && pos.y() < (IconRect.y() + IconRect.height() / 2)))) {
        // User clicked outside icon, trigger rename
        m_itemView->edit(ix);
        return;
    }
    if (item->itemType() == AbstractProjectItem::ClipItem) {
        std::shared_ptr<ProjectClip> clip = std::static_pointer_cast<ProjectClip>(item);
        if (clip) {
            if (clip->clipType() == ClipType::Timeline) {
                const QUuid uuid = clip->getSequenceUuid();
                pCore->projectManager()->openTimeline(clip->binId(), -1, uuid);
            } else if (clip->clipType() == ClipType::Text || clip->clipType() == ClipType::TextTemplate) {
                // m_propertiesPanel->rootObject()->setEnabled(false);
                showTitleWidget(clip);
            } else {
                slotSwitchClipProperties(clip);
            }
        }
    }
}

void Bin::slotEditClip()
{
    if (m_propertiesPanel == nullptr) {
        return;
    }
    QString panelId = m_propertiesPanel->rootObject()->property("clipId").toString();
    QModelIndex current = m_proxyModel->selectionModel()->currentIndex();
    std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(current));
    if (item->clipId() != panelId) {
        // wrong clip
        return;
    }
    auto clip = std::static_pointer_cast<ProjectClip>(item);
    QString parentFolder = getCurrentFolder();
    switch (clip->clipType()) {
    case ClipType::Text:
    case ClipType::TextTemplate:
        showTitleWidget(clip);
        break;
    case ClipType::SlideShow:
        showSlideshowWidget(clip);
        break;
    case ClipType::QText:
        ClipCreationDialog::createQTextClip(parentFolder, this, clip.get());
        break;
    default:
        break;
    }
}

void Bin::slotSwitchClipProperties()
{
    QModelIndex current = m_proxyModel->selectionModel()->currentIndex();
    if (current.isValid()) {
        // User clicked in the icon, open clip properties
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(current));
        std::shared_ptr<ProjectClip> currentItem = nullptr;
        if (item->itemType() == AbstractProjectItem::ClipItem) {
            currentItem = std::static_pointer_cast<ProjectClip>(item);
        } else if (item->itemType() == AbstractProjectItem::SubClipItem || item->itemType() == AbstractProjectItem::SubSequenceItem) {
            currentItem = std::static_pointer_cast<ProjectSubClip>(item)->getMasterClip();
        }
        if (currentItem) {
            slotSwitchClipProperties(currentItem);
            return;
        }
    }
    slotSwitchClipProperties(nullptr);
}

void Bin::slotSwitchClipProperties(const std::shared_ptr<ProjectClip> &clip)
{
    if (m_propertiesPanel == nullptr) {
        return;
    }
    if (clip == nullptr) {
        m_propertiesPanel->rootObject()->setEnabled(false);
        return;
    }
    if (clip->clipType() == ClipType::SlideShow) {
        m_propertiesPanel->rootObject()->setEnabled(false);
        showSlideshowWidget(clip);
    } else if (clip->clipType() == ClipType::QText) {
        m_propertiesPanel->rootObject()->setEnabled(false);
        QString parentFolder = getCurrentFolder();
        ClipCreationDialog::createQTextClip(parentFolder, this, clip.get());
    } else {
        m_propertiesPanel->rootObject()->setEnabled(true);
        Q_EMIT requestShowClipProperties(clip);
        m_propertiesDock->open();
        m_propertiesDock->setAsCurrentTab();
    }
}

void Bin::doRefreshPanel(const QString &id)
{
    std::shared_ptr<ProjectClip> currentItem = getFirstSelectedClip();
    if ((currentItem != nullptr) && currentItem->AbstractProjectItem::clipId() == id) {
        Q_EMIT requestShowClipProperties(currentItem, true);
    }
}

QAction *Bin::addBinAction(const QString &name, const QString &text, const QIcon &icon, const QString &category)
{
    auto *action = new QAction(text, this);
    if (!icon.isNull()) {
        action->setIcon(icon);
    }
    pCore->commands().add(name, action, {}, category);
    return action;
}

void Bin::setupAddClipAction(MenuModel *addClipMenu, ClipType::ProducerType type, const QString &name, const QString &text, const QIcon &icon)
{
    QAction *action = addBinAction(name, text, icon, QStringLiteral("addclip"));
    action->setData(static_cast<QVariant>(type));
    addClipMenu->addAction(action);
    connect(action, &QAction::triggered, this, &Bin::slotCreateProjectClip);
    if (name == QLatin1String("add_animation_clip") && !WunjoSettings::producerslist().contains(QLatin1String("glaxnimate"))) {
        action->setEnabled(false);
    } else if (name == QLatin1String("add_text_clip") && !WunjoSettings::producerslist().contains(QLatin1String("kdenlivetitle"))) {
        action->setEnabled(false);
    }
}

void Bin::showClipProperties(const std::shared_ptr<ProjectClip> &clip, bool forceRefresh)
{
    if (m_propertiesPanel == nullptr) {
        return;
    }
    if ((clip == nullptr) || !clip->statusReady() || clip->itemType() == AbstractProjectItem::FolderItem) {
        clearProperties();
        m_propertiesPanel->rootObject()->setProperty("clipId", QString());
        m_propertiesPanel->rootObject()->setEnabled(false);
        Q_EMIT setupTargets(false, {});
        return;
    }
    m_propertiesPanel->rootObject()->setEnabled(true);
    QString panelId = m_propertiesPanel->rootObject()->property("clipId").toString();
    if (!forceRefresh && panelId == clip->AbstractProjectItem::clipId()) {
        // the properties panel is already displaying current clip, do nothing
        return;
    }
    // Cleanup widget for new content
    clearProperties();
    m_propertiesPanel->rootObject()->setProperty("clipId", clip->AbstractProjectItem::clipId());
    // Setup timeline targets
    Q_EMIT setupTargets(clip->hasVideo(), clip->activeStreams());
    m_properties = clip->buildProperties(m_propertiesPanel->rootObject());
    auto *panel = m_properties.data();
    connect(panel, &ClipPropertiesController::updateClipProperties, this, &Bin::slotEditClipCommand);
    connect(panel, &ClipPropertiesController::seekToFrame, pCore->getMonitor(Wunjo::ClipMonitor), static_cast<void (Monitor::*)(int)>(&Monitor::slotSeek));
    connect(panel, &ClipPropertiesController::editClip, this, &Bin::slotEditClip);
    connect(panel, &ClipPropertiesController::editAnalysis, this, &Bin::slotAddClipExtraData);

}

void Bin::slotEditClipCommand(const QString &id, const QMap<QString, QString> &oldProps, const QMap<QString, QString> &newProps)
{
    auto *command = new EditClipCommand(this, id, oldProps, newProps, true);
    m_doc->commandStack()->push(command);
}

void Bin::reloadClip(const QString &id)
{
    std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(id);
    if (!clip) {
        return;
    }
    clip->reloadProducer(false, false);
}

void Bin::reloadMonitorIfActive(const QString &id)
{
    Monitor *monitor = pCore->getMonitor(Wunjo::ClipMonitor);
    if (monitor->activeClipId() == id || monitor->activeClipId().isEmpty()) {
        slotOpenCurrent();
        if (monitor->activeClipId() == id) {
            // Ensure proxy action is correctly updated
            if (m_doc->useProxy()) {
                std::shared_ptr<AbstractProjectItem> item = m_itemModel->getItemByBinId(id);
                if (item) {
                    AbstractProjectItem::PROJECTITEMTYPE itemType = item->itemType();
                    if (itemType == AbstractProjectItem::ClipItem) {
                        std::shared_ptr<ProjectClip> clip = std::static_pointer_cast<ProjectClip>(item);
                        if (clip && clip->statusReady()) {
                            m_proxyAction->blockSignals(true);
                            m_proxyAction->setChecked(clip->hasProxy());
                            m_proxyAction->blockSignals(false);
                        }
                    }
                }
            }
            Q_EMIT requestShowClipProperties(getBinClip(id), true);
        }
    }
}

void Bin::reloadMonitorStreamIfActive(const QString &id)
{
    if (pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId() == id) {
        pCore->getMonitor(Wunjo::ClipMonitor)->reloadActiveStream();
    }
}

void Bin::updateTargets(QString id)
{
    if (id == QLatin1String("-1")) {
        id = pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId();
    } else if (pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId() != id) {
        qDebug() << "ABOIRT A";
        return;
    }
    std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(id);
    if (clip) {
        Q_EMIT setupTargets(clip->hasVideo(), clip->activeStreams());
    } else {
        Q_EMIT setupTargets(false, {});
    }
}

QStringList Bin::getBinFolderClipIds(const QString &id) const
{
    QStringList ids;
    std::shared_ptr<ProjectFolder> folder = m_itemModel->getFolderByBinId(id);
    if (folder) {
        for (int i = 0; i < folder->childCount(); i++) {
            std::shared_ptr<AbstractProjectItem> child = std::static_pointer_cast<AbstractProjectItem>(folder->child(i));
            if (child->itemType() == AbstractProjectItem::ClipItem) {
                ids << child->clipId();
            }
        }
    }
    return ids;
}

std::shared_ptr<ProjectClip> Bin::getBinClip(const QString &id)
{
    return m_itemModel->getClipByBinID(id);
}

const QString Bin::getBinClipName(const QString &id) const
{
    std::shared_ptr<ProjectClip> clip = nullptr;
    if (id.contains(QLatin1Char('_'))) {
        clip = m_itemModel->getClipByBinID(id.section(QLatin1Char('_'), 0, 0));
    } else if (!id.isEmpty()) {
        clip = m_itemModel->getClipByBinID(id);
    }
    if (clip) {
        return clip->clipName();
    }
    return QString();
}

void Bin::setWaitingStatus(const QString &id)
{
    std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(id);
    if (clip) {
        clip->setClipStatus(FileStatus::StatusWaiting);
    }
}

void Bin::slotRemoveInvalidClip(const QString &id, bool replace, const QString &errorMessage)
{
    Q_UNUSED(replace);

    std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(id);
    if (!clip) {
        return;
    }
    Q_EMIT requesteInvalidRemoval(id, clip->url(), errorMessage);
}

void Bin::selectClip(const std::shared_ptr<ProjectClip> &clip)
{
    QModelIndex ix = m_itemModel->getIndexFromItem(clip);
    int row = ix.row();
    const QModelIndex id = m_itemModel->index(row, 0, ix.parent());
    if (!m_proxyModel->filterAcceptsRow(row, ix.parent())) {
        // Wanted clip is currently hidden by a filter, disable all
        if (m_filterAction->isChecked()) {
            m_filterAction->setChecked(false);
            m_proxyModel->slotClearSearchFilters();
        }
        m_controls->setSearchText({});
        m_controls->setMediaType(ProjectBinControls::All);
    }
    // Ensure parent folder is expanded
    if (m_listType == BinTreeView) {
        if (m_itemView->rootIndex() != QModelIndex()) {
            m_itemView->setRootIndex(m_proxyModel->mapFromSource(ix.parent()));
        }
        // Make sure parent folder is expanded
        auto *view = m_itemView;
        view->expand(m_proxyModel->mapFromSource(ix.parent()));
        const QModelIndex id2 = m_itemModel->index(row, m_itemModel->columnCount() - 1, ix.parent());
        if (id.isValid() && id2.isValid()) {
            m_proxyModel->selectionModel()->select(QItemSelection(m_proxyModel->mapFromSource(id), m_proxyModel->mapFromSource(id2)),
                                                   QItemSelectionModel::ClearAndSelect | QItemSelectionModel::Current);
        }
    } else {
        // Ensure parent folder is currently opened
        m_itemView->setRootIndex(m_proxyModel->mapFromSource(ix.parent()));
        m_upAction->setEnabled(!ix.parent().data(AbstractProjectItem::DataId).toString().isEmpty());
        if (id.isValid()) {
            m_proxyModel->selectionModel()->select(m_proxyModel->mapFromSource(id), QItemSelectionModel::ClearAndSelect | QItemSelectionModel::Current);
        }
    }
    m_itemView->scrollTo(m_proxyModel->mapFromSource(ix));
}

void Bin::slotOpenCurrent()
{
    std::shared_ptr<ProjectClip> currentItem = getFirstSelectedClip();
    if (currentItem) {
        Q_EMIT openClip(currentItem);
    }
}

void Bin::openProducer(std::shared_ptr<ProjectClip> controller, const QUuid &sequenceUuid)
{
    if (!m_activateClipZoneInfo.clipId.isEmpty()) {
        int in = -1;
        int out = -1;
        int seekFrame = -1;
        if (controller->clipId() == m_activateClipZoneInfo.clipId) {
            in = m_activateClipZoneInfo.zone.x();
            out = m_activateClipZoneInfo.zone.y();
            if (in == out) {
                in = -1;
                out = -1;
            }
            seekFrame = m_activateClipZoneInfo.seekFrame;
        }
        m_activateClipZoneInfo.clipId.clear();
        Q_EMIT openClip(std::move(controller), in, out, sequenceUuid, seekFrame);
    } else {
        Q_EMIT openClip(std::move(controller), -1, -1, sequenceUuid);
    }
}

void Bin::openProducer(std::shared_ptr<ProjectClip> controller, int in, int out)
{
    Q_EMIT openClip(std::move(controller), in, out);
}

void Bin::emitItemUpdated(std::shared_ptr<AbstractProjectItem> item)
{
    Q_EMIT itemUpdated(std::move(item));
}

void Bin::emitRefreshPanel(const QString &id)
{
    Q_EMIT refreshPanel(id);
}

void Bin::setupGeneratorMenu()
{
    if (!m_menu) {
        qCDebug(WUNJO_LOG) << "Warning, menu was not created, something is wrong";
        return;
    }

    m_menu->clear();
    m_extractAudioAction = nullptr;
    m_clipsActionsMenu = nullptr;
    m_inTimelineAction = nullptr;
    auto *addMenu = pCore->window()->commandMenu(QStringLiteral("generators"));
    if (addMenu) {
        m_addClipMenu->addMenu(addMenu);
        addMenu->setEnabled(!addMenu->isEmpty());
    }

    addMenu = pCore->window()->commandMenu(QStringLiteral("extract_audio"));
    if (addMenu) {
        m_menu->addMenu(addMenu);
        addMenu->setEnabled(!addMenu->isEmpty());
        m_extractAudioAction = addMenu;
        m_extractAudioAction->setEnabled(false);
    }

    addMenu = pCore->window()->commandMenu(QStringLiteral("clip_actions"));
    if (addMenu) {
        m_menu->addMenu(addMenu);
        addMenu->setEnabled(!addMenu->isEmpty());
        m_clipsActionsMenu = addMenu;
        m_clipsActionsMenu->setEnabled(false);
    }

    addMenu = pCore->window()->commandMenu(QStringLiteral("clip_in_timeline"));
    if (addMenu) {
        m_inTimelineAction = m_menu->addMenu(addMenu);
    }

    if (m_locateAction) {
        m_menu->addAction(m_locateAction);
    }
    if (m_reloadAction) {
        m_menu->addAction(m_reloadAction);
    }
    if (m_insertAtTimecodeAction) {
        m_menu->addAction(m_insertAtTimecodeAction);
    }
    if (m_replaceAction) {
        m_menu->addAction(m_replaceAction);
    }
    if (m_replaceInTimelineAction) {
        m_menu->addAction(m_replaceInTimelineAction);
    }
    if (m_duplicateAction) {
        m_menu->addAction(m_duplicateAction);
    }
    if (m_transcodeAction) {
        m_menu->addAction(m_transcodeAction);
    }
    if (m_proxyAction) {
        m_menu->addAction(m_proxyAction);
    }

    addMenu = pCore->window()->commandMenu(QStringLiteral("clip_timeline"));
    if (addMenu) {
        m_menu->addMenu(addMenu);
        addMenu->setEnabled(false);
    }
    m_menu->addAction(QIcon::fromTheme(QStringLiteral("edit-link")), i18n("Mention in Chat"), this, [this]() {
        const auto ids = selectedClipsIds(true, false);
        pCore->window()->mentionInChat(QStringLiteral("bin"), QStringList(ids.begin(), ids.end()));
    });
    m_menu->addAction(m_editAction);
    m_menu->addAction(m_openAction);
    m_menu->addAction(m_renameAction);
    m_menu->addAction(m_deleteAction);
    m_menu->insertSeparator(m_deleteAction);

    // Monitors are initialized after the main bin. Rebuilding XMLGUI must
    // never register the import and playback handlers a second time.
    Monitor *monitor = pCore->getMonitor(Wunjo::ClipMonitor);
    connect(monitor, &Monitor::addClipToProject, this, &Bin::slotAddClipToProject, Qt::UniqueConnection);
    connect(monitor, &Monitor::refreshCurrentClip, this, &Bin::slotOpenCurrent, Qt::UniqueConnection);
    if (m_isMainBin) {
        connect(m_itemModel.get(), &ProjectItemModel::resetPlayOrLoopZone, monitor, &Monitor::resetPlayOrLoopZone, Qt::ConnectionType(Qt::DirectConnection | Qt::UniqueConnection));
    }
    connect(this, &Bin::openClip, this, &Bin::openClipInMonitor, Qt::ConnectionType(Qt::QueuedConnection | Qt::UniqueConnection));
}

void Bin::openClipInMonitor(std::shared_ptr<ProjectClip> clip, int in, int out, const QUuid &uuid, int seekFrame)
{
    if (pCore->getMonitor(Wunjo::ClipMonitor)->slotOpenClip(clip, in, out, uuid) && clip) {
        Q_EMIT pCore->requestShowBinEffectStack(clip->clipName(), clip->m_effectStack, clip->getFrameSize(), false);
        if (clip->hasLimitedDuration()) {
            clip->refreshBounds();
        }
        if (seekFrame > -1) {
            Monitor *monitor = pCore->getMonitor(Wunjo::ClipMonitor);
            monitor->slotSeek(seekFrame);
        }
    }
    pCore->textEditWidget()->openClip(clip);
}

MenuModel *Bin::addClipMenu(QObject *parent) const
{
    auto *menu = new MenuModel(i18n("Add Clip"), parent);
    menu->addActions(m_addClipMenu->actions());
    return menu;
}

void Bin::setReadyCallBack(const std::function<void(const QString &)> &cb)
{
    m_readyCallBack = cb;
}

void Bin::setSuggestedDuration(int duration)
{
    m_suggestedDuration = duration;
}

void Bin::setupMenu()
{
    auto *addClipMenu = new MenuModel(this);

    m_addClip =
        addBinAction(QStringLiteral("add_clip"), i18n("Add Clip…"), QIcon::fromTheme(QStringLiteral("wunjo-add-clip")), QStringLiteral("addclip"));
    m_addClip->setWhatsThis(xi18nc("@info:whatsthis", "Main dialog to add source material to your project bin (videos, images, audio, titles, animations).<nl/>"
                                                      "Click on the down-arrow icon to get a list of source types to select from.<nl/>"
                                                      "Click on the media icon to open a window to select source files."));
    addClipMenu->addAction(m_addClip);
    connect(m_addClip, &QAction::triggered, this, [this] { slotAddClip(); });

    auto *addDirectory = addBinAction(QStringLiteral("add_directory"), i18n("Add Directory…"), QIcon::fromTheme(QStringLiteral("folder-open")),
                                      QStringLiteral("addclip"));
    addClipMenu->addAction(addDirectory);
    connect(addDirectory, &QAction::triggered, this, [this] { slotAddClip(true); });

    setupAddClipAction(addClipMenu, ClipType::Color, QStringLiteral("add_color_clip"), i18n("Add Color Clip…"),
                       QIcon::fromTheme(QStringLiteral("wunjo-add-color-clip")));
    setupAddClipAction(addClipMenu, ClipType::SlideShow, QStringLiteral("add_slide_clip"), i18n("Add Image Sequence…"),
                       QIcon::fromTheme(QStringLiteral("wunjo-add-slide-clip")));
    setupAddClipAction(addClipMenu, ClipType::Text, QStringLiteral("add_text_clip"), i18n("Add Title Clip…"),
                       QIcon::fromTheme(QStringLiteral("wunjo-add-text-clip")));
    setupAddClipAction(addClipMenu, ClipType::TextTemplate, QStringLiteral("add_text_template_clip"), i18n("Add Template Title…"),
                       QIcon::fromTheme(QStringLiteral("wunjo-add-text-clip")));
    if (WunjoSettings::producerslist().contains(QStringLiteral("qtext"))) {
        setupAddClipAction(addClipMenu, ClipType::QText, QStringLiteral("add_qtext_clip"), i18n("Add Text Clip…"),
                           QIcon::fromTheme(QStringLiteral("wunjo-add-text-clip")));
    }
    auto *motion = addBinAction(QStringLiteral("motion_graphics"), i18n("Motion Graphics…"), QIcon::fromTheme(QStringLiteral("motion_path_animations")));
    addClipMenu->addAction(motion);
    connect(motion, &QAction::triggered, this, [this]() {
        if (auto *workspace = MotionWorkspace::current()) {
            workspace->show();
        }
    });
    setupAddClipAction(addClipMenu, ClipType::Animation, QStringLiteral("add_animation_clip"), i18n("Create Animation…"),
                       QIcon::fromTheme(QStringLiteral("motion_path_animations")));
    setupAddClipAction(addClipMenu, ClipType::Timeline, QStringLiteral("add_playlist_clip"), i18n("Add Sequence…"),
                       QIcon::fromTheme(QStringLiteral("list-add")));

    QAction *downloadResourceAction =
        addBinAction(QStringLiteral("download_resource"), i18n("Online Resources"), QIcon::fromTheme(QStringLiteral("edit-download")));
    addClipMenu->addAction(downloadResourceAction);
    connect(downloadResourceAction, &QAction::triggered, pCore->window(), &MainWindow::slotDownloadResources);

    m_locateAction = addBinAction(QStringLiteral("locate_clip"), i18n("Locate Clip…"), QIcon::fromTheme(QStringLiteral("find-location")));
    m_locateAction->setData("locate_clip");
    m_locateAction->setEnabled(false);
    connect(m_locateAction, &QAction::triggered, this, &Bin::slotLocateClip);

    m_reloadAction = addBinAction(QStringLiteral("reload_clip"), i18n("Reload Clip"), QIcon::fromTheme(QStringLiteral("view-refresh")));
    m_reloadAction->setData("reload_clip");
    m_reloadAction->setEnabled(false);
    connect(m_reloadAction, &QAction::triggered, this, &Bin::slotReloadClip);

    m_transcodeAction =
        addBinAction(QStringLiteral("friendly_transcoder"), i18n("Transcode to Edit Friendly Format…"), QIcon::fromTheme(QStringLiteral("edit-copy")));
    m_transcodeAction->setData("transcode_clip");
    m_transcodeAction->setEnabled(false);
    connect(m_transcodeAction, &QAction::triggered, this, &Bin::requestSelectionTranscoding);

    m_insertAtTimecodeAction = addBinAction(QStringLiteral("insert_at_timecode"), i18n("Insert at Timecode"), QIcon::fromTheme(QStringLiteral("")));
    m_insertAtTimecodeAction->setData("insert_at_timecode");
    m_insertAtTimecodeAction->setEnabled(false);
    connect(m_insertAtTimecodeAction, &QAction::triggered, this, &Bin::slotInsertAtTimecode);

    m_replaceAction = addBinAction(QStringLiteral("replace_clip"), i18n("Replace Clip…"), QIcon::fromTheme(QStringLiteral("edit-find-replace")));
    m_replaceAction->setData("replace_clip");
    m_replaceAction->setEnabled(false);
    connect(m_replaceAction, &QAction::triggered, this, &Bin::slotReplaceClip);

    m_replaceInTimelineAction =
        addBinAction(QStringLiteral("replace_in_timeline"), i18n("Replace Clip In Timeline…"), QIcon::fromTheme(QStringLiteral("edit-find-replace")));
    m_replaceInTimelineAction->setData("replace_timeline_clip");
    m_replaceInTimelineAction->setEnabled(false);
    connect(m_replaceInTimelineAction, &QAction::triggered, this, &Bin::slotReplaceClipInTimeline);

    m_duplicateAction = addBinAction(QStringLiteral("duplicate_clip"), i18n("Duplicate Clip"), QIcon::fromTheme(QStringLiteral("edit-copy")));
    m_duplicateAction->setData("duplicate_clip");
    m_duplicateAction->setEnabled(false);
    connect(m_duplicateAction, &QAction::triggered, this, &Bin::slotDuplicateClip);

    m_proxyAction = new QAction(i18n("Proxy Clip"), pCore->window());
    pCore->commands().add(QStringLiteral("proxy_clip"), m_proxyAction);
    m_proxyAction->setData(QStringList() << QString::number(static_cast<int>(AbstractTask::PROXYJOB)));
    m_proxyAction->setCheckable(true);
    m_proxyAction->setChecked(false);
    m_proxyAction->setEnabled(false);

    m_editAction = addBinAction(QStringLiteral("show_clip_properties"), i18n("Clip Properties"), QIcon::fromTheme(QStringLiteral("document-edit")));
    m_editAction->setData("clip_properties");
    m_editAction->setEnabled(false);
    connect(m_editAction, &QAction::triggered, this, static_cast<void (Bin::*)()>(&Bin::slotSwitchClipProperties));

    m_openAction = addBinAction(QStringLiteral("edit_clip"), i18n("Edit Clip"), QIcon::fromTheme(QStringLiteral("document-open")));
    m_openAction->setData("edit_clip");
    m_openAction->setEnabled(false);
    connect(m_openAction, &QAction::triggered, this, &Bin::slotOpenClipExtern);

    m_renameAction = KStandardAction::renameFile(this, SLOT(slotRenameItem()), this);
    m_renameAction->setEnabled(false);
    if (m_itemView) {
        m_renameAction->setShortcutContext(Qt::WidgetWithChildrenShortcut);
    }

    m_deleteAction = addBinAction(QStringLiteral("delete_clip"), i18n("Delete Clip"), QIcon::fromTheme(QStringLiteral("edit-delete")));
    m_deleteAction->setData("delete_clip");
    m_deleteAction->setEnabled(false);
    connect(m_deleteAction, &QAction::triggered, this, &Bin::slotDeleteClip);

    m_sequencesFolderAction =
        addBinAction(QStringLiteral("sequence_folder"), i18n("Default Target Folder for Sequences"), QIcon::fromTheme(QStringLiteral("favorite")));
    m_sequencesFolderAction->setCheckable(true);
    connect(m_sequencesFolderAction, &QAction::triggered, this, &Bin::setDefaultSequenceFolder);

    m_audioCapturesFolderAction =
        addBinAction(QStringLiteral("audioCapture_folder"), i18n("Default Target Folder for Audio Captures"), QIcon::fromTheme(QStringLiteral("favorite")));
    m_audioCapturesFolderAction->setCheckable(true);
    connect(m_audioCapturesFolderAction, &QAction::triggered, this, &Bin::setDefaultAudioCaptureFolder);

    m_createFolderAction = addBinAction(QStringLiteral("create_folder"), i18n("Create Folder"), QIcon::fromTheme(QStringLiteral("folder-new")));
    m_createFolderAction->setWhatsThis(
        xi18nc("@info:whatsthis",
               "Creates a folder in the current position in the project bin. Allows for better organization of source files. Folders can be nested."));
    connect(m_createFolderAction, &QAction::triggered, this, &Bin::slotAddFolder);

    QObject *actionOwner = m_isMainBin ? static_cast<QObject *>(pCore->commands().actionCollection()) : this;
    m_upAction = KStandardAction::up(this, SLOT(slotBack()), actionOwner);

    m_addClipMenu = addClipMenu;
    m_addClipMenu->menuAction()->setText(i18n("Add Clip"));
    m_menu = new MenuModel(this);
    connect(m_menu, &MenuModel::aboutToShow, this, &Bin::updateTimelineOccurrences);

    m_folderContextMenu = new MenuModel(this);
    m_folderContextMenu->addAction(m_openInBin);
    m_folderContextMenu->addSeparator();
    m_folderContextMenu->addAction(m_proxyAction);
    m_folderContextMenu->addSeparator();
    m_folderContextMenu->addAction(m_sequencesFolderAction);
    m_folderContextMenu->addAction(m_audioCapturesFolderAction);
    m_folderContextMenu->addSeparator();
    m_folderContextMenu->addMenu(m_addClipMenu);
    m_folderContextMenu->addAction(m_createFolderAction);
    m_folderContextMenu->addAction(m_renameAction);
    m_folderContextMenu->addSeparator();
    m_folderContextMenu->addAction(m_deleteAction);

    connect(m_folderContextMenu, &MenuModel::aboutToShow, this, &Bin::updateTimelineOccurrences);
}

void Bin::buildPropertiesDock(EditorDock *parentDock)
{
    m_propertiesDock =
        pCore->window()->addDock(i18n("Clip Properties"), QStringLiteral("clip_properties"), EditorWorkspace::surface(m_propertiesPanel), KDDockWidgets::Location_OnLeft, parentDock);
    m_propertiesDock->close();
}

const QString Bin::getDocumentProperty(const QString &key)
{
    return m_doc->getDocumentProperty(key);
}

void Bin::doDisplaySimpleMessage(const QString &text, KMessageWidget::MessageType type)
{
    doDisplayMessage(text, type);
}

void Bin::doDisplayMessage(const QString &text, KMessageWidget::MessageType type, const QList<QAction *> &actions, bool showCloseButton,
                           BinMessage::BinCategory messageCategory)
{
    slotResetInfoMessage();
    m_currentMessage = messageCategory;
    if (m_currentMessage == BinMessage::TimedMessage) {
        m_messageTimer.start();
    } else {
        m_messageTimer.stop();
    }
    QVariantList options;
    for (QAction *action : actions) {
        m_messageActions.append(action);
        options.append(QVariant::fromValue(action));
        connect(action, &QAction::triggered, this, [this, action]() {
            if (m_messageActions.contains(action)) {
                slotResetInfoMessage();
            }
        });
    }
    rootObject()->setProperty("notice", QVariantMap{{QStringLiteral("text"), text},
                                                    {QStringLiteral("actions"), options},
                                                    {QStringLiteral("closable"), showCloseButton || actions.isEmpty()},
                                                    {QStringLiteral("error"), type == KMessageWidget::Error},
                                                    {QStringLiteral("warning"), type == KMessageWidget::Warning},
                                                    {QStringLiteral("positive"), type == KMessageWidget::Positive}});
}

void Bin::doDisplayMessage(const QString &text, KMessageWidget::MessageType type, const QString logInfo)
{
    auto *log = new QAction(i18n("Show log"), this);
    connect(log, &QAction::triggered, this, [this, logInfo]() { Prompt::error(ownerWindow(), logInfo, i18n("Detailed log")); });
    doDisplayMessage(text, type, {log}, false, BinMessage::InformationMessage);
}

void Bin::refreshClip(const QString &id)
{
    if (pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId() == id) {
        if (pCore->monitorManager()->clipMonitorVisible()) {
            pCore->getMonitor(Wunjo::ClipMonitor)->refreshMonitor(true);
        }
    }
}

void Bin::slotCreateProjectClip()
{
    auto *act = qobject_cast<QAction *>(sender());
    if (act == nullptr) {
        // Cannot access triggering action, something is wrong
        qCDebug(WUNJO_LOG) << "// Error in clip creation action";
        return;
    }
    ClipType::ProducerType type = ClipType::ProducerType(act->data().toInt());
    QString parentFolder = getCurrentFolder();
    switch (type) {
    case ClipType::Color:
        ClipCreationDialog::createColorClip(m_doc, parentFolder, m_itemModel, m_readyCallBack, m_suggestedDuration);
        break;
    case ClipType::SlideShow:
        ClipCreationDialog::createSlideshowClip(m_doc->timecode(), parentFolder, m_itemModel, {}, m_readyCallBack);
        break;
    case ClipType::Text:
        ClipCreationDialog::createTitleClip(m_doc, parentFolder, QString(), m_itemModel, m_readyCallBack, m_suggestedDuration);
        break;
    case ClipType::TextTemplate:
        ClipCreationDialog::createTitleTemplateClip(m_doc, parentFolder, m_itemModel, m_readyCallBack, m_suggestedDuration);
        break;
    case ClipType::QText:
        ClipCreationDialog::createQTextClip(parentFolder, this, nullptr, m_readyCallBack, m_suggestedDuration);
        break;
    case ClipType::Animation:
        ClipCreationDialog::createAnimationClip(m_doc, parentFolder, m_readyCallBack, m_suggestedDuration);
        break;
    case ClipType::Timeline:
        buildSequenceClip();
        break;
    default:
        break;
    }
    m_readyCallBack = [](const QString &) {};
    m_suggestedDuration = -1;
    pCore->window()->raiseBin();
}

namespace {
struct SequenceOptions {
    QString name;
    std::pair<int, int> tracks;
};

std::optional<SequenceOptions> chooseSequenceOptions(QWindow *anchor, WunjoDoc *project, const QString &name, int audioTracks, int videoTracks)
{
    QQmlComponent component(Core::sharedQmlEngine());
    component.loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("NewSequenceDialog"));
    const std::unique_ptr<QObject> object(component.createWithInitialProperties({
        {QStringLiteral("initialName"), name},
        {QStringLiteral("initialAudioTracks"), audioTracks == -1 ? WunjoSettings::audiotracks() : audioTracks},
        {QStringLiteral("initialVideoTracks"), videoTracks == -1 ? WunjoSettings::videotracks() : videoTracks},
    }));
    auto *window = qobject_cast<QQuickWindow *>(object.get());
    if (!window) {
        qWarning().noquote() << component.errorString();
        return std::nullopt;
    }

    window->setTransientParent(anchor);
    window->setModality(anchor ? Qt::WindowModal : Qt::ApplicationModal);
    if (anchor) {
        window->setScreen(anchor->screen());
        window->setPosition(anchor->geometry().center() - QPoint(window->width() / 2, window->height() / 2));
        QObject::connect(anchor, &QObject::destroyed, window, &QWindow::close);
    }
    QObject::connect(project, &QObject::destroyed, window, &QWindow::close);
    ProjectDialog::exec(window);
    if (!window->property("accepted").toBool()) {
        return std::nullopt;
    }
    return SequenceOptions{window->property("sequenceName").toString(),
                           {window->property("audioTracks").toInt(), window->property("videoTracks").toInt()}};
}

QString nextSequenceName(WunjoDoc *project)
{
    int sequenceCount = pCore->projectManager()->getTimelinesCount() + 1;
    const QStringList names = project->getSequenceNames();
    QString name = i18n("Sequence %1", sequenceCount);
    while (names.contains(name)) {
        name = i18n("Sequence %1", ++sequenceCount);
    }
    return name;
}

QString sequenceParentFolder(Bin &bin, const std::shared_ptr<ProjectItemModel> &model)
{
    const int defaultFolder = model->defaultSequencesFolder();
    if (defaultFolder >= 0) {
        const QString sequenceFolder = QString::number(defaultFolder);
        if (model->getFolderByBinId(sequenceFolder)) {
            return sequenceFolder;
        }
    }
    return bin.getCurrentFolder();
}
} // namespace

void Bin::buildSequenceClip(int aTracks, int vTracks)
{
    const auto options = chooseSequenceOptions(ownerWindow(), m_doc, nextSequenceName(m_doc), aTracks, vTracks);
    if (options) {
        ClipCreationDialog::createPlaylistClip(options->name, options->tracks, sequenceParentFolder(*this, m_itemModel), m_itemModel);
    }
}

const QString Bin::buildSequenceClipWithUndo(Fun &undo, Fun &redo, int aTracks, int vTracks, QString suggestedName)
{
    const QString name = suggestedName.isEmpty() ? nextSequenceName(m_doc) : suggestedName;
    const auto options = chooseSequenceOptions(ownerWindow(), m_doc, name, aTracks, vTracks);
    if (!options) {
        return {};
    }
    return ClipCreator::createPlaylistClipWithUndo(options->name, options->tracks, sequenceParentFolder(*this, m_itemModel), m_itemModel, undo, redo);
}

void Bin::slotItemDropped(const QStringList ids, const QModelIndex parent, bool dropFromSameSource)
{
    std::shared_ptr<AbstractProjectItem> parentItem;
    if (parent.isValid()) {
        parentItem = m_itemModel->getBinItemByIndex(parent);
        parentItem = parentItem->getEnclosingFolder(false);
    } else {
        parentItem = m_itemModel->getRootFolder();
    }
    auto *moveCommand = new QUndoCommand();
    moveCommand->setText(i18np("Move Clip", "Move Clips", ids.count()));
    QStringList folderIds;
    QMap<QString, std::pair<QString, QString>> idsMap;
    for (const QString &id : ids) {
        if (id.contains(QLatin1Char('/'))) {
            // trying to move clip zone, not allowed. Ignore
            continue;
        }
        if (id.startsWith(QLatin1Char('#'))) {
            // moving a folder, keep it for later
            folderIds << id;
            continue;
        }
        std::shared_ptr<ProjectClip> currentItem = m_itemModel->getClipByBinID(id);
        if (!currentItem) {
            continue;
        }
        std::shared_ptr<AbstractProjectItem> currentParent = currentItem->parent();
        if (currentParent != parentItem) {
            // Item was dropped on a different folder
            idsMap.insert(id, {parentItem->clipId(), currentParent->clipId()});
        }
    }
    if (idsMap.count() > 0) {
        new MoveBinClipCommand(this, idsMap, moveCommand, dropFromSameSource);
    }

    if (!folderIds.isEmpty()) {
        for (QString id : std::as_const(folderIds)) {
            id.remove(0, 1);
            std::shared_ptr<ProjectFolder> currentItem = m_itemModel->getFolderByBinId(id);
            if (!currentItem || currentItem == parentItem) {
                continue;
            }
            std::shared_ptr<AbstractProjectItem> currentParent = currentItem->parent();
            if (currentParent != parentItem) {
                // Item was dropped on a different folder
                new MoveBinFolderCommand(this, id, currentParent->clipId(), parentItem->clipId(), moveCommand);
            }
        }
    }
    if (moveCommand->childCount() == 0) {
        pCore->displayMessage(i18n("No valid clip to insert"), MessageType::ErrorMessage, 500);
    } else {
        m_doc->commandStack()->push(moveCommand);
    }
}

void Bin::slotAddEffect(std::vector<QString> ids, const QStringList &effectData)
{
    if (ids.size() == 0) {
        // Apply effect to all selected clips
        ids = selectedClipsIds(false, true);
    }
    if (ids.size() == 0) {
        pCore->displayMessage(i18n("Select a clip to apply an effect"), MessageType::ErrorMessage, 500);
    }
    doPasteEffect(ids, effectData);
}

void Bin::slotEffectDropped(const QStringList &effectData, const QModelIndex &parent)
{
    if (parent.isValid()) {
        std::shared_ptr<AbstractProjectItem> parentItem = m_itemModel->getBinItemByIndex(parent);
        if (parentItem->itemType() == AbstractProjectItem::SubClipItem || parentItem->itemType() == AbstractProjectItem::SubSequenceItem) {
            // effect only supported on clip items
            parentItem = std::static_pointer_cast<ProjectSubClip>(parentItem)->getMasterClip();
        }
        std::vector<QString> ids = selectedClipsIds(false, true);
        const QString droppedId = parentItem->clipId();
        if (ids.size() > 1 && std::find(ids.begin(), ids.end(), droppedId) != ids.end()) {
            if (effectData.count() == 6) {
                if (effectData.at(5).toInt() == 1) {
                    // Single target drag
                    ids = {droppedId};
                }
            }
        } else {
            ids = {droppedId};
        }
        int row = 0;
        QModelIndex parentIndex;
        if (parentItem->itemType() == AbstractProjectItem::ClipItem) {
            // effect only supported on clip items
            row = parent.row();
            parentIndex = parent.parent();
        }
        bool res = doPasteEffect(ids, effectData);
        if (!res) {
            pCore->displayMessage(i18n("Cannot add effect to clip"), MessageType::ErrorMessage);
        } else {
            const QModelIndexList indexes = m_proxyModel->selectionModel()->selectedIndexes();
            for (auto &ix : indexes) {
                if (m_proxyModel->mapToSource(ix) == parent) {
                    // Clip is already selected, nothing to do
                    return;
                }
            }
            setCurrent(parentItem);
            m_proxyModel->selectionModel()->clearSelection();
            const QModelIndex id = m_itemModel->index(row, 0, parentIndex);
            const QModelIndex id2 = m_itemModel->index(row, m_itemModel->columnCount() - 1, parentIndex);
            if (id.isValid() && id2.isValid()) {
                m_proxyModel->selectionModel()->select(QItemSelection(m_proxyModel->mapFromSource(id), m_proxyModel->mapFromSource(id2)),
                                                       QItemSelectionModel::Select);
            }
        }
    }
}

bool Bin::doPasteEffect(std::vector<QString> ids, const QStringList &effectData)
{
    bool res = true;
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };
    QList<std::shared_ptr<ProjectClip>> clipList;
    for (auto &id : ids) {
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getItemByBinId(id);
        if (!item) {
            continue;
        }
        std::shared_ptr<ProjectClip> clip = nullptr;
        switch (item->itemType()) {
        case AbstractProjectItem::ClipItem: {
            clip = std::static_pointer_cast<ProjectClip>(item);
            break;
        }
        case AbstractProjectItem::SubClipItem: {
            std::shared_ptr<ProjectSubClip> subClip = std::static_pointer_cast<ProjectSubClip>(item);
            if (subClip) {
                clip = subClip->getMasterClip();
            }
        } break;
        case AbstractProjectItem::FolderItem: {
            std::shared_ptr<ProjectFolder> folder = std::static_pointer_cast<ProjectFolder>(item);
            if (folder) {
                QList<std::shared_ptr<ProjectClip>> children = folder->childClips();
                for (auto &c : children) {
                    if (!clipList.contains(c)) {
                        clipList << c;
                    }
                }
            }
        } break;
        default:
            break;
        }
        if (clip && !clipList.contains(clip)) {
            clipList << clip;
        }
    }
    if (effectData.count() == 6) {
        // Paste effect from another stack
        std::shared_ptr<EffectStackModel> sourceStack = pCore->getItemEffectStack(QUuid(effectData.at(4)), effectData.at(1).toInt(), effectData.at(2).toInt());
        for (auto &c : clipList) {
            res = res && c->copyEffectWithUndo(sourceStack, effectData.at(3).toInt(), undo, redo);
        }
    } else {
        for (auto &c : clipList) {
            res = res && c->getEffectStack()->appendEffectWithUndo(effectData.constFirst(), undo, redo).first;
        }
    }
    if (res) {
        pCore->pushUndo(undo, redo, i18n("Paste effect"));
    }
    return res;
}

void Bin::slotTagDropped(const QString &tag, const QModelIndex &parent)
{
    if (parent.isValid()) {
        std::shared_ptr<AbstractProjectItem> parentItem = m_itemModel->getBinItemByIndex(parent);
        if (parentItem->itemType() == AbstractProjectItem::ClipItem || parentItem->itemType() == AbstractProjectItem::SubClipItem) {
            if (parentItem->itemType() == AbstractProjectItem::SubClipItem) {
                qDebug() << "TAG DROPPED ON CLIPZOINE\n\n!!!!!!!!!!!!!!!";
            }
            // effect only supported on clip/subclip items
            QString currentTag = parentItem->tags();
            QMap<QString, QString> oldProps;
            oldProps.insert(QStringLiteral("wunjo:tags"), currentTag);
            QMap<QString, QString> newProps;
            if (currentTag.isEmpty()) {
                currentTag = tag;
            } else if (!currentTag.contains(tag)) {
                currentTag.append(QStringLiteral(";") + tag);
            }
            newProps.insert(QStringLiteral("wunjo:tags"), currentTag);
            slotEditClipCommand(parentItem->clipId(), oldProps, newProps);
            return;
        }
        if (parentItem->itemType() == AbstractProjectItem::FolderItem) {
            QList<QString> allClips;
            QList<std::shared_ptr<ProjectClip>> children = std::static_pointer_cast<ProjectFolder>(parentItem)->childClips();
            for (auto &clp : children) {
                allClips << clp->clipId();
            }
            editTags(allClips, tag, true);
            return;
        }
    }
    pCore->displayMessage(i18n("Select a clip to add a tag"), MessageType::ErrorMessage);
}

void Bin::switchTag(const QString &tag, bool add)
{
    const QModelIndexList indexes = m_proxyModel->selectionModel()->selectedIndexes();
    if (indexes.isEmpty()) {
        pCore->displayMessage(i18n("Select a clip to add a tag"), MessageType::ErrorMessage);
    }
    // Check for folders
    QList<QString> allClips;
    for (const QModelIndex &ix : indexes) {
        if (!ix.isValid() || ix.column() != 0) {
            continue;
        }
        std::shared_ptr<AbstractProjectItem> parentItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
        if (parentItem->itemType() == AbstractProjectItem::FolderItem) {
            QList<std::shared_ptr<ProjectClip>> children = std::static_pointer_cast<ProjectFolder>(parentItem)->childClips();
            for (auto &clp : children) {
                allClips << clp->clipId();
            }
        } else {
            allClips << parentItem->clipId();
        }
    }
    editTags(allClips, tag, add);
}

void Bin::updateTags(const QMap<int, QStringList> &previousTags, const QMap<int, QStringList> &tags)
{
    Fun undo = [this, previousTags, tags]() {
        m_tagsWidget->rebuildTags(previousTags);
        rebuildFilters(previousTags.size());
        pCore->updateProjectTags(tags.size(), previousTags);
        return true;
    };
    Fun redo = [this, previousTags, tags]() {
        m_tagsWidget->rebuildTags(tags);
        rebuildFilters(tags.size());
        pCore->updateProjectTags(previousTags.size(), tags);
        return true;
    };
    // Check if some tags were removed
    const QList<QStringList> previous = previousTags.values();
    const QList<QStringList> updated = tags.values();
    QStringList deletedTags;
    QMap<QString, QString> modifiedTags;
    for (auto p : previous) {
        bool tagExists = false;
        for (auto n : updated) {
            if (n.first() == p.first()) {
                // Tag still exists
                if (n.at(1) != p.at(1)) {
                    // Tag color has changed
                    modifiedTags.insert(p.at(1), n.at(1));
                }
                tagExists = true;
                break;
            }
        }
        if (!tagExists) {
            // Tag was removed
            deletedTags << p.at(1);
        }
    }
    if (!deletedTags.isEmpty()) {
        // Remove tag from clips
        for (auto &t : deletedTags) {
            // Find clips with the tag
            const QList<QString> clips = getAllClipsWithTag(t);
            Fun update_tags_redo = [this, clips, t]() {
                for (auto &cid : clips) {
                    std::shared_ptr<ProjectClip> clip = getBinClip(cid);
                    if (clip) {
                        QString tags = clip->tags();
                        QStringList tagsList = tags.split(QLatin1Char(';'));
                        tagsList.removeAll(t);
                        QMap<QString, QString> props;
                        props.insert(QStringLiteral("wunjo:tags"), tagsList.join(QLatin1Char(';')));
                        slotUpdateClipProperties(cid, props, false);
                    }
                }
                return true;
            };
            Fun update_tags_undo = [this, clips, t]() {
                for (auto &cid : clips) {
                    std::shared_ptr<ProjectClip> clip = getBinClip(cid);
                    if (clip) {
                        QString tags = clip->tags();
                        QStringList tagsList = tags.split(QLatin1Char(';'));
                        if (!tagsList.contains(t)) {
                            tagsList << t;
                        }
                        QMap<QString, QString> props;
                        props.insert(QStringLiteral("wunjo:tags"), tagsList.join(QLatin1Char(';')));
                        slotUpdateClipProperties(cid, props, false);
                    }
                }
                return true;
            };
            UPDATE_UNDO_REDO(update_tags_redo, update_tags_undo, undo, redo);
        }
    }
    if (!modifiedTags.isEmpty()) {
        // Replace tag in clips
        QMapIterator<QString, QString> i(modifiedTags);
        while (i.hasNext()) {
            // Find clips with the tag
            i.next();
            const QList<QString> clips = getAllClipsWithTag(i.key());
            Fun update_tags_redo = [this, clips, previous = i.key(), updated = i.value()]() {
                for (auto &cid : clips) {
                    std::shared_ptr<ProjectClip> clip = getBinClip(cid);
                    if (clip) {
                        QString tags = clip->tags();
                        QStringList tagsList = tags.split(QLatin1Char(';'));
                        tagsList.removeAll(previous);
                        tagsList << updated;
                        QMap<QString, QString> props;
                        props.insert(QStringLiteral("wunjo:tags"), tagsList.join(QLatin1Char(';')));
                        slotUpdateClipProperties(cid, props, false);
                    }
                }
                return true;
            };
            Fun update_tags_undo = [this, clips, previous = i.key(), updated = i.value()]() {
                for (auto &cid : clips) {
                    std::shared_ptr<ProjectClip> clip = getBinClip(cid);
                    if (clip) {
                        QString tags = clip->tags();
                        QStringList tagsList = tags.split(QLatin1Char(';'));
                        tagsList.removeAll(updated);
                        if (!tagsList.contains(previous)) {
                            tagsList << previous;
                        }
                        QMap<QString, QString> props;
                        props.insert(QStringLiteral("wunjo:tags"), tagsList.join(QLatin1Char(';')));
                        slotUpdateClipProperties(cid, props, false);
                    }
                }
                return true;
            };
            UPDATE_UNDO_REDO(update_tags_redo, update_tags_undo, undo, redo);
        }
    }
    redo();
    pCore->pushUndo(undo, redo, i18n("Edit Tags"));
}

const QList<QString> Bin::getAllClipsWithTag(const QString &tag)
{
    QList<QString> list;
    QList<std::shared_ptr<ProjectClip>> allClipIds = m_itemModel->getRootFolder()->childClips();
    for (const auto &clip : std::as_const(allClipIds)) {
        if (clip->tags().contains(tag)) {
            list << clip->clipId();
        }
    }
    return list;
}

const QList<std::shared_ptr<MarkerListModel>> Bin::getAllClipsMarkers()
{
    QList<std::shared_ptr<MarkerListModel>> list;
    QList<std::shared_ptr<ProjectClip>> allClipIds = m_itemModel->getRootFolder()->childClips();
    for (const auto &clip : std::as_const(allClipIds)) {
        list << clip->getMarkerModel();
    }
    return list;
}

void Bin::editTags(const QList<QString> &allClips, const QString &tag, bool add)
{
    for (const QString &id : allClips) {
        std::shared_ptr<AbstractProjectItem> clip = m_itemModel->getItemByBinId(id);
        if (clip) {
            // effect only supported on clip/subclip items
            QString currentTag = clip->tags();
            QMap<QString, QString> oldProps;
            oldProps.insert(QStringLiteral("wunjo:tags"), currentTag);
            QMap<QString, QString> newProps;
            if (add) {
                if (currentTag.isEmpty()) {
                    currentTag = tag;
                } else if (!currentTag.contains(tag)) {
                    currentTag.append(QStringLiteral(";") + tag);
                }
                newProps.insert(QStringLiteral("wunjo:tags"), currentTag);
            } else {
                QStringList tags = currentTag.split(QLatin1Char(';'));
                tags.removeAll(tag);
                newProps.insert(QStringLiteral("wunjo:tags"), tags.join(QLatin1Char(';')));
            }
            slotEditClipCommand(id, oldProps, newProps);
        }
    }
}

void Bin::showItemEffectStack(ObjectId owner)
{
    Q_ASSERT(owner.type == WunjoObjectType::BinClip);
    const QString id = QString::number(owner.itemId);
    std::shared_ptr<ProjectClip> item = m_itemModel->getClipByBinID(id);
    editMasterEffect(item);
}

void Bin::editMasterEffect(const std::shared_ptr<AbstractProjectItem> &clip)
{
    if (m_gainedFocus) {
        // Widget just gained focus, updating stack is managed in the eventfilter event, not from item
        return;
    }
    if (clip) {
        if (pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId() != clip->clipId()) {
            setCurrent(clip);
        }
        if (clip->itemType() == AbstractProjectItem::ClipItem) {
            std::shared_ptr<ProjectClip> clp = std::static_pointer_cast<ProjectClip>(clip);
            Q_EMIT pCore->requestShowBinEffectStack(clp->clipName(), clp->m_effectStack, clp->getFrameSize(), false);
            return;
        }
        if (clip->itemType() == AbstractProjectItem::SubClipItem) {
            if (auto ptr = clip->parentItem().lock()) {
                std::shared_ptr<ProjectClip> clp = std::static_pointer_cast<ProjectClip>(ptr);
                Q_EMIT pCore->requestShowBinEffectStack(clp->clipName(), clp->m_effectStack, clp->getFrameSize(), false);
            }
            return;
        }
    }
    Q_EMIT pCore->requestShowBinEffectStack(QString(), nullptr, QSize(), false);
}

void Bin::slotGotFocus()
{
    m_gainedFocus = true;
    pCore->lastActiveBin = dockName();
}

void Bin::blockBin(bool block)
{
    m_proxyModel->selectionModel()->blockSignals(block);
}

void Bin::doMoveClips(QMap<QString, std::pair<QString, QString>> ids, bool redo, bool dropFromSameSource)
{
    const QString clipId = pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId();
    // Don't update selection in all bins while moving clips
    if (pCore->window()) {
        pCore->window()->blockBins(true);
    }
    QMapIterator<QString, std::pair<QString, QString>> i(ids);
    qDebug() << ":::: MOVING CLIPS: " << ids.count();
    while (i.hasNext()) {
        i.next();
        std::shared_ptr<ProjectClip> currentItem = m_itemModel->getClipByBinID(i.key());
        if (!currentItem) {
            continue;
        }
        std::shared_ptr<ProjectFolder> newParent = m_itemModel->getFolderByBinId(redo ? i.value().first : i.value().second);
        if (newParent) {
            currentItem->changeParent(newParent);
        }
    }
    if (pCore->window()) {
        pCore->window()->blockBins(false);
    }
    if (dropFromSameSource && !clipId.isEmpty()) {
        selectClipById(clipId);
    }
}

void Bin::doMoveFolder(const QString &id, const QString &newParentId)
{
    std::shared_ptr<ProjectFolder> currentItem = m_itemModel->getFolderByBinId(id);
    std::shared_ptr<AbstractProjectItem> currentParent = currentItem->parent();
    std::shared_ptr<ProjectFolder> newParent = m_itemModel->getFolderByBinId(newParentId);
    currentParent->removeChild(currentItem);
    currentItem->changeParent(newParent);
}

void Bin::droppedUrls(const QList<QUrl> &urls, const QString &folderInfo)
{
    QModelIndex current;
    if (folderInfo.isEmpty()) {
        current = m_proxyModel->mapToSource(m_proxyModel->selectionModel()->currentIndex());
    } else {
        // get index for folder
        std::shared_ptr<ProjectFolder> folder = m_itemModel->getFolderByBinId(folderInfo);
        if (!folder) {
            folder = m_itemModel->getRootFolder();
        }
        current = m_itemModel->getIndexFromItem(folder);
    }
    slotUrlsDropped(urls, current);
}

const QString Bin::slotAddClipToProject(const QUrl &url)
{
    QList<QUrl> urls;
    urls << url;
    QModelIndex current = m_proxyModel->mapToSource(m_proxyModel->selectionModel()->currentIndex());
    return slotUrlsDropped(urls, current);
}

const QString Bin::slotUrlsDropped(const QList<QUrl> urls, const QModelIndex parent)
{
    QString parentFolder = m_itemModel->getRootFolder()->clipId();
    if (parent.isValid()) {
        // Check if drop occurred on a folder
        std::shared_ptr<AbstractProjectItem> parentItem = m_itemModel->getBinItemByIndex(parent);
        while (parentItem->itemType() != AbstractProjectItem::FolderItem) {
            parentItem = parentItem->parent();
        }
        // Never drop in the sequences folder
        if (parentItem->clipId() != QString::number(m_itemModel->defaultSequencesFolder())) {
            parentFolder = parentItem->clipId();
        }
    }
    QList<QUrl> media = urls;
    if (auto *scenes = SceneWorkspace::current()) {
        QList<QUrl> sources;
        media.removeIf([&](const QUrl &url) {
            if (!scenes->accepts(url)) {
                return false;
            }
            sources.append(url);
            return true;
        });
        if (!sources.isEmpty()) {
            scenes->importFiles(sources);
        }
    }
    const QString id = media.isEmpty() ? QString() : ClipCreator::createClipsFromList(media, true, parentFolder, m_itemModel, m_readyCallBack);
    m_readyCallBack = [](const QString &) {};
    if (!id.isEmpty()) {
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getItemByBinId(id);
        if (item) {
            QModelIndex ix = m_itemModel->getIndexFromItem(item);
            m_itemView->scrollTo(m_proxyModel->mapFromSource(ix));
        }
    }
    return id;
}

void Bin::slotExpandUrl(/*const ItemInfo &info,*/ const QString &url, QUndoCommand *command)
{
    // Q_UNUSED(info)
    Q_UNUSED(url)
    Q_UNUSED(command)
    // TODO reimplement this
    /*
    // Create folder to hold imported clips
    QString folderName = QFileInfo(url).fileName().section(QLatin1Char('.'), 0, 0);
    QString folderId = QString::number(getFreeFolderId());
    new AddBinFolderCommand(this, folderId, folderName.isEmpty() ? i18n("Folder") : folderName, m_itemModel->getRootFolder()->clipId(), false, command);

    // Parse playlist clips
    QDomDocument doc;
    QFile file(url);
    doc.setContent(&file, false); //TODO: use Xml::docContentFromFile
    file.close();
    bool invalid = false;
    if (doc.documentElement().isNull()) {
        invalid = true;
    }
    QDomNodeList producers = doc.documentElement().elementsByTagName(QStringLiteral("producer"));
    QDomNodeList tracks = doc.documentElement().elementsByTagName(QStringLiteral("track"));
    if (invalid || producers.isEmpty()) {
        doDisplayMessage(i18n("Playlist clip %1 is invalid.", QFileInfo(url).fileName()), KMessageWidget::Warning);
        delete command;
        return;
    }
    if (tracks.count() > pCore->projectManager()->currentTimeline()->visibleTracksCount() + 1) {
        doDisplayMessage(
            i18n("Playlist clip %1 has too many tracks (%2) to be imported. Add new tracks to your project.", QFileInfo(url).fileName(), tracks.count()),
            KMessageWidget::Warning);
        delete command;
        return;
    }
    // Maps playlist producer IDs to (project) bin producer IDs.
    QMap<QString, QString> idMap;
    // Maps hash IDs to (project) first playlist producer instance ID. This is
    // necessary to detect duplicate producer serializations produced by MLT.
    // This covers, for instance, images and titles.
    QMap<QString, QString> hashToIdMap;
    QDir mltRoot(doc.documentElement().attribute(QStringLiteral("root")));
    for (int i = 0; i < producers.count(); i++) {
        QDomElement prod = producers.at(i).toElement();
        QString originalId = prod.attribute(QStringLiteral("id"));
        // track producer
        if (originalId.contains(QLatin1Char('_'))) {
            originalId = originalId.section(QLatin1Char('_'), 0, 0);
        }
        // slowmotion producer
        if (originalId.contains(QLatin1Char(':'))) {
            originalId = originalId.section(QLatin1Char(':'), 1, 1);
        }

        // We already have seen and mapped this producer.
        if (idMap.contains(originalId)) {
            continue;
        }

        // Check for duplicate producers, based on hash value of producer.
        // Be careful as to the wunjo:file_hash! It is not unique for
        // title clips, nor color clips. Also not sure about image sequences.
        // So we use mlt service-specific hashes to identify duplicate producers.
        QString hash;
        QString mltService = Xml::getXmlProperty(prod, QStringLiteral("mlt_service"));
        if (mltService == QLatin1String("pixbuf") || mltService == QLatin1String("qimage") || mltService == QLatin1String("kdenlivetitle") ||
            mltService == QLatin1String("color") || mltService == QLatin1String("colour")) {
            hash = mltService + QLatin1Char(':') + Xml::getXmlProperty(prod, QStringLiteral("wunjo:clipname")) + QLatin1Char(':') +
                   Xml::getXmlProperty(prod, QStringLiteral("wunjo:folderid")) + QLatin1Char(':');
            if (mltService == QLatin1String("kdenlivetitle")) {
                // Calculate hash based on title contents.
                hash.append(
                    QString(QCryptographicHash::hash(Xml::getXmlProperty(prod, QStringLiteral("xmldata")).toUtf8(), QCryptographicHash::Md5).toHex()));
            } else if (mltService == QLatin1String("pixbuf") || mltService == QLatin1String("qimage") || mltService == QLatin1String("color") ||
                       mltService == QLatin1String("colour")) {
                hash.append(Xml::getXmlProperty(prod, QStringLiteral("resource")));
            }

            QString singletonId = hashToIdMap.value(hash, QString());
            if (singletonId.length() != 0) {
                // map duplicate producer ID to single bin clip producer ID.
                qCDebug(WUNJO_LOG) << "found duplicate producer:" << hash << ", reusing newID:" << singletonId;
                idMap.insert(originalId, singletonId);
                continue;
            }
        }

        // First occurrence of a producer, so allocate new bin clip producer ID.
        QString newId = QString::number(getFreeClipId());
        idMap.insert(originalId, newId);
        qCDebug(WUNJO_LOG) << "originalId: " << originalId << ", newId: " << newId;

        // Ensure to register new bin clip producer ID in hash hashmap for
        // those clips that MLT likes to serialize multiple times. This is
        // indicated by having a hash "value" unqual "". See also above.
        if (hash.length() != 0) {
            hashToIdMap.insert(hash, newId);
        }

        // Add clip
        QDomElement clone = prod.cloneNode(true).toElement();
        EffectsList::setProperty(clone, QStringLiteral("wunjo:folderid"), folderId);
        // Do we have a producer that uses a resource property that contains a path?
        if (mltService == QLatin1String("avformat-novalidate") // av clip
            || mltService == QLatin1String("avformat")         // av clip
            || mltService == QLatin1String("pixbuf")           // image (sequence) clip
            || mltService == QLatin1String("qimage")           // image (sequence) clip
            || mltService == QLatin1String("xml")              // MLT playlist clip, someone likes recursion :)
            ) {
            // Make sure to correctly resolve relative resource paths based on
            // the playlist's root, not on this project's root
            QString resource = Xml::getXmlProperty(clone, QStringLiteral("resource"));
            if (QFileInfo(resource).isRelative()) {
                QFileInfo rootedResource(mltRoot, resource);
                qCDebug(WUNJO_LOG) << "fixed resource path for producer, newId:" << newId << "resource:" << rootedResource.absoluteFilePath();
                EffectsList::setProperty(clone, QStringLiteral("resource"), rootedResource.absoluteFilePath());
            }
        }

        ClipCreationDialog::createClipsCommand(this, clone, newId, command);
    }
    pCore->projectManager()->currentTimeline()->importPlaylist(info, idMap, doc, command);
    */
}

void Bin::slotItemEdited(const QModelIndex &ix, const QModelIndex &, const QVector<int> &roles)
{
    if (ix.isValid() && roles.contains(AbstractProjectItem::DataName)) {
        // Clip renamed
        std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(ix);
        auto clip = std::static_pointer_cast<ProjectClip>(item);
        if (clip) {
            Q_EMIT clipNameChanged(clip->AbstractProjectItem::clipId().toInt(), clip->clipName());
        }
    }
}

void Bin::renameSubClipCommand(const QString &id, const QString &newName, const QString &oldName, int in, int out)
{
    auto *command = new RenameBinSubClipCommand(this, id, newName, oldName, in, out);
    m_doc->commandStack()->push(command);
}

void Bin::renameSubClip(const QString &id, const QString &newName, int in, int out)
{
    std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(id);
    if (!clip) {
        return;
    }
    std::shared_ptr<ProjectSubClip> sub = clip->getSubClip(in, out);
    if (!sub) {
        return;
    }
    sub->setName(newName.isEmpty() ? i18n("Unnamed") : newName);
    clip->updateZones();
    Q_EMIT itemUpdated(sub);
}

void Bin::slotStartFilterJob(/*const ItemInfo &info, */ const QString &id, QMap<QString, QString> &filterParams, QMap<QString, QString> &consumerParams,
                             QMap<QString, QString> &extraParams)
{
    // Q_UNUSED(info)
    Q_UNUSED(id)
    Q_UNUSED(filterParams)
    Q_UNUSED(consumerParams)
    Q_UNUSED(extraParams)
    // TODO refac
    /*
    std::shared_ptr<ProjectClip> clip = getBinClip(id);
    if (!clip) {
        return;
    }

    QMap<QString, QString> producerParams = QMap<QString, QString>();
    producerParams.insert(QStringLiteral("producer"), clip->url());
    if (info.cropDuration != GenTime()) {
        producerParams.insert(QStringLiteral("in"), QString::number((int)info.cropStart.frames(pCore->getCurrentFps())));
        producerParams.insert(QStringLiteral("out"), QString::number((int)(info.cropStart + info.cropDuration).frames(pCore->getCurrentFps())));
        extraParams.insert(QStringLiteral("clipStartPos"), QString::number((int)info.startPos.frames(pCore->getCurrentFps())));
        extraParams.insert(QStringLiteral("clipTrack"), QString::number(info.track));
    } else {
        // We want to process whole clip
        producerParams.insert(QStringLiteral("in"), QString::number(0));
        producerParams.insert(QStringLiteral("out"), QString::number(-1));
    }
    */
}

void Bin::focusBinView()
{
    if (pCore->currentDoc() == nullptr || pCore->currentDoc()->closing) {
        // Don't focus item if we are closing...
        return;
    }
    if (m_itemView) {
        m_itemView->focusPanel();
        std::shared_ptr<ProjectClip> currentItem = getFirstSelectedClip();
        editMasterEffect(currentItem);
    } else {
        focusPanel();
    }
}

void Bin::slotOpenClipExtern()
{
    std::shared_ptr<ProjectClip> clip = getFirstSelectedClip();
    if (!clip) {
        return;
    }
    const auto scene = MotionWorkspace::sceneIdFromMedia(clip->url());
    if (!scene.isEmpty()) {
        MotionWorkspace::current()->show(scene);
        return;
    }
    QString errorString;
    switch (clip->clipType()) {
    case ClipType::Text:
    case ClipType::TextTemplate:
        showTitleWidget(clip);
        break;
    case ClipType::Image: {
        if (pCore->packageType() != LinuxPackageType::Flatpak && WunjoSettings::defaultimageapp().isEmpty()) {
            QUrl url = FilePicker::openUrl(i18n("Enter path for your image editing application"), {}, {});
            if (!url.isEmpty()) {
                WunjoSettings::setDefaultimageapp(url.toLocalFile());
                WunjoSettingsDialog *d = WunjoSettingsDialog::instance();
                if (d) {
                    d->updateExternalApps();
                }
            }
        }
        if (pCore->packageType() == LinuxPackageType::Flatpak || !WunjoSettings::defaultimageapp().isEmpty()) {
            errorString = pCore->openExternalApp(WunjoSettings::defaultimageapp(), {clip->url()}, ClipType::Image);
        } else {
            Prompt::error(nullptr, i18n("Please set a default application to open image files"));
        }
    } break;
    case ClipType::Audio: {
        if (pCore->packageType() != LinuxPackageType::Flatpak && WunjoSettings::defaultaudioapp().isEmpty()) {
            QUrl url = FilePicker::openUrl(i18n("Enter path for your audio editing application"), {}, {});
            if (!url.isEmpty()) {
                WunjoSettings::setDefaultaudioapp(url.toLocalFile());
                WunjoSettingsDialog *d = WunjoSettingsDialog::instance();
                if (d) {
                    d->updateExternalApps();
                }
            }
        }
        if (pCore->packageType() == LinuxPackageType::Flatpak || !WunjoSettings::defaultaudioapp().isEmpty()) {
            errorString = pCore->openExternalApp(WunjoSettings::defaultaudioapp(), {clip->url()}, ClipType::Audio);
        } else {
            Prompt::error(nullptr, i18n("Please set a default application to open audio files"));
        }
    } break;
    case ClipType::AV:
        [[fallthrough]];
    case ClipType::Video: {
        if (WunjoSettings::defaultvideoapp().isEmpty()) {
            QUrl url = FilePicker::openUrl(i18n("Enter path for your video editing application"), {}, {});
            if (!url.isEmpty()) {
                WunjoSettings::setDefaultvideoapp(url.toLocalFile());
                WunjoSettingsDialog *d = WunjoSettingsDialog::instance();
                if (d) {
                    d->updateExternalApps();
                }
            }
        }
        if (!WunjoSettings::defaultvideoapp().isEmpty()) {
            errorString = pCore->openExternalApp(WunjoSettings::defaultvideoapp(), {clip->url()}, ClipType::Video);
        } else {
            Prompt::error(nullptr, i18n("Please set a default application to open video files"));
        }
    } break;
    case ClipType::Animation: {
        GlaxnimateLauncher::instance().openFile(clip->url());
    } break;
    default:
        break;
    }
    if (!errorString.isEmpty()) {
        Prompt::error(nullptr, i18n("Cannot open file %1", clip->url()), {}, errorString);
    }
}

// TODO: move title editing into a better place...
void Bin::showTitleWidget(const std::shared_ptr<ProjectClip> &clip, int timelineClipId, const QUuid &sequenceUuid)
{
    QString path = clip->getProducerProperty(QStringLiteral("resource"));
    TitleEditor editor(m_doc->projectDataFolder() + QStringLiteral("/titles"), pCore->monitorManager()->projectMonitor());
    QDomDocument doc;
    QString xmldata = clip->getProducerProperty(QStringLiteral("xmldata"));
    if (xmldata.isEmpty() && QFile::exists(path)) {
        if (!Xml::docContentFromFile(doc, path, false)) {
            return;
        }
    } else {
        doc.setContent(xmldata);
    }
    if (!editor.setXml(path, doc)) {
        pCore->displayMessage(i18n("Cannot open title clip"), ErrorMessage);
        return;
    }
    const auto clips = clip->timelineInstances();
    pCore->temporaryUnplug(clips, true);
    const auto res = editor.exec(ownerWindow(), true, timelineClipId != -1);
    pCore->temporaryUnplug(clips, false);
    if (res == TitleEditor::Accepted) {
        QMap<QString, QString> newprops;
        newprops.insert(QStringLiteral("xmldata"), editor.xml().toString());
        if (editor.duration() != clip->duration().frames(pCore->getCurrentFps())) {
            // duration changed, we need to update duration
            newprops.insert(QStringLiteral("out"), clip->framesToTime(editor.duration() - 1));
            int currentLength = clip->getProducerDuration();
            if (currentLength != editor.duration()) {
                newprops.insert(QStringLiteral("wunjo:duration"), clip->framesToTime(editor.duration()));
            }
        }
        if (clip->clipName().contains(i18n("(copy)"))) {
            // We edited a duplicated title clip, update name from new content text
            newprops.insert(QStringLiteral("wunjo:clipname"), editor.titleSuggest());
        }
        if (!path.isEmpty()) {
            newprops.insert(QStringLiteral("resource"), QString());
        }
        QMap<QString, QString> previousProps = clip->currentProperties(newprops);
        // trigger producer reload
        newprops.insert(QStringLiteral("force_reload"), QStringLiteral("1"));
        previousProps.insert(QStringLiteral("force_reload"), QStringLiteral("1"));

        slotEditClipCommand(clip->AbstractProjectItem::clipId(), previousProps, newprops);
        // when edit is triggered from the timeline, project monitor refresh is necessary after an edit is made
        pCore->refreshProjectMonitorOnce();
    } else if (res == TitleEditor::NewClip) {
        if (!editor.replaceTimeline()) timelineClipId = -1;
        // Ready, create clip xml
        std::unordered_map<QString, QString> properties;
        properties[QStringLiteral("xmldata")] = editor.xml().toString();
        QString titleSuggestion = editor.titleSuggest();
        // If the title was opened for editing from a timeline clip, offer to replace that timeline
        // clip with the newly created title as well (BUG: 498136).
        const QString originalBinId = clip->AbstractProjectItem::clipId();
        ClipCreator::createTitleClip(properties, editor.duration(), titleSuggestion.isEmpty() ? i18n("Title clip") : titleSuggestion, clip->parent()->clipId(),
                                     m_itemModel, [this, timelineClipId, sequenceUuid, originalBinId](const QString &newBinId) {
                                         if (timelineClipId == -1 || newBinId.isEmpty() || newBinId == QLatin1String("-1")) {
                                             // Edited from the Project Bin (not the timeline): keep previous behavior, no replacement.
                                             return;
                                         }
                                         std::shared_ptr<TimelineItemModel> timeline = m_doc->getTimeline(sequenceUuid);
                                         if (!timeline) {
                                             return;
                                         }
                                         std::shared_ptr<ProjectClip> newClip = m_itemModel->getClipByBinID(newBinId);
                                         const int maxDuration = newClip ? newClip->frameDuration() : 0;
                                         // Re-point only the single edited timeline clip; preserves position, in/out, effects; undoable.
                                         timeline->processTimelineReplacement({timelineClipId}, originalBinId, newBinId, maxDuration, false, true);
                                     });
    }
}

void Bin::slotResetInfoMessage()
{
    m_currentMessage = BinMessage::BinCategory::NoMessage;
    m_messageTimer.stop();
    if (rootObject()) {
        rootObject()->setProperty("notice", QVariantMap{});
    }
    for (const auto &action : std::as_const(m_messageActions)) {
        if (action && (action->parent() == this || !action->parent())) {
            action->deleteLater();
        }
    }
    m_messageActions.clear();
}

void Bin::slotShowColumn(bool show)
{
    auto *act = qobject_cast<QAction *>(sender());
    if (act == nullptr) {
        return;
    }
    auto *view = m_itemView;
    if (view) {
        view->header()->setVisible(act->data().toInt(), show);
    }
}

void Bin::slotQueryRemoval(const QString &id, const QString &url, const QString &errorMessage)
{
    if (m_invalidClipDialog) {
        if (!url.isEmpty()) {
            m_invalidClipDialog->addClip(id, url);
        }
        return;
    }
    QString message = i18n("Clip is invalid, will be removed from project.");
    if (!errorMessage.isEmpty()) {
        message.append("\n" + errorMessage);
    }
    InvalidDialog dialog(message);
    m_invalidClipDialog = &dialog;
    dialog.addClip(id, url);
    ProjectDialog::exec(Core::sharedQmlEngine(), ownerWindow(), QStringLiteral("InvalidClipsWindow"), &dialog);
    m_invalidClipDialog = nullptr;
    if (dialog.result()) {
        const auto ids = dialog.getIds();
        Fun undo = []() { return true; };
        Fun redo = []() { return true; };
        for (const QString &i : ids) {
            auto item = m_itemModel->getClipByBinID(i);
            if (item) {
                m_itemModel->requestBinClipDeletion(item, undo, redo);
            }
        }
    }
}

void Bin::slotAddClipExtraData(const QString &id, const QString &key, const QString &clipData)
{
    std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(id);
    if (!clip) {
        return;
    }
    QString oldValue = clip->getProducerProperty(key);
    QMap<QString, QString> oldProps;
    oldProps.insert(key, oldValue);
    QMap<QString, QString> newProps;
    newProps.insert(key, clipData);
    auto *command = new EditClipCommand(this, id, oldProps, newProps, true);
    m_doc->commandStack()->push(command);
}

void Bin::slotUpdateClipProperties(const QString &id, const QMap<QString, QString> &properties, bool refreshPropertiesPanel)
{
    std::shared_ptr<AbstractProjectItem> item = m_itemModel->getItemByBinId(id);
    if (!item) {
        // Clip might have been deleted
        return;
    }
    if (item->itemType() == AbstractProjectItem::ClipItem) {
        std::shared_ptr<ProjectClip> clip = std::static_pointer_cast<ProjectClip>(item);
        if (clip) {
            clip->setProperties(properties, refreshPropertiesPanel);
        }
    } else if (item->itemType() == AbstractProjectItem::SubClipItem) {
        std::shared_ptr<ProjectSubClip> clip = std::static_pointer_cast<ProjectSubClip>(item);
        if (clip) {
            clip->setProperties(properties);
        }
    }
}

void Bin::showSlideshowWidget(const std::shared_ptr<ProjectClip> &clip)
{
    QMap<QString, QString> previous;
    for (const auto &key : {QStringLiteral("out"), QStringLiteral("wunjo:duration"), QStringLiteral("ttl"), QStringLiteral("loop"), QStringLiteral("crop"),
                            QStringLiteral("fade"), QStringLiteral("luma_duration"), QStringLiteral("luma_file"), QStringLiteral("softness"),
                            QStringLiteral("animation"), QStringLiteral("low-pass")}) {
        previous.insert(key, clip->getProducerProperty(key));
    }
    previous.insert(QStringLiteral("wunjo:clipname"), clip->name());
    SlideshowDialog dialog(m_doc->timecode(), clip->url(), pCore->getLumasForProfile(), previous);
    ProjectDialog::exec(Core::sharedQmlEngine(), ownerWindow(), QStringLiteral("SlideshowWindow"), &dialog);
    if (!dialog.accepted()) {
        return;
    }

    auto updated = dialog.properties();
    updated.insert(QStringLiteral("out"), clip->framesToTime(dialog.duration() - 1));
    updated.insert(QStringLiteral("wunjo:duration"), clip->framesToTime(dialog.duration()));
    updated.insert(QStringLiteral("wunjo:clipname"), dialog.name());
    slotEditClipCommand(clip->AbstractProjectItem::clipId(), previous, updated);
}

void Bin::setBinEffectsEnabled(bool enabled, bool refreshMonitor)
{
    m_itemModel->setBinEffectsEnabled(enabled);
    pCore->projectManager()->disableBinEffects(!enabled, refreshMonitor);
}

void Bin::slotRenameItem()
{
    const QModelIndexList indexes = m_proxyModel->selectionModel()->selection().indexes();
    for (const QModelIndex &ix : indexes) {
        if (!ix.isValid() || ix.column() != 0) {
            continue;
        }
        m_itemView->setCurrentIndex(ix);
        m_itemView->edit(ix);
        return;
    }
}

void Bin::refreshProxySettings()
{
    QList<std::shared_ptr<ProjectClip>> clipList = m_itemModel->getRootFolder()->childClips();
    auto *masterCommand = new QUndoCommand();
    masterCommand->setText(m_doc->useProxy() ? i18n("Enable proxies") : i18n("Disable proxies"));
    // en/disable proxy option in clip properties
    if (m_properties) {
        Q_EMIT m_properties->enableProxy(m_doc->useProxy());
    }
    bool isFolder = false;
    const QModelIndexList indexes = m_proxyModel->selectionModel()->selectedIndexes();
    for (const QModelIndex &ix : indexes) {
        if (!ix.isValid() || ix.column() != 0) {
            continue;
        }
        std::shared_ptr<AbstractProjectItem> currentItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
        if (currentItem) {
            AbstractProjectItem::PROJECTITEMTYPE itemType = currentItem->itemType();
            isFolder = itemType == AbstractProjectItem::FolderItem;
        }
        break;
    }
    m_proxyAction->setEnabled(m_doc->useProxy() && !isFolder);
    if (!m_doc->useProxy()) {
        // Disable all proxies
        m_doc->slotProxyCurrentItem(false, clipList, false, masterCommand);
    } else if (m_doc->autoGenerateProxy(-1) || m_doc->autoGenerateImageProxy(-1)) {
        QList<std::shared_ptr<ProjectClip>> toProxy;
        for (const std::shared_ptr<ProjectClip> &clp : std::as_const(clipList)) {
            ClipType::ProducerType t = clp->clipType();
            if (t == ClipType::Playlist && m_doc->autoGenerateProxy(pCore->getCurrentFrameDisplaySize().width())) {
                toProxy << clp;
                continue;
            } else if ((t == ClipType::AV || t == ClipType::Video) &&
                       m_doc->autoGenerateProxy(clp->getProducerIntProperty(QStringLiteral("meta.media.width")))) {
                // Start proxy
                toProxy << clp;
                continue;
            } else if (t == ClipType::Image && m_doc->autoGenerateImageProxy(clp->getProducerIntProperty(QStringLiteral("meta.media.width")))) {
                // Start proxy
                toProxy << clp;
                continue;
            }
        }
        if (!toProxy.isEmpty()) {
            m_doc->slotProxyCurrentItem(true, toProxy, false, masterCommand);
        }
    }
    if (masterCommand->childCount() > 0) {
        m_doc->commandStack()->push(masterCommand);
    } else {
        delete masterCommand;
    }
}

QStringList Bin::getProxyHashList()
{
    QStringList list;
    QList<std::shared_ptr<ProjectClip>> clipList = m_itemModel->getRootFolder()->childClips();
    for (const std::shared_ptr<ProjectClip> &clp : std::as_const(clipList)) {
        if (clp->clipType() == ClipType::AV || clp->clipType() == ClipType::Video || clp->clipType() == ClipType::Playlist) {
            list << clp->hash();
        }
    }
    return list;
}

bool Bin::hasUserClip() const
{
    QList<std::shared_ptr<ProjectClip>> allClips = m_itemModel->getRootFolder()->childClips();
    for (auto &c : allClips) {
        if (c->clipType() != ClipType::Timeline) {
            return true;
        }
    }
    return false;
}

void Bin::reloadAllProducers(bool reloadThumbs)
{
    if (m_itemModel->getRootFolder() == nullptr || m_itemModel->getRootFolder()->childCount() == 0 || !rootObject()->isEnabled()) {
        return;
    }
    QList<std::shared_ptr<ProjectClip>> clipList = m_itemModel->getRootFolder()->childClips();
    openClipInMonitor(std::shared_ptr<ProjectClip>());
    if (clipList.count() == 1) {
        // We only have one clip in the project, so this was called on a reset profile event.
        // Check if the clip is included in timeline to update it afterwards
        clipList.first()->updateTimelineOnReload();
    }
    for (const std::shared_ptr<ProjectClip> &clip : std::as_const(clipList)) {
        ClipType::ProducerType type = clip->clipType();
        if (type == ClipType::Timeline) {
            continue;
        }
        QDomDocument doc;
        QDomElement xml = clip->toXml(doc, false, false);
        // Make sure we reload clip length
        if (type == ClipType::AV || type == ClipType::Video || type == ClipType::Audio || type == ClipType::Playlist) {
            xml.removeAttribute(QStringLiteral("out"));
            Xml::removeXmlProperty(xml, QStringLiteral("length"));
            Xml::removeXmlProperty(xml, QStringLiteral("wunjo:duration"));
        }
        if (clip->isValid()) {
            clip->resetProducerProperty(QStringLiteral("wunjo:duration"));
            if (clip->hasLimitedDuration()) {
                clip->resetProducerProperty(QStringLiteral("length"));
            }
        }
        if (!xml.isNull()) {
            clip->discardAudioThumb();
            if (reloadThumbs) {
                clip->discardVideoThumbs();
            }
            clip->setClipStatus(FileStatus::StatusWaiting);
            ObjectId oid(WunjoObjectType::BinClip, clip->clipId().toInt(), QUuid());
            pCore->taskManager.discardJobs(oid, AbstractTask::NOJOBTYPE, true,
                                           {AbstractTask::TRANSCODEJOB, AbstractTask::PROXYJOB, AbstractTask::AUDIOTHUMBJOB});
            ClipLoadTask::start(oid, xml, false, -1, -1, this);
        }
    }
    const QList<QUuid> allSequences = m_itemModel->getAllSequenceClips().keys();
    for (auto &u : allSequences) {
        auto seq = m_itemModel->getSequenceClip(u);
        seq->discardVideoThumbs();
        ClipLoadTask::start(ObjectId(WunjoObjectType::BinClip, seq->clipId().toInt(), QUuid()), QDomElement(), true, -1, -1, this);
    }
}

void Bin::checkAudioThumbs()
{
    if (m_itemModel->getRootFolder() == nullptr || m_itemModel->getRootFolder()->childCount() == 0 || !rootObject()->isEnabled()) {
        return;
    }
    if (!WunjoSettings::audiothumbnails()) {
        // Abort all thumbs jobs if any
        // pCore->taskManager.discardJobsByType(AbstractTask::AUDIOTHUMBJOB);
        QtConcurrent::run(&TaskManager::discardJobsByType, &pCore->taskManager, AbstractTask::AUDIOTHUMBJOB);
        return;
    }
    QList<std::shared_ptr<ProjectClip>> clipList = m_itemModel->getRootFolder()->childClips();
    for (const auto &clip : std::as_const(clipList)) {
        ClipType::ProducerType type = clip->clipType();
        if (type == ClipType::AV || type == ClipType::Audio || type == ClipType::Playlist || type == ClipType::Unknown) {
            AudioLevelsTask::start(ObjectId(WunjoObjectType::BinClip, clip->clipId().toInt(), QUuid()), clip.get(), false);
        }
    }
}

void Bin::getBinStats(uint *used, uint *unused, qint64 *usedSize, qint64 *unusedSize)
{
    QList<std::shared_ptr<ProjectClip>> clipList = m_itemModel->getRootFolder()->childClips();
    for (const std::shared_ptr<ProjectClip> &clip : std::as_const(clipList)) {
        // Don't count sequence clips here
        if (clip->clipType() == ClipType::Timeline) {
            continue;
        }
        if (clip->refCount() == 0) {
            *unused += 1;
            *unusedSize += clip->getProducerInt64Property(QStringLiteral("wunjo:file_size"));
        } else {
            *used += 1;
            *usedSize += clip->getProducerInt64Property(QStringLiteral("wunjo:file_size"));
        }
    }
}

void Bin::rebuildProxies()
{
    QList<std::shared_ptr<ProjectClip>> clipList = m_itemModel->getRootFolder()->childClips();
    QList<std::shared_ptr<ProjectClip>> toProxy;
    for (const std::shared_ptr<ProjectClip> &clp : std::as_const(clipList)) {
        if (clp->hasProxy()) {
            toProxy << clp;
            // Abort all pending jobs
            pCore->taskManager.discardJobs(ObjectId(WunjoObjectType::BinClip, clp->clipId().toInt(), QUuid()), AbstractTask::PROXYJOB);
            clp->deleteProxy(false);
        }
    }
    if (toProxy.isEmpty()) {
        return;
    }
    auto *masterCommand = new QUndoCommand();
    masterCommand->setText(i18n("Rebuild proxies"));
    m_doc->slotProxyCurrentItem(true, toProxy, true, masterCommand);
    if (masterCommand->childCount() > 0) {
        m_doc->commandStack()->push(masterCommand);
    } else {
        delete masterCommand;
    }
}

void Bin::updateJobCount(int count)
{
    if (m_jobsAction) {
        m_jobsAction->setVisible(count > 0);
        m_jobsAction->setText(i18np("%1 job", "%1 jobs", count));
        m_jobsAction->setToolTip(i18np("%1 pending job", "%1 pending jobs", count));
    }
}

void Bin::saveZone(const QStringList &info, const QDir &dir)
{
    if (info.size() != 3) {
        return;
    }
    std::shared_ptr<ProjectClip> clip = getBinClip(info.constFirst());
    if (clip) {
        QPoint zone(info.at(1).toInt(), info.at(2).toInt());
        clip->saveZone(zone, dir);
    }
}

void Bin::setCurrent(const std::shared_ptr<AbstractProjectItem> &item)
{
    switch (item->itemType()) {
    case AbstractProjectItem::ClipItem: {
        std::shared_ptr<ProjectClip> clp = std::static_pointer_cast<ProjectClip>(item);
        if (clp && clp->statusReady()) {
            openProducer(clp);
        }
        break;
    }
    case AbstractProjectItem::SubSequenceItem: {
        auto subClip = std::static_pointer_cast<PlaylistSubClip>(item);
        std::shared_ptr<PlaylistClip> master = std::static_pointer_cast<PlaylistClip>(subClip->getMasterClip());
        if (!master || !master->statusReady()) {
            return;
        }
        openProducer(master, subClip->sequenceUuid());
        break;
    }
    case AbstractProjectItem::SubClipItem: {
        auto subClip = std::static_pointer_cast<ProjectSubClip>(item);
        std::shared_ptr<ProjectClip> master = subClip->getMasterClip();
        if (!master || !master->statusReady()) {
            return;
        }
        QPoint zone = subClip->zone();
        openProducer(master, zone.x(), zone.y() + 1);
        break;
    }
    case AbstractProjectItem::FolderItem:
        openProducer(nullptr);
    }
}

size_t Bin::getClipDuration(int itemId) const
{
    std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(QString::number(itemId));
    Q_ASSERT(clip != nullptr);
    return clip->frameDuration();
}

QSize Bin::getFrameSize(int itemId) const
{
    std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(QString::number(itemId));
    Q_ASSERT(clip != nullptr);
    return clip->frameSize();
}

const QString Bin::getCurrentFolder()
{
    // Check parent item
    QModelIndex ix = m_proxyModel->selectionModel()->currentIndex();
    std::shared_ptr<ProjectFolder> parentFolder = m_itemModel->getRootFolder();
    if (ix.isValid() && m_proxyModel->selectionModel()->isSelected(ix)) {
        std::shared_ptr<AbstractProjectItem> currentItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
        parentFolder = std::static_pointer_cast<ProjectFolder>(currentItem->getEnclosingFolder());
    } else {
        QModelIndex parentIx = m_itemView->rootIndex();
        if (parentIx.isValid()) {
            std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(parentIx));
            if (item && item != parentFolder) {
                parentFolder = std::static_pointer_cast<ProjectFolder>(item->getEnclosingFolder());
            }
        }
    }
    return parentFolder->clipId();
}

void Bin::adjustProjectProfileToItem()
{
    const QString clipId = pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId();
    slotCheckProfile(clipId);
}

void Bin::slotCheckProfile(const QString &binId)
{
    std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(binId);
    if (clip && clip->statusReady()) {
        checkProfile(clip->originalProducer());
    }
}

// static
void Bin::checkProfile(const std::shared_ptr<Mlt::Producer> &producer)
{
    // Check if clip profile matches
    QString service = producer->get("mlt_service");
    // A still is not what a project is shaped by. Dropping a portrait photo into
    // a project used to turn the whole project portrait — the monitor, the
    // render format, every clip that came after — because the first clip
    // decides the format and nothing said that a photograph is not that kind of
    // first clip. It has no frame rate to give either. Footage still sets the
    // format; a picture is fitted into whatever the project already is.
    if (service == QLatin1String("qimage") || service == QLatin1String("pixbuf")) {
        return;
    }
    if (service.contains(QStringLiteral("avformat"))) {
        std::unique_ptr<Mlt::Profile> blankProfile(new Mlt::Profile());
        blankProfile->set_explicit(0);
        blankProfile->from_producer(*producer);
        std::unique_ptr<ProfileParam> clipProfile(new ProfileParam(blankProfile.get()));
        std::unique_ptr<ProfileParam> projectProfile(new ProfileParam(pCore->getCurrentProfile().get()));
        clipProfile->adjustDimensions();
        if (*clipProfile.get() == *projectProfile.get()) {
            if (WunjoSettings::default_profile().isEmpty()) {
                // Confirm default project format
                WunjoSettings::setDefault_profile(pCore->getCurrentProfile()->path());
            }
        } else {
            // Profiles do not match, propose profile adjustment
            QMetaObject::invokeMethod(pCore->currentDoc(), "switchProfile", Q_ARG(ProfileParam *, new ProfileParam(clipProfile.get())),
                                      Q_ARG(QString, QFileInfo(producer->get("resource")).fileName()));
        }
    }
}

void Bin::showBinFrame(const QModelIndex &ix, int frame, bool storeFrame)
{
    std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
    if (item) {
        ClipType::ProducerType type = item->clipType();
        if (type != ClipType::AV && type != ClipType::Video && type != ClipType::Playlist && type != ClipType::SlideShow) {
            return;
        }
        if (item->itemType() == AbstractProjectItem::ClipItem) {
            auto clip = std::static_pointer_cast<ProjectClip>(item);
            if (clip && (clip->clipType() == ClipType::AV || clip->clipType() == ClipType::Video || clip->clipType() == ClipType::Playlist)) {
                clip->getThumbFromPercent(frame, storeFrame);
            }
        } else if (item->itemType() == AbstractProjectItem::SubClipItem) {
            auto clip = std::static_pointer_cast<ProjectSubClip>(item);
            if (clip && (clip->clipType() == ClipType::AV || clip->clipType() == ClipType::Video || clip->clipType() == ClipType::Playlist)) {
                clip->getThumbFromPercent(frame);
            }
        }
    }
}

void Bin::invalidateClip(const QString &binId)
{
    std::shared_ptr<ProjectClip> clip = getBinClip(binId);
    if (clip && clip->clipType() != ClipType::Audio) {
        QMap<QUuid, QList<int>> allIds = clip->getAllTimelineInstances();
        QMapIterator<QUuid, QList<int>> i(allIds);
        while (i.hasNext()) {
            i.next();
            QList<int> values = i.value();
            for (int j : std::as_const(values)) {
                pCore->invalidateItem(ObjectId(WunjoObjectType::TimelineClip, j, i.key()));
            }
        }
    }
}

void Bin::invalidateClipAudio(const QString &binId)
{
    std::shared_ptr<ProjectClip> clip = getBinClip(binId);
    if (!clip) {
        // Clip was deleted, abort
        qDebug() << "::::: CLIP NOT FOUND: " << binId;
        return;
    }
    if (clip->clipType() == ClipType::Timeline) {
        clip->markAudioDirty();
    }
    if (clip->hasAudio()) {
        QMap<QUuid, QList<int>> allIds = clip->getAllTimelineInstances();
        QMapIterator<QUuid, QList<int>> i(allIds);
        while (i.hasNext()) {
            i.next();
            QList<int> values = i.value();
            for (int j : std::as_const(values)) {
                pCore->invalidateAudio(ObjectId(WunjoObjectType::TimelineClip, j, i.key()));
            }
        }
    }
}

void Bin::rebuildAudioThumb(const QString &binId)
{
    if (!WunjoSettings::audiothumbnails()) {
        // Nothing to do
        return;
    }
    std::shared_ptr<ProjectClip> clip = getBinClip(binId);
    if (!clip) {
        // Clip was deleted, abort
        return;
    }
    if (!clip->audioSynced()) {
        // Start audio thumbs task
        AudioLevelsTask::start(ObjectId(WunjoObjectType::BinClip, binId.toInt(), QUuid()), clip.get(), false);
    }
}

void Bin::slotBack()
{
    QModelIndex currentRootIx = m_itemView->rootIndex();
    if (!currentRootIx.isValid()) {
        return;
    }
    std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(currentRootIx));
    if (!item) {
        qDebug() << "=== ERROR CANNOT FIND ROOT FOR CURRENT VIEW";
        return;
    }
    std::shared_ptr<AbstractProjectItem> parentItem = item->parent();
    if (!parentItem) {
        qDebug() << "=== ERROR CANNOT FIND PARENT FOR CURRENT VIEW";
        return;
    }
    if (parentItem != m_itemModel->getRootFolder()) {
        // We are entering a parent folder
        QModelIndex parentId = getIndexForId(parentItem->clipId(), parentItem->itemType() == AbstractProjectItem::FolderItem);
        if (parentId.isValid()) {
            m_itemView->setRootIndex(m_proxyModel->mapFromSource(parentId));
            EditorWorkspace::dock(this)->setTitle(parentItem->name());
        }
    } else {
        m_itemView->setRootIndex(QModelIndex());
        m_upAction->setEnabled(false);
        EditorWorkspace::dock(this)->setTitle(i18nc("@title:window", "Project Bin"));
    }
}

void Bin::checkProjectAudioTracks(QString clipId, int minimumTracksCount)
{
    if (m_currentMessage == BinMessage::BinCategory::ProfileMessage) {
        // Don't show this message if another one is active
        return;
    }
    int requestedTracks = minimumTracksCount - pCore->projectManager()->avTracksCount().first;
    if (requestedTracks > 0) {
        if (clipId.isEmpty()) {
            clipId = pCore->getMonitor(Wunjo::ClipMonitor)->activeClipId();
        }
        QList<QAction *> list;
        QAction *ac = new QAction(QIcon::fromTheme(QStringLiteral("dialog-ok")), i18n("Add Tracks"), this);
        connect(ac, &QAction::triggered, [requestedTracks]() { pCore->projectManager()->addAudioTracks(requestedTracks); });
        QAction *ac2 = new QAction(QIcon::fromTheme(QStringLiteral("document-edit")), i18n("Edit Streams"), this);
        connect(ac2, &QAction::triggered, this, [this, clipId]() {
            selectClipById(clipId);
            if (m_properties && m_propertiesDock) {
                m_propertiesDock->open();
                m_propertiesDock->setAsCurrentTab();
                m_properties->activatePage(2);
            }
        });
        QAction *ac3 = new QAction(QIcon::fromTheme(QStringLiteral("dialog-ok")), i18n("Don't ask again"), this);
        connect(ac3, &QAction::triggered, [&]() { WunjoSettings::setMultistream_checktrack(false); });
        // QAction *ac4 = new QAction(QIcon::fromTheme(QStringLiteral("dialog-cancel")), i18n("Cancel"), this);
        list << ac << ac2 << ac3; // << ac4;
        doDisplayMessage(i18n("Your project needs more audio tracks to handle all streams. Add %1 audio tracks ?", requestedTracks),
                         KMessageWidget::Information, list, true, BinMessage::BinCategory::StreamsMessage);
    } else if (m_currentMessage == BinMessage::BinCategory::StreamsMessage) {
        // Clip streams number ok for the project, hide message
        slotResetInfoMessage();
    }
}

void Bin::addClipMarker(const QString &binId, const QMap<int, QString> &markersData)
{
    std::shared_ptr<ProjectClip> clip = getBinClip(binId);
    if (!clip) {
        pCore->displayMessage(i18n("Cannot find clip to add marker"), ErrorMessage);
        return;
    }
    QMap<GenTime, QString> markers;
    GenTime clipDuration = clip->getPlaytime();
    std::set<int> missingFrames;
    for (auto m = markersData.cbegin(), end = markersData.cend(); m != end; ++m) {
        missingFrames.insert(m.key());
        GenTime p(m.key(), pCore->getCurrentFps());
        if (p >= clipDuration) {
            // Don't import markers that are after clip duration
            continue;
        }
        if (m.value().isEmpty()) {
            markers.insert(p, i18n("Marker"));
        } else {
            markers.insert(p, m.value());
        }
    }
    clip->getMarkerModel()->addMarkers(markers, WunjoSettings::default_marker_type());
    if (WunjoSettings::guidesShowThumbs()) {
        CacheTask::start(ObjectId(WunjoObjectType::BinClip, binId.toInt(), QUuid()), missingFrames, pCore->guidesList());
    }
}

void Bin::checkMissingProxies()
{
    if (m_itemModel->getRootFolder() == nullptr || m_itemModel->getRootFolder()->childCount() == 0) {
        return;
    }
    QList<std::shared_ptr<ProjectClip>> clipList = m_itemModel->getRootFolder()->childClips();
    QList<std::shared_ptr<ProjectClip>> toProxy;
    for (const auto &clip : std::as_const(clipList)) {
        if (!clip->statusReady()) {
            continue;
        }
        if (clip->getProducerIntProperty(QStringLiteral("_replaceproxy")) > 0) {
            clip->resetProducerProperty(QStringLiteral("_replaceproxy"));
            toProxy << clip;
        }
    }
    if (!toProxy.isEmpty()) {
        pCore->currentDoc()->slotProxyCurrentItem(true, toProxy);
    }
}

void Bin::saveFolderState()
{
    // Check folder state (expanded or not)
    if (m_itemView == nullptr || m_listType != BinTreeView) {
        // Folder state is only valid in tree view mode
        return;
    }
    auto *view = m_itemView;
    QList<std::shared_ptr<ProjectFolder>> folders = m_itemModel->getFolders();
    QStringList expandedFolders;
    for (const auto &folder : std::as_const(folders)) {
        QModelIndex ix = m_itemModel->getIndexFromItem(folder);
        if (view->isExpanded(m_proxyModel->mapFromSource(ix))) {
            // Save expanded state
            expandedFolders << folder->clipId();
        }
    }
    m_itemModel->saveProperty(QStringLiteral("wunjo:expandedFolders"), expandedFolders.join(QLatin1Char(';')));
    m_itemModel->saveProperty(QStringLiteral("wunjo:binZoom"), QString::number(WunjoSettings::bin_zoom()));
    m_itemModel->saveProperty(QStringLiteral("wunjo:extraBins"), pCore->window()->extraBinIds().join(QLatin1Char(';')));
}

void Bin::loadBinProperties(const QStringList &foldersToExpand, int zoomLevel)
{
    // Check folder state (expanded or not)
    if (m_itemView == nullptr || m_listType != BinTreeView) {
        // Folder state is only valid in tree view mode
        return;
    }
    auto *view = m_itemView;
    for (const QString &id : foldersToExpand) {
        std::shared_ptr<ProjectFolder> folder = m_itemModel->getFolderByBinId(id);
        if (folder) {
            QModelIndex ix = m_itemModel->getIndexFromItem(folder);
            view->setExpanded(m_proxyModel->mapFromSource(ix), true);
        }
    }
    if (zoomLevel > -1) {
        slotSetIconSize(zoomLevel);
    }
}

QList<int> Bin::getUsedClipIds()
{
    QList<int> timelineClipIds;
    QList<std::shared_ptr<ProjectClip>> allClipIds = m_itemModel->getRootFolder()->childClips();
    for (const auto &clip : std::as_const(allClipIds)) {
        if (clip->isIncludedInTimeline()) {
            timelineClipIds.push_back(clip->binId().toInt());
        }
    }
    return timelineClipIds;
}

void Bin::savePlaylist(const QString &binId, const QString &savePath, const QVector<QPoint> &zones, const QMap<QString, QString> &properties, bool createNew)
{
    std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(binId);
    if (!clip) {
        pCore->displayMessage(i18n("Could not find master clip"), MessageType::ErrorMessage, 300);
        return;
    }
    Mlt::Tractor t(pCore->getProjectProfile());
    std::shared_ptr<Mlt::Producer> prod(new Mlt::Producer(clip->originalProducer().get()));
    for (auto property = properties.cbegin(); property != properties.cend(); ++property) {
        t.set(property.key().toUtf8().constData(), property.value().toUtf8().constData());
    }
    Mlt::Playlist pl(pCore->getProjectProfile());
    for (auto &zone : zones) {
        std::shared_ptr<Mlt::Producer> cut(prod->cut(zone.x(), zone.y()));
        pl.append(*cut.get());
    }
    t.set_track(pl, 0);
    QReadLocker lock(&pCore->xmlMutex);
    Mlt::Consumer cons(pCore->getProjectProfile(), "xml", savePath.toUtf8().constData());
    cons.set("store", "wunjo");
    cons.connect(t);
    cons.run();
    lock.unlock();
    QStringList playlistIds = m_itemModel->getClipByUrl(QFileInfo(savePath));
    const bool refreshExisting = !playlistIds.isEmpty();
    if (createNew && !refreshExisting) {
        const QString id = slotAddClipToProject(QUrl::fromLocalFile(savePath));
        if (!id.isEmpty()) {
            playlistIds.append(id);
        }
    }
    for (const QString &id : std::as_const(playlistIds)) {
        if (const auto playlistClip = m_itemModel->getClipByBinID(id)) {
            for (auto property = properties.cbegin(); property != properties.cend(); ++property) {
                playlistClip->setProducerProperty(property.key(), property.value());
            }
            if (refreshExisting) {
                playlistClip->reloadProducer(false, false, true);
            }
        }
    }
    if (createNew && !playlistIds.isEmpty()) {
        selectClipById(playlistIds.constFirst());
    }
}

void Bin::requestSelectionTranscoding(bool forceReplace)
{
    std::unique_ptr<TranscodeChoice> pending;
    if (!m_selectionTranscode) {
        pending = std::make_unique<TranscodeChoice>(true, forceReplace, true);
        m_selectionTranscode = pending.get();
    }
    const auto ids = selectedClipsIds();
    for (const auto &id : ids) {
        const auto clip = m_itemModel->getClipByBinID(id);
        if (!clip) {
            continue;
        }
        TranscodeSeek::TranscodeInfo info;
        info.type = clip->clipType();
        info.url = info.type == ClipType::Timeline || info.type == ClipType::Text ? clip->clipName() : clip->clipUrl();
        info.fps_info = clip->fpsInfo();
        if (clip->statusReady()) {
            info.vCodec = clip->videoCodecProperty(QStringLiteral("pix_fmt"));
        }
        QString suffix;
        if (info.fps_info.second > 0 && clip->getProducerProperty(QStringLiteral("mlt_service")).startsWith(QLatin1String("avformat"))) {
            const int fps = qRound(double(info.fps_info.first) / info.fps_info.second);
            suffix = QStringLiteral("-%1fps").arg(fps);
        }
        m_selectionTranscode->addClip(id, info, suffix);
    }
    if (!pending || pending->clips().isEmpty()) {
        return;
    }
    ProjectDialog::open(Core::sharedQmlEngine(), ownerWindow(), pCore->currentDoc(), QStringLiteral("TranscodeSeekWindow"), std::move(pending),
                        [bin = QPointer<Bin>(this), forceReplace]() {
                            if (!bin || !bin->m_selectionTranscode) {
                                return;
                            }
                            const auto *choice = bin->m_selectionTranscode.data();
                            bin->m_selectionTranscode.clear();
                            if (choice->result() && !forceReplace) {
                                WunjoSettings::setTranscodingReplace(choice->result()->value(QStringLiteral("replace")).toBool());
                            }
                            bin->finishTranscodingRequest(*choice, false, false);
                        });
}

void Bin::requestTranscoding(const QString &id, TranscodeSeek::TranscodeInfo info, bool checkProfile, const QString &suffix, const QString &message)
{
    const auto clip = m_itemModel->getClipByBinID(id);
    if (clip) {
        if (info.type == ClipType::Unknown) {
            info.type = clip->clipType();
        }
        if (clip->statusReady()) {
            info.vCodec = clip->videoCodecProperty(QStringLiteral("pix_fmt"));
        }
        if (info.url.isEmpty()) {
            info.url = clip->clipUrl();
            info.fps_info = ProjectClip::fpsInfo(clip->originalProducer());
        }
    }
    if (info.url.isEmpty()) {
        return;
    }
    if (m_importTranscode) {
        m_importTranscode->addClip(id, info, suffix, message);
        return;
    }
    auto pending = std::make_unique<TranscodeChoice>(false, true, false);
    pending->addClip(id, info, suffix, message);
    m_importTranscode = pending.get();
    ProjectDialog::open(Core::sharedQmlEngine(), ownerWindow(), pCore->currentDoc(), QStringLiteral("TranscodeSeekWindow"), std::move(pending),
                        [bin = QPointer<Bin>(this), checkProfile]() {
                            if (!bin || !bin->m_importTranscode) {
                                return;
                            }
                            const auto *choice = bin->m_importTranscode.data();
                            bin->m_importTranscode.clear();
                            bin->finishTranscodingRequest(*choice, true, checkProfile);
                        });
}

void Bin::finishTranscodingRequest(const TranscodeChoice &choice, bool importing, bool checkProfile)
{
    if (!choice.result()) {
        if (importing) {
            resumeImportedClips(choice, checkProfile);
        }
        return;
    }
    choice.rememberProfile();
    const bool replace = importing || choice.result()->value(QStringLiteral("replace")).toBool();
    const auto &clips = choice.clips();
    for (auto it = clips.cbegin(); it != clips.cend(); ++it) {
        const auto clip = m_itemModel->getClipByBinID(it.key());
        if (!clip && !importing) {
            continue;
        }
        const ObjectId owner(clip ? WunjoObjectType::BinClip : WunjoObjectType::NoItem, it.key().toInt(), QUuid());
        const bool timeline = !importing && clip->clipType() == ClipType::Timeline;
        if (!importing && replace && !timeline) {
            pCore->taskManager.discardJobs(owner, AbstractTask::AUDIOTHUMBJOB, true);
            pCore->taskManager.discardJobs(owner, AbstractTask::PROXYJOB, true);
        }
        auto info = it->info;
        if (info.fps_info.first <= 0 || info.fps_info.second <= 0) {
            info.fps_info = pCore->getProjectFpsInfo();
        }
        const auto encoding = choice.encoding(info);
        TranscodeTask::start(owner, it->suffix, encoding.beforeInput, encoding.parameters, info, timeline ? 0 : -1, timeline ? clip->frameDuration() : -1,
                             replace, clip.get(), false, checkProfile && it == clips.cbegin());
    }
}

void Bin::resumeImportedClips(const TranscodeChoice &choice, bool checkProfile)
{
    const auto &clips = choice.clips();
    for (auto it = clips.cbegin(); it != clips.cend(); ++it) {
        const auto clip = m_itemModel->getClipByBinID(it.key());
        if (!clip) {
            continue;
        }
        const auto type = clip->clipType();
        if (WunjoSettings::audiothumbnails() && (type == ClipType::AV || type == ClipType::Audio || clip->hasAudio())) {
            AudioLevelsTask::start(ObjectId(WunjoObjectType::BinClip, it.key().toInt(), QUuid()), clip.get(), false);
        }
        clip->checkProxy(false);
    }
    if (checkProfile && !clips.isEmpty()) {
        pCore->bin()->slotCheckProfile(clips.firstKey());
    }
}

void Bin::addFilterToClip(const QString &sourceClipId, const QString &filterId, stringMap params)
{
    std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(sourceClipId);
    if (clip) {
        clip->addEffect(filterId, params);
    }
}

bool Bin::addProjectClipInFolder(const QString &path, const QString &sourceClipId, const QString &sourceFolder, const QString &jobId)
{
    // Check if the clip is already inserted in the project, if yes exit
    QStringList existingIds = m_itemModel->getClipByUrl(QFileInfo(path));
    if (!existingIds.isEmpty()) {
        return true;
    }
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };
    std::pair<ClipJobSettings::JobCompletionAction, QString> jobAction = ClipJobSettings::getJobAction(jobId);
    if (jobAction.first == ClipJobSettings::JobCompletionAction::ReplaceOriginal) {
        // Simply replace source clip with stabilized version
        replaceSingleClip(sourceClipId, path);
        return true;
    }
    // Check if folder exists
    QString folderId = QStringLiteral("-1");
    std::shared_ptr<ProjectFolder> baseFolder = nullptr;
    if (jobAction.first == ClipJobSettings::JobCompletionAction::SubFolder) {
        baseFolder = m_itemModel->getFolderByBinId(sourceFolder);
    }
    if (baseFolder == nullptr) {
        baseFolder = m_itemModel->getRootFolder();
    }
    if (jobAction.second.isEmpty()) {
        // Put clip in sourceFolder if we don't have a folder name
        folderId = sourceFolder;
    } else {
        bool found = false;
        for (int i = 0; i < baseFolder->childCount(); ++i) {
            auto currentItem = std::static_pointer_cast<AbstractProjectItem>(baseFolder->child(i));
            if (currentItem->itemType() == AbstractProjectItem::FolderItem && currentItem->name() == jobAction.second) {
                found = true;
                folderId = currentItem->clipId();
                break;
            }
        }

        if (!found) {
            // if it was not found, create folder
            QString newFolder;
            m_itemModel->requestAddFolder(newFolder, jobAction.second, baseFolder->clipId(), undo, redo);
            folderId = newFolder;
        }
    }
    std::function<void(const QString &)> callBack = [this, sourceClipId, jobAction, path](const QString &binId) {
        if (!binId.isEmpty()) {
            if (jobAction.first != ClipJobSettings::JobCompletionAction::ReplaceOriginal) {
                // Clip was added to Bin, select it if replaced clip is still selected
                QModelIndex ix = m_proxyModel->selectionModel()->currentIndex();
                if (ix.isValid()) {
                    std::shared_ptr<AbstractProjectItem> currentItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
                    if (currentItem->clipId() == sourceClipId) {
                        selectClipById(binId);
                    }
                }
            }
        }
    };
    auto id = ClipCreator::createClipFromFile(path, folderId, m_itemModel, undo, redo, callBack);
    bool ok = (id != QStringLiteral("-1"));
    if (ok) {
        pCore->pushUndo(undo, redo, i18nc("@action", "Add clip"));
    }
    return ok;
}

void Bin::updateClipsCount()
{
    int count = m_itemModel->clipsCount();
    int selected = 0;
    if (m_itemView) {
        count += m_itemView->entries()->motionCount();
        selected = m_itemView->entries()->currentMotion().isEmpty() ? 0 : 1;
        m_itemView->setHasMedia(hasUserClip());
    }
    if (count < 2) {
        m_clipsCountMessage = QString();
    } else if (m_proxyModel) {
        const QModelIndexList indexes = m_proxyModel->selectionModel()->selection().indexes();
        for (const QModelIndex &ix : indexes) {
            if (ix.isValid() && ix.column() == 0) {
                std::shared_ptr<AbstractProjectItem> item = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(ix));
                if (item->itemType() == AbstractProjectItem::ClipItem) {
                    selected++;
                }
            }
        }
        if (selected == 0) {
            m_clipsCountMessage = i18n("<b>%1</b> clips | ", count);
        } else {
            m_clipsCountMessage = i18n("<b>%1</b> clips (%2 selected) | ", count, selected);
        }
    }
    showBinInfo();
}

void Bin::updateKeyBinding(const QString &bindingMessage)
{
    if (bindingMessage != m_keyBindingMessage) {
        m_keyBindingMessage = bindingMessage;
        showBinInfo();
    }
}

void Bin::showBinInfo()
{
    pCore->window()->showKeyBinding(QStringLiteral("%1%2").arg(m_clipsCountMessage, m_keyBindingMessage));
}

bool Bin::containsId(const QString &clipId) const
{
    if (m_listType == BinIconView) {
        // Check if the clip is in our folder
        const QString rootId = m_itemView->rootIndex().data(AbstractProjectItem::DataId).toString();
        std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(clipId);
        if (clip) {
            std::shared_ptr<AbstractProjectItem> par = clip->parent();
            if (par && par->clipId() == rootId) {
                return true;
            }
        }
        return false;
    } else {
    }
    return true;
}

void Bin::processMultiStream(const QString &clipId, QList<int> videoStreams, QList<int> audioStreams)
{
    auto binClip = m_itemModel->getClipByBinID(clipId);
    // We retrieve the folder containing our clip, because we will set the other streams in the same
    std::shared_ptr<AbstractProjectItem> baseFolder = binClip->parent();
    if (!baseFolder) {
        baseFolder = m_itemModel->getRootFolder();
    }
    const QString parentId = baseFolder->clipId();
    std::shared_ptr<Mlt::Producer> producer = binClip->originalProducer();
    // This helper lambda request addition of a given stream
    auto addStream = [this, parentId, producer](int vindex, int vstream, int aindex, int astream, Fun &undo, Fun &redo) {
        auto clone = ProjectClip::cloneProducer(producer);
        clone->set("video_index", vindex);
        clone->set("audio_index", aindex);
        clone->set("vstream", vstream);
        clone->set("astream", astream);
        QString id;
        m_itemModel->requestAddBinClip(id, clone, parentId, undo, redo);
    };
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };

    if (WunjoSettings::automultistreams()) {
        for (int i = 1; i < videoStreams.count(); ++i) {
            int vindex = videoStreams.at(i);
            int aindex = 0;
            if (i <= audioStreams.count() - 1) {
                aindex = audioStreams.at(i);
            }
            addStream(vindex, i, aindex, qMin(i, audioStreams.count() - 1), undo, redo);
        }
        pCore->pushUndo(undo, redo, i18np("Add additional stream for clip", "Add additional streams for clip", videoStreams.count() - 1));
        return;
    }

    int width = int(60.0 * pCore->getCurrentDar());
    if (width % 2 == 1) {
        width++;
    }

    QVariantList streams;
    QStringList audioNames;
    for (int index : std::as_const(audioStreams)) {
        audioNames << i18n("Audio stream %1", index);
    }
    // The first video stream is already in the bin. Keep original stream numbers even if a preview fails.
    for (int j = 1; j < videoStreams.size(); ++j) {
        auto clone = ProjectClip::cloneProducer(producer);
        if (!clone || !clone->is_valid()) {
            continue;
        }
        clone->set("video_index", videoStreams.at(j));
        clone->set("vstream", j);
        QBuffer buffer;
        buffer.open(QIODevice::WriteOnly);
        KThumb::getFrame(clone.get(), 0, width, 60).save(&buffer, "PNG");
        streams.append(QVariantMap{{QStringLiteral("stream"), j},
                                   {QStringLiteral("name"), i18n("Video stream %1", videoStreams.at(j))},
                                   {QStringLiteral("preview"), QUrl::fromEncoded(QByteArray("data:image/png;base64,").append(buffer.data().toBase64()))}});
    }
    if (streams.isEmpty()) {
        return;
    }
    ClipJobDialog draft({{QStringLiteral("clip"), binClip->clipName()}, {QStringLiteral("streams"), streams}, {QStringLiteral("audio"), audioNames}});
    ProjectDialog::exec(Core::sharedQmlEngine(), ownerWindow(), QStringLiteral("StreamSelectionWindow"), &draft);
    if (!draft.result()) {
        return;
    }
    const auto choices = draft.result()->value(QStringLiteral("choices")).toList();
    int imported = 0;
    for (const auto &choice : choices) {
        const auto row = choice.toMap();
        const int video = row.value(QStringLiteral("video")).toInt();
        const int audio = row.value(QStringLiteral("audio")).toInt();
        if (video > 0 && video < videoStreams.size()) {
            addStream(videoStreams.at(video), video, audioStreams.value(audio, -1), audio, undo, redo);
            ++imported;
        }
    }
    if (imported > 0) {
        pCore->pushUndo(undo, redo, i18np("Add additional stream for clip", "Add additional streams for clip", imported));
    }
}

int Bin::getAllClipMarkers(int category) const
{
    int markersCount = 0;
    QList<std::shared_ptr<ProjectClip>> clipList = m_itemModel->getRootFolder()->childClips();
    for (const std::shared_ptr<ProjectClip> &clip : std::as_const(clipList)) {
        markersCount += clip->getMarkerModel()->getAllMarkers(category).count();
    }
    return markersCount;
}

void Bin::removeMarkerCategories(QList<int> toRemove, const QMap<int, int> remapCategories)
{
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };
    bool found = false;
    QList<std::shared_ptr<ProjectClip>> clipList = m_itemModel->getRootFolder()->childClips();
    for (const std::shared_ptr<ProjectClip> &clip : std::as_const(clipList)) {
        bool res = clip->removeMarkerCategories(toRemove, remapCategories, undo, redo);
        if (!found && res) {
            found = true;
        }
    }
    if (found) {
        pCore->pushUndo(undo, redo, i18n("Remove clip markers"));
    }
}

QStringList Bin::sequenceReferencedClips(const QUuid &uuid) const
{
    QStringList results;
    QList<std::shared_ptr<ProjectClip>> clipList = m_itemModel->getRootFolder()->childClips();
    for (const std::shared_ptr<ProjectClip> &clip : std::as_const(clipList)) {
        if (clip->refCount() > 0) {
            const QString referenced = clip->isReferenced(uuid);
            if (!referenced.isEmpty()) {
                results << referenced;
            }
        }
    }
    return results;
}

void Bin::updateSequenceClip(const QUuid &uuid, std::pair<int, int> durations, int pos, bool forceUpdate)
{
    if (pos > -1) {
        m_doc->setSequenceProperty(uuid, QStringLiteral("position"), pos);
    }
    const QString binId = m_itemModel->getSequenceId(uuid);
    if (!binId.isEmpty() && m_doc->isModified()) {
        std::shared_ptr<ProjectClip> clip = m_itemModel->getClipByBinID(binId);
        Q_ASSERT(clip != nullptr);
        clip->setProducerProperty(QStringLiteral("wunjo:maxduration"), durations.first);
        if (m_doc->sequenceThumbRequiresRefresh(uuid) || forceUpdate) {
            // Store general sequence properties
            QMap<QString, QString> properties;
            int duration = durations.second > 0 ? durations.second : durations.first;
            properties.insert(QStringLiteral("length"), QString::number(duration));
            properties.insert(QStringLiteral("out"), QString::number(duration - 1));
            properties.insert(QStringLiteral("wunjo:duration"), clip->framesToTime(duration));
            clip->setProperties(properties);
            // Reset thumbs producer
            m_doc->sequenceThumbUpdated(uuid);
            clip->reloadTimeline();
            // Don't update thumb now, it causes too much lag on sequence switch or saving
        }
    }
}

void Bin::updateTimelineOccurrences()
{
    // Update the clip in timeline menu
    QModelIndex currentSelection = m_proxyModel->selectionModel()->currentIndex();
    bool triggered = false;
    if (currentSelection.isValid()) {
        std::shared_ptr<AbstractProjectItem> currentItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(currentSelection));
        if (currentItem) {
            if (currentItem->itemType() == AbstractProjectItem::ClipItem) {
                auto clip = std::static_pointer_cast<ProjectClip>(currentItem);
                if (clip) {
                    triggered = true;
                    Q_EMIT findInTimeline(clip->clipId(), clip->timelineInstances());
                }
            } else if (currentItem->itemType() == AbstractProjectItem::FolderItem) {
                m_sequencesFolderAction->setChecked(currentItem->clipId().toInt() == m_itemModel->defaultSequencesFolder());
                m_audioCapturesFolderAction->setChecked(currentItem->clipId().toInt() == m_itemModel->defaultAudioCaptureFolder());
            }
        }
    }
    if (!triggered) {
        Q_EMIT findInTimeline(QString());
    }
}

void Bin::setSequenceThumbnail(const QUuid &uuid, int frame)
{
    const QString bid = m_itemModel->getSequenceId(uuid);
    if (!bid.isEmpty()) {
        std::shared_ptr<ProjectClip> sequenceClip = getBinClip(bid);
        if (sequenceClip) {
            sequenceClip->setThumbFrame(frame);
        }
    }
}

void Bin::updateSequenceAVType(const QUuid &uuid, int tracksCount)
{
    const QString bId = m_itemModel->getSequenceId(uuid);
    if (!bId.isEmpty()) {
        if (tracksCount == 0) {
            // Mark clip as invalid
            std::shared_ptr<ProjectClip> sequenceClip = getBinClip(bId);
            if (sequenceClip) {
                sequenceClip->setClipStatus(FileStatus::StatusMissing);
            }
        }
        if (pCore->currentDoc()->getSequenceProperty(uuid, "tracksCount").toInt() == tracksCount) {
            // Nothing changed
            return;
        }
        std::shared_ptr<ProjectClip> sequenceClip = getBinClip(bId);
        if (sequenceClip) {
            sequenceClip->refreshTracksState(tracksCount);
        }
    }
}

void Bin::saveSequenceAudioThumb()
{
    QMap<QUuid, QString> sequences = m_itemModel->getAllSequenceClips();
    for (const auto &s : sequences.values()) {
        auto binClip = getBinClip(s);
        if (!binClip) {
            continue;
        }
        auto seqClip = std::static_pointer_cast<SequenceClip>(binClip);
        if (seqClip) {
            seqClip->saveAudioWave();
        }
    }
}

void Bin::loadSequenceAudioThumb()
{
    QMap<QUuid, QString> sequences = m_itemModel->getAllSequenceClips();
    if (sequences.size() < 2) {
        // Don't auto generate sequence thumbnails if we only have 1 sequence
        return;
    }
    for (const auto &s : sequences.values()) {
        auto binClip = getBinClip(s);
        if (!binClip) {
            continue;
        }
        if (binClip->frameDuration() > 1) {
            ObjectId oid(WunjoObjectType::BinClip, binClip->clipId().toInt(), QUuid());
            AudioLevelsTask::start(oid, binClip.get(), false);
        }
    }
}

void Bin::setDefaultSequenceFolder(bool enable)
{
    QModelIndex currentSelection = m_proxyModel->selectionModel()->currentIndex();
    if (currentSelection.isValid()) {
        std::shared_ptr<AbstractProjectItem> currentItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(currentSelection));
        if (currentItem) {
            m_itemModel->setSequencesFolder(enable ? currentItem->clipId().toInt() : -1);
        }
    }
}

void Bin::setDefaultAudioCaptureFolder(bool enable)
{
    QModelIndex currentSelection = m_proxyModel->selectionModel()->currentIndex();
    if (currentSelection.isValid()) {
        std::shared_ptr<AbstractProjectItem> currentItem = m_itemModel->getBinItemByIndex(m_proxyModel->mapToSource(currentSelection));
        if (currentItem) {
            m_itemModel->setAudioCaptureFolder(enable ? currentItem->clipId().toInt() : -1);
        }
    }
}

void Bin::moveTimeWarpToFolder(const QDir sequenceFolder, bool copy)
{
    QList<std::shared_ptr<ProjectClip>> allClips = m_itemModel->getRootFolder()->childClips();
    for (auto &c : allClips) {
        c->copyTimeWarpProducers(sequenceFolder, copy);
    }
}

void Bin::sequenceActivated()
{
    updateTargets();
    QList<std::shared_ptr<ProjectClip>> allClips = m_itemModel->getRootFolder()->childClips();
    for (auto &c : allClips) {
        c->refreshBounds();
    }
}

bool Bin::usesVariableFpsClip()
{
    QList<std::shared_ptr<ProjectClip>> allClips = m_itemModel->getRootFolder()->childClips();
    for (auto &c : allClips) {
        if (c->refCount() == 0) {
            // Ignore unused clips
            continue;
        }
        ClipType::ProducerType type = c->clipType();
        if ((type == ClipType::AV || type == ClipType::Video || type == ClipType::Audio) && c->hasVariableFps()) {
            return true;
        }
    }
    return false;
}

void Bin::transcodeUsedClips()
{
    if (m_doc->isModified()) {
        // Recommend saving before the transcode operation
        if (Prompt::choose(nullptr, i18nc("@label:textbox", "We recommend that you save the project before the transcode operation"), {},
                           i18nc("@action:button", "Save Project"), i18nc("@action:button", "Transcode Without Saving")) == Prompt::Primary) {
            if (!pCore->projectManager()->saveFile()) {
                return;
            }
        }
    }
    QList<std::shared_ptr<ProjectClip>> allClips = m_itemModel->getRootFolder()->childClips();
    m_proxyModel->selectionModel()->clearSelection();
    // Select all variable fps clips
    for (auto &c : allClips) {
        ClipType::ProducerType type = c->clipType();
        if ((type == ClipType::AV || type == ClipType::Video || type == ClipType::Audio) && c->hasVariableFps()) {
            QModelIndex ix = m_itemModel->getIndexFromItem(c);
            int row = ix.row();
            const QModelIndex id = m_itemModel->index(row, 0, ix.parent());
            const QModelIndex id2 = m_itemModel->index(row, m_itemModel->columnCount() - 1, ix.parent());
            m_proxyModel->selectionModel()->select(QItemSelection(m_proxyModel->mapFromSource(id), m_proxyModel->mapFromSource(id2)),
                                                   QItemSelectionModel::Select);
        }
    }
    requestSelectionTranscoding(true);
}

void Bin::applyClipAssetGroupCommand(int cid, const QString &assetId, const QModelIndex &index, const QString &previousValue, QString value,
                                     QUndoCommand *command)
{
    QList<std::shared_ptr<ProjectClip>> clips = selectedClips();
    if (clips.size() < 2) {
        return;
    }
    for (auto &c : clips) {
        if (c->binId().toInt() == cid) {
            continue;
        }
        int assetRow = c->getEffectStack()->effectRow(assetId);
        if (assetRow > -1) {
            c->getEffectStack()->applyAssetCommand(assetRow, index, previousValue, value, command);
        }
    }
}

void Bin::applyClipAssetGroupKeyframeCommand(int cid, const QString &assetId, const QModelIndex &index, GenTime pos, const QVariant &previousValue,
                                             const QVariant &value, int ix, QUndoCommand *command)
{
    QList<std::shared_ptr<ProjectClip>> clips = selectedClips();
    if (clips.size() < 2) {
        return;
    }
    for (auto &c : clips) {
        if (c->binId().toInt() == cid) {
            continue;
        }
        int assetRow = c->getEffectStack()->effectRow(assetId);
        if (assetRow > -1) {
            c->getEffectStack()->applyAssetKeyframeCommand(assetRow, index, pos, previousValue, value, ix, command);
        }
    }
}

QList<std::shared_ptr<KeyframeModelList>> Bin::getGroupKeyframeModels(int bid, const QString &assetId)
{
    QList<std::shared_ptr<ProjectClip>> clips = selectedClips();
    if (clips.size() < 2) {
        return {};
    }
    std::shared_ptr<ProjectClip> masterClip = nullptr;
    for (auto &c : clips) {
        if (c->binId() == QString::number(bid)) {
            masterClip = c;
            break;
        }
    }
    if (masterClip == nullptr) {
        // Clips is not inside selection, don't perform action on selection
        return {};
    }
    // Action was already performed on main clip
    clips.removeAll(masterClip);
    QList<std::shared_ptr<KeyframeModelList>> models;
    for (auto &c : clips) {
        int assetRow = c->getEffectStack()->effectRow(assetId);
        if (assetRow > -1) {
            auto item = c->getEffectStack()->getEffectStackRow(assetRow);
            if (!item || item->childCount() > 0) {
                // group, error
                continue;
            }
            std::shared_ptr<EffectItemModel> eff = std::static_pointer_cast<EffectItemModel>(item);
            auto mdl = eff->getKeyframeModel();
            if (mdl) {
                models << mdl;
            }
        }
    }
    return models;
}

int Bin::clipAssetGroupInstances(int cid, const QString &assetId)
{
    Q_UNUSED(cid);
    QList<std::shared_ptr<ProjectClip>> clips = selectedClips();
    if (clips.size() < 2) {
        return 0;
    }
    int count = 0;
    for (auto &c : clips) {
        int assetRow = c->getEffectStack()->effectRow(assetId);
        if (assetRow > -1) {
            count++;
        }
    }
    return count;
}

void Bin::applyClipAssetGroupMultiKeyframeCommand(int cid, const QString &assetId, const QList<QModelIndex> &indexes, GenTime pos,
                                                  const QStringList &sourceValues, const QStringList &values, QUndoCommand *command)
{
    QList<std::shared_ptr<ProjectClip>> clips = selectedClips();
    if (clips.size() < 2) {
        return;
    }
    for (auto &c : clips) {
        if (c->binId().toInt() == cid) {
            continue;
        }
        int assetRow = c->getEffectStack()->effectRow(assetId);
        if (assetRow > -1) {
            c->getEffectStack()->applyAssetMultiKeyframeCommand(assetRow, indexes, pos, sourceValues, values, command);
        }
    }
}

void Bin::removeEffectFromGroup(int bid, const QString &assetId, int eid)
{
    QList<std::shared_ptr<ProjectClip>> clips = selectedClips();
    if (clips.isEmpty()) {
        auto clp = m_itemModel->getClipByBinID(QString::number(bid));
        if (clp) {
            clips << clp;
        }
    }
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };
    QString effectName;
    int assetRow = -1;
    bool foundEffect = false;
    for (auto &c : clips) {
        if (c->binId().toInt() == bid) {
            assetRow = c->getEffectStack()->effectRow(assetId, eid);
        } else {
            assetRow = c->getEffectStack()->effectRow(assetId);
        }
        if (assetRow > -1) {
            c->getEffectStack()->removeEffectWithUndo(assetId, effectName, assetRow, undo, redo);
            foundEffect = true;
        }
    }
    if (foundEffect) {
        pCore->pushUndo(undo, redo, i18n("Delete effect %1", effectName));
    }
}

void Bin::disableEffectFromGroup(int cid, const QString &assetId, bool disable, Fun &undo, Fun &redo)
{
    QList<std::shared_ptr<ProjectClip>> clips = selectedClips();
    if (clips.size() < 2) {
        return;
    }
    int assetRow = -1;
    for (auto &c : clips) {
        if (c->binId().toInt() == cid) {
            continue;
        }
        assetRow = c->getEffectStack()->effectRow(assetId);
        if (assetRow > -1) {
            auto effect = c->getEffectStack()->getEffectStackRow(assetRow);
            if (effect) {
                effect->markEnabled(!disable, undo, redo);
            }
        }
    }
}

const QString Bin::rootFolderId() const
{
    QModelIndex rootIndex = m_itemView->rootIndex();
    if (rootIndex.isValid()) {
        return rootIndex.data(AbstractProjectItem::DataId).toString();
    }
    return QStringLiteral("-1");
}

const QString Bin::binInfoToString() const
{
    EditorDock *dock = EditorWorkspace::dock(this);
    QString binInfo;
    if (dock) {
        binInfo = QStringLiteral("%1:%2:%3").arg(dock->objectName(), rootFolderId(), m_listType == BinIconView ? QLatin1String("1") : QLatin1String("0"));
    }
    return binInfo;
}

const QString Bin::loadInfo(const QStringList binInfo, const QStringList existingNames)
{
    QString folderName;
    QString rootId;
    if (binInfo.count() != 3) {
        rootId = QStringLiteral("-1");
        m_listType = BinViewType(WunjoSettings::binMode());
    } else {
        rootId = binInfo.at(1);
        m_listType = binInfo.at(2).toInt() == 1 ? BinIconView : BinTreeView;
    }
    QList<QAction *> acts = m_listTypeAction->actions();
    for (auto &a : acts) {
        if (a->data().toInt() == m_listType) {
            m_listTypeAction->setCurrentAction(a);
            break;
        }
    }

    folderName = setDocument(pCore->currentDoc(), rootId);
    if (folderName.isEmpty() || rootId == QLatin1String("-1")) {
        if (m_isMainBin) {
            folderName = i18n("Project Bin");
        } else {
            int ix = 2;
            QString binName = i18n("Project Bin %1", ix);
            while (existingNames.contains(binName)) {
                ix++;
                binName = i18n("Project Bin %1", ix);
            }
            folderName = binName;
        }
    }
    EditorDock *dock = EditorWorkspace::dock(this);
    if (dock) {
        dock->setTitle(folderName);
    }
    return folderName;
}

void Bin::slotOpenNewBin()
{
    const QString id = getCurrentFolder();
    pCore.get()->addBin(id);
}

void Bin::focusSearch()
{
    if (auto *root = rootObject()) {
        focusPanel(Qt::ShortcutFocusReason);
        QMetaObject::invokeMethod(root, "focusSearch");
    }
}

void Bin::expandCurrent()
{
    QModelIndex currentSelection = m_proxyModel->selectionModel()->currentIndex();
    if (currentSelection.isValid()) {
        if ((m_itemView != nullptr) && m_listType == BinTreeView) {
            auto *view = m_itemView;
            view->setExpanded(currentSelection, !view->isExpanded(currentSelection));
        }
    }
}

void Bin::expandAll()
{
    QModelIndex currentSelection = m_proxyModel->selectionModel()->currentIndex();
    if (currentSelection.isValid()) {
        if ((m_itemView != nullptr) && m_listType == BinTreeView) {
            auto *view = m_itemView;
            if (!view->isExpanded(currentSelection)) {
                view->expandAll();
            } else {
                view->collapseAll();
            }
        }
    }
}

bool Bin::performDrag(const QModelIndexList indexes)
{
    if (indexes.isEmpty() || !indexes.constFirst().isValid()) {
        return false;
    }
    // Check if we want audio or video only
    QModelIndexList mapped;
    for (auto &i : indexes) {
        mapped << m_proxyModel->mapToSource(i);
    }
    auto *mData = m_itemModel->mimeData(mapped);
    if (!mData->hasText()) {
        // Invalid or not ready to drag, abort
        delete mData;
        return false;
    }
    auto *drag = new QDrag(dragSource());
    const auto producers = QString::fromLatin1(mData->data(QStringLiteral("text/producerslist")));
    if (indexes.size() == 1 && !producers.contains(QLatin1Char('/')) && !producers.startsWith(QLatin1Char('#'))) {
        if (auto *motion = MotionWorkspace::current()) {
            const auto scene = motion->staleScene(producers);
            if (!scene.isEmpty()) {
                mData->removeFormat(QStringLiteral("text/producerslist"));
                mData->setData(QStringLiteral("text/wunjo-motion"), scene.toLatin1());
            }
        }
    }
    mData->setData(QStringLiteral("text/binId"), dockName().toLatin1());
    drag->setMimeData(mData);
    QModelIndex ix = mapped.constFirst();
    QIcon icon = ix.data(AbstractProjectItem::DataThumbnail).value<QIcon>();
    QPixmap pix = icon.pixmap(m_itemView->iconSize());
    QSize size = pix.size() / 2;
    QImage image(size, QImage::Format_ARGB32_Premultiplied);
    image.fill(Qt::transparent);
    QPainter p(&image);
    p.setOpacity(0.7);
    p.drawPixmap(0, 0, image.width(), image.height(), pix);
    p.setOpacity(1);
    if (indexes.count() > 1) {
        QPalette palette;
        int radius = size.height() / 3;
        p.setBrush(palette.highlight());
        p.setPen(palette.highlightedText().color());
        p.drawEllipse(QPoint(size.width() / 2, size.height() / 2), radius, radius);
        p.drawText(size.width() / 2 - radius, size.height() / 2 - radius, 2 * radius, 2 * radius, Qt::AlignCenter, QString::number(mapped.count()));
    }
    p.end();
    drag->setPixmap(QPixmap::fromImage(image));
    // Store the logical height of the drag thumbnail so QML can position bubbleHelp below it.
    // iconSize() is in logical pixels; the drag pixmap is rendered at half that size.
    mData->setData(QStringLiteral("text/dragpixmapheight"),
                   QByteArray::number(m_itemView->iconSize().height() / 2));
    drag->exec();
    drag->deleteLater();
    Q_EMIT pCore->processDragEnd();
    return true;
}

bool Bin::isMainBin() const
{
    return m_isMainBin;
}
