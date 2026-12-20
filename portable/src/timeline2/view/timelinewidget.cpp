/*
    SPDX-FileCopyrightText: 2017 Jean-Baptiste Mardelle
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "layouts/editorcommands.h"
#include <KLocalizedQmlContext>
#include <QDesktopServices>
#include <QEvent>

#include "../model/builders/meltBuilder.hpp"

// Required to pass the c++ classes to qml
#include "ai/facedatastore.h"
#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "bin/model/markerlistmodel.hpp"
#include "bin/model/markersortmodel.h"
#include "bin/model/subtitlemodel.hpp"
#include "capture/mediacapture.h"

#include "core.h"
#include "doc/wunjodoc.h"
#include "dialogs/settings/wunjosettingsdialog.h"
#include "effects/effectsrepository.hpp"
#include "wunjosettings.h"
#include "mainwindow.h"
#include "motion/motionworkspace.h"
#include "monitor/monitorproxy.h"
#include "monitormanager.h"
#include "plugins/plugineffects.h"
#include "plugins/plugincatalog.h"
#include "plugins/pluginmanager.h"
#include "project/dialogs/guideslist.h"
#include "timelinewidget.h"

#include <KLocalizedString>

#include <algorithm>
#include <QAction>
#include <QActionGroup>
#include <QFontDatabase>
#include <QJsonArray>
#include "widgets/menumodel.h"
#include "widgets/quickmenu.h"
#include <QQmlContext>
#include <QQmlEngine>
#include <QQuickItem>
#include <QSortFilterProxyModel>
#include <QTimer>
#include <QUuid>

namespace {
void configureFaces(QAction *aiAction, const std::shared_ptr<TimelineItemModel> &model, int cid, const QString &binId)
{
    // Point the checkable property action at this clip, and at
    // the part of it that is on the timeline: analysis is per
    // bin clip, but a ten-minute source trimmed to five seconds
    // must not spend minutes on footage that was cut out before
    // it reaches the piece the user is looking at.
    QSignalBlocker blocker(aiAction);
    const int clipIn = model->getClipIn(cid);
    const int clipOut = clipIn + model->getClipPlaytime(cid);
    aiAction->setData(QVariantList{binId, clipIn, clipOut});
    const bool faceDetectOn = FaceDataStore::instance().isEnabled(binId);
    aiAction->setChecked(faceDetectOn);
    aiAction->setText(faceDetectOn ? i18n("Disable Face Detection") : i18n("Enable Face Detection"));
}

struct ClipTargets {
    bool video;
    bool audio;
};

ClipTargets clipTargets(const std::shared_ptr<TimelineItemModel> &model, int cid)
{
    const int track = model->getClipTrackId(cid);
    if (track < 0) {
        return {false, false};
    }
    if (model->isAudioTrack(track)) {
        return {false, true};
    }
    const auto source = pCore->projectItemModel()->getClipByBinID(model->getClipBinId(cid));
    return {true, source && (source->hasAudioAndVideo() || source->clipType() == ClipType::Audio)};
}

/** @brief A menu entry per card of @p plugin, each opening it in the chat. */
QList<PluginEffects::MenuEntry> cardEntries(const PluginManifest &plugin)
{
    QList<PluginEffects::MenuEntry> entries;
    if (!plugin.isGenerator()) {
        return entries;
    }
    const QString pluginId = plugin.id();
    const QList<PluginGenerator> generators = plugin.generators();
    for (const PluginGenerator &generator : generators) {
        entries.append(PluginEffects::MenuEntry{i18n(generator.title.toUtf8().constData()),
                        [pluginId, id = generator.id]() { pCore->window()->openGeneratorCard(pluginId, id); }, generator.id});
    }
    return entries;
}
} // namespace

const int TimelineWidget::comboScale[] = {1, 2, 4, 8, 15, 30, 50, 75, 100, 150, 200, 300, 500, 800, 1000, 1500, 2000, 3000, 6000, 15000, 30000};

TimelineWidget::TimelineWidget(const QUuid uuid, QQuickItem *viewport)
    : QuickPanel(Core::sharedQmlEngine(), viewport)
    , timelineController(this)
    , m_uuid(uuid)
{
    m_sortModel = std::make_unique<QSortFilterProxyModel>(this);
    m_favEffects = new MenuModel(i18n("Insert an effect..."), this);
    m_favCompositions = new MenuModel(i18n("Insert a composition..."), m_favEffects);
    connect(&timelineController, &TimelineController::zoneMoved, this, &TimelineWidget::zoneMoved);
    connect(&timelineController, &TimelineController::ungrabHack, this, &TimelineWidget::slotUngrabHack);
    connect(&timelineController, &TimelineController::regainFocus, this, &TimelineWidget::regainFocus, Qt::DirectConnection);
    connect(&timelineController, &TimelineController::stopAudioRecord, this, &TimelineWidget::stopAudioRecord, Qt::DirectConnection);
    m_targetsMenu = new MenuModel(m_favEffects);
}

TimelineWidget::~TimelineWidget()
{
    if (rootObject()) {
        rootObject()->blockSignals(true);
    }
    timelineController.prepareClose();
    unload();
}

void TimelineWidget::updateEffectFavorites()
{
    const QMap<QString, QString> effects = sortedItems(WunjoSettings::favorite_effects(), false);
    QMapIterator<QString, QString> i(effects);
    m_favEffects->clear();
    while (i.hasNext()) {
        i.next();
        QAction *ac = m_favEffects->addAction(i.key());
        ac->setData(i.value());
    }
}

void TimelineWidget::updateTransitionFavorites()
{
    const QMap<QString, QString> effects = sortedItems(WunjoSettings::favorite_transitions(), true);
    QMapIterator<QString, QString> i(effects);
    m_favCompositions->clear();
    while (i.hasNext()) {
        i.next();
        QAction *ac = m_favCompositions->addAction(i.key());
        ac->setData(i.value());
    }
}

const QMap<QString, QString> TimelineWidget::sortedItems(const QStringList &items, bool isTransition)
{
    QMap<QString, QString> sortedItems;
    for (const QString &effect : items) {
        sortedItems.insert(timelineController.getAssetName(effect, isTransition), effect);
    }
    return sortedItems;
}

void TimelineWidget::refreshClipMenu(MenuModel *source)
{
    m_timelineClipMenu->clear();
    auto *editMotion = m_timelineClipMenu->addAction(QIcon::fromTheme(QStringLiteral("motion_path_animations")), i18n("Edit Motion Graphics…"));
    editMotion->setObjectName(QStringLiteral("editMotion"));
    connect(editMotion, &QAction::triggered, this, [this, editMotion]() {
        if (auto *workspace = MotionWorkspace::current()) {
            workspace->show(ownerWindow(), editMotion->data().toString());
        }
    });
    m_timelineClipMenu->addActions(source->actions());
    m_timelineClipMenu->addMenu(m_favEffects);
    m_timelineClipMenu->addMenu(m_favCompositions);
}

void TimelineWidget::setTimelineMenu(MenuModel *clipMenu, MenuModel *compositionMenu, MenuModel *timelineMenu, MenuModel *guideMenu, MenuModel *timelineRulerMenu,
                                     QAction *editGuideAction, MenuModel *headerMenu, MenuModel *thumbsMenu, MenuModel *subtitleClipMenu, MenuModel *addClipMenu)
{
    const auto copyMenu = [this](MenuModel *source) {
        auto *menu = new MenuModel(this);
        menu->addActions(source->actions());
        return menu;
    };
    m_timelineClipMenu = new MenuModel(this);
    refreshClipMenu(clipMenu);
    m_timelineCompositionMenu = copyMenu(compositionMenu);
    m_timelineMixMenu = new MenuModel(this);
    m_timelineMixMenu->addAction(pCore->commands().action(QLatin1String("delete_timeline_clip")));
    m_timelineMenu = copyMenu(timelineMenu);
    m_timelineRulerMenu = copyMenu(timelineRulerMenu);
    m_guideMenu = guideMenu;
    m_headerMenu = headerMenu;
    m_thumbsMenu = thumbsMenu;
    m_timelineSubtitleClipMenu = subtitleClipMenu;
    m_editGuideAction = editGuideAction;
    m_addClipMenu = addClipMenu;
    updateEffectFavorites();
    updateTransitionFavorites();
    connect(m_favEffects, &MenuModel::triggered, this, [&](QAction *ac) { timelineController.addEffectToClip(ac->data().toString()); });
    connect(m_favCompositions, &MenuModel::triggered, this, [&](QAction *ac) { timelineController.addCompositionToClip(ac->data().toString()); });
    // Fix qml focus issue
    connect(m_headerMenu, &MenuModel::aboutToHide, this, &TimelineWidget::slotUngrabHack, Qt::DirectConnection);
    connect(m_timelineClipMenu, &MenuModel::aboutToHide, this, &TimelineWidget::slotUngrabHack, Qt::DirectConnection);
    connect(m_timelineClipMenu, &MenuModel::triggered, this, &TimelineWidget::slotResetContextPos);
    connect(m_timelineCompositionMenu, &MenuModel::aboutToHide, this, &TimelineWidget::slotUngrabHack, Qt::DirectConnection);
    connect(m_timelineRulerMenu, &MenuModel::aboutToHide, this, &TimelineWidget::slotUngrabHack, Qt::DirectConnection);
    connect(m_timelineMenu, &MenuModel::aboutToHide, this, &TimelineWidget::slotUngrabHack, Qt::DirectConnection);
    connect(m_timelineMenu, &MenuModel::triggered, this, &TimelineWidget::slotResetContextPos);
    connect(m_timelineMenu, &MenuModel::aboutToShow, this, &TimelineWidget::updateAddClipMenuStatus);
    connect(m_timelineMenu, &MenuModel::triggered, this, &TimelineWidget::updateAddClipMenuStatus);
    connect(m_timelineSubtitleClipMenu, &MenuModel::aboutToHide, this, &TimelineWidget::slotUngrabHack, Qt::DirectConnection);

    m_timelineMenu->addMenu(m_favCompositions);
    m_timelineMenu->addMenu(m_addClipMenu);
    m_generateMenu = new MenuModel(i18n("Artificial Intelligence"), m_favEffects);
    m_generateMenu->menuAction()->setIcon(QIcon::fromTheme(QStringLiteral("tools-wizard")));
    m_timelineMenu->addMenu(m_generateMenu);
}

void TimelineWidget::addGeneratorEntries(MenuModel *menu)
{
    // A generator makes something from nothing, so it is offered wherever the
    // user right-clicks. Its result goes where the playhead is when Generate
    // is pressed; the card it opens is only where it is set up.
    for (const PluginManifest &plugin : PluginManager::instance().pluginsForTarget(QStringLiteral("generator"))) {
        PluginEffects::addToMenu(menu, plugin, cardEntries(plugin));
    }
}

const QUuid &TimelineWidget::getUuid() const
{
    return m_uuid;
}

void TimelineWidget::setModel(const std::shared_ptr<TimelineItemModel> &model, MonitorProxy *proxy)
{
    loading = true;
    Q_ASSERT(model != nullptr);
    connect(&timelineController, &TimelineController::timelineMouseOffsetChanged, this, &TimelineWidget::emitMousePos, Qt::QueuedConnection);
    m_sortModel->setSourceModel(model.get());
    m_sortModel->setSortRole(TimelineItemModel::SortRole);
    m_sortModel->sort(0, Qt::DescendingOrder);
    timelineController.setModel(model);
    setInitialProperties({{"controller", QVariant::fromValue(model.get())},
                          {"timeline", QVariant::fromValue(&timelineController)},
                          {"multitrack", QVariant::fromValue(m_sortModel.get())},
                          {"guidesModel", QVariant::fromValue(model->getFilteredGuideModel().get())},
                          {"proxy", QVariant::fromValue(pCore->monitorManager()->projectMonitor()->getControllerProxy())},
                          {"subtitleModel", QVariant::fromValue(model->getSubtitleModel().get())}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("Timeline"));

    connect(rootObject(), SIGNAL(zoomIn(bool)), pCore->window(), SLOT(slotZoomIn(bool)));
    connect(rootObject(), SIGNAL(zoomOut(bool)), pCore->window(), SLOT(slotZoomOut(bool)));
    connect(rootObject(), SIGNAL(processingDrag(bool)), pCore->window(), SIGNAL(enableUndo(bool)));
    connect(&timelineController, &TimelineController::seeked, proxy, &MonitorProxy::setPosition);
    connect(rootObject(), SIGNAL(showClipMenu(int,bool)), this, SLOT(showClipMenu(int,bool)));
    connect(rootObject(), SIGNAL(showMixMenu(int)), this, SLOT(showMixMenu(int)));
    connect(rootObject(), SIGNAL(showCompositionMenu()), this, SLOT(showCompositionMenu()));
    connect(rootObject(), SIGNAL(showTimelineMenu()), this, SLOT(showTimelineMenu()));
    connect(rootObject(), SIGNAL(showRulerMenu()), this, SLOT(showRulerMenu()));
    connect(rootObject(), SIGNAL(showHeaderMenu()), this, SLOT(showHeaderMenu()));
    connect(rootObject(), SIGNAL(showTargetMenu(int)), this, SLOT(showTargetMenu(int)));
    connect(rootObject(), SIGNAL(showSubtitleClipMenu()), this, SLOT(showSubtitleClipMenu()));
    connect(rootObject(), SIGNAL(markerActivated(int)), pCore->guidesList(), SLOT(markerActivated(int)));
    connect(rootObject(), SIGNAL(updateTimelineMousePos(int, int)), pCore->window(), SLOT(slotUpdateMousePosition(int, int)));
    timelineController.setRoot(rootObject());
    // Selection and the primary item can change in the same pointer event.
    auto *refresh = new QTimer(this);
    refresh->setSingleShot(true);
    connect(refresh, &QTimer::timeout, this, &TimelineWidget::refreshMonitorActions);
    connect(rootObject(), SIGNAL(mainItemIdChanged()), refresh, SLOT(start()));
    connect(&timelineController, &TimelineController::selectionChanged, refresh, qOverload<>(&QTimer::start));
    connect(&PluginCatalog::instance(), &PluginCatalog::changed, refresh, qOverload<>(&QTimer::start));
    connect(&PluginManager::instance(), &PluginManager::pluginsChanged, refresh, qOverload<>(&QTimer::start));
    if (auto *faces = pCore->commands().action(QStringLiteral("ai_detect_faces"))) {
        connect(faces, &QAction::toggled, refresh, qOverload<>(&QTimer::start));
    }
    rootObject()->setVisible(false);
    loading = false;
    timelineController.checkDuration();
}

void TimelineWidget::emitMousePos(int offset)
{
    pCore->window()->slotUpdateMousePosition(int((offset + rootObject()->mapFromGlobal(QCursor::pos()).toPoint().x()) / timelineController.scaleFactor()),
                                             timelineController.duration());
}

void TimelineWidget::trackMouse(QMouseEvent *event)
{
    if (event->type() == QEvent::MouseButtonPress) {
        Q_EMIT focusProjectMonitor();
        m_clickPos = event->globalPosition().toPoint();
    } else if (rootObject()->isEnabled()) {
        emitMousePos(timelineController.timelineMouseOffset());
    }
}

void TimelineWidget::showClipMenu(int cid, bool aiOnly)
{
    if (!model() || !model()->isClip(cid)) {
        return;
    }
    // Hide not applicable effects
    QList<QAction *> effects = m_favEffects->actions();
    const auto targets = clipTargets(model(), cid);
    const bool isAudioTrack = !targets.video;
    const bool clipHasAudio = targets.audio;
    m_favCompositions->setEnabled(!isAudioTrack);
    for (auto ac : std::as_const(effects)) {
        const QString &id = ac->data().toString();
        if (EffectsRepository::get()->isAudioEffect(id) != isAudioTrack) {
            ac->setVisible(false);
        } else {
            ac->setVisible(true);
        }
    }
    // AI submenu: video tools only on clips with video, audio tools only on
    // clips that carry sound
    const QString binId = model()->getClipBinId(cid);
    const QList<QAction *> menuActions = m_timelineClipMenu->actions();
    for (QAction *action : menuActions) {
        if (action->objectName() == QLatin1String("editMotion")) {
            const auto clip = pCore->projectItemModel()->getClipByBinID(binId);
            const QString sceneId = clip ? MotionWorkspace::sceneIdFromMedia(clip->url()) : QString();
            action->setVisible(!sceneId.isEmpty());
            action->setData(sceneId);
        }
        if (auto *aiMenu = MenuModel::submenu(action); aiMenu && action->objectName() == QLatin1String("ai_menu")) {
            const QList<QAction *> aiActions = aiMenu->actions();
            for (QAction *aiAction : aiActions) {
                if (aiAction->objectName() == QLatin1String("ai_speech_proxy")) {
                    aiAction->setVisible(clipHasAudio);
                    continue;
                }
                if (aiAction->objectName() == QLatin1String("ai_plugin_dynamic")) {
                    continue; // handled in the rebuild below
                }
                aiAction->setVisible(!isAudioTrack);
                if (aiAction->objectName() == QLatin1String("ai_detect_faces")) {
                    configureFaces(aiAction, model(), cid, binId);
                }
            }
            addClipPlugins(aiMenu, cid, !isAudioTrack, clipHasAudio, false);
            // Both entry points share the per-clip filtering and the live plugin list.
            if (aiOnly && !aiMenu->isEmpty()) {
                QuickMenu::popup(aiMenu, rootObject(), m_clickPos);
                return;
            }
            break;
        }
    }
    QuickMenu::popup(m_timelineClipMenu, rootObject(), m_clickPos);
}

void TimelineWidget::addClipPlugins(MenuModel *aiMenu, int cid, bool video, bool clipHasAudio, bool multiple)
{
    // Append user plugins that apply to this clip. Rebuilt every popup
    // so newly imported (or removed) plugins appear without a restart;
    // video plugins are hidden on audio-only clips and vice versa.
    //
    // The submenu is one object shared by every timeline tab — each
    // TimelineWidget copies the actions of the clip menu, not the menu
    // behind "Artificial Intelligence". So what a closed tab (or another
    // open project) appended is still in it, and a list kept per widget
    // cannot remove it: every timeline that ever showed this menu left a
    // block of its own behind. Clear by the mark instead of by owner.
    PluginEffects::clearMenuEntries(aiMenu, QStringLiteral("ai_plugin_dynamic"));
    auto mark = [](QAction *action) {
        action->setObjectName(QStringLiteral("ai_plugin_dynamic"));
        return action;
    };
    // An audio effect belongs on the sound, and the sound of an A/V
    // clip is a clip of its own on an audio track: the video half
    // refuses audio effects outright, so picking one from the video
    // half did nothing at all. Follow the group across to the audio
    // side and hang it there instead.
    auto stackFor = [this](const QString &effectId, int clipId) {
        if (!EffectsRepository::get()->isAudioEffect(effectId) || model()->isAudioTrack(model()->getClipTrackId(clipId))) {
            return model()->getClipEffectStackModel(clipId);
        }
        // A larger group may contain sound from several different clips.
        const int partner = model()->getClipSplitPartner(clipId);
        if (partner >= 0 && model()->isClip(partner) && model()->isAudioTrack(model()->getClipTrackId(partner))) {
            return model()->getClipEffectStackModel(partner);
        }
        const auto source = model()->getClipBinId(clipId);
        const std::unordered_set<int> siblings = model()->getGroupElements(clipId);
        for (int other : siblings) {
            if (other != clipId && model()->isClip(other) && model()->getClipBinId(other) == source
                && model()->isAudioTrack(model()->getClipTrackId(other))) {
                return model()->getClipEffectStackModel(other);
            }
        }
        return model()->getClipEffectStackModel(clipId);
    };
    // One entry per plugin: a row when it offers one thing, a submenu
    // of what fits this clip when it offers several.
    bool separated = aiMenu->isEmpty();
    auto plugins = PluginManager::instance().installedPlugins();
    const auto fits = [video, clipHasAudio](const PluginManifest &plugin) {
        return (video && plugin.hasTarget(QStringLiteral("video"))) || (clipHasAudio && plugin.hasTarget(QStringLiteral("audio")));
    };
    // Keep the existing context menu order. In the monitor, put tools for
    // the selected material ahead of generators that only create new clips.
    if (aiMenu == m_monitorMenu) {
        std::stable_partition(plugins.begin(), plugins.end(), fits);
    }
    for (const PluginManifest &plugin : plugins) {
        if (plugin.isAgent()) {
            continue;
        }
        QList<PluginEffects::MenuEntry> entries;
        if (fits(plugin)) {
            // A plugin that brings an effect works through it: the entry
            // drops that effect on the clip, where it is set up and
            // keyframed. Only a plugin without one runs its script here.
            const QList<PluginEffect> effects = PluginEffects::menuEffects(plugin);
            if (!multiple && !effects.isEmpty() && plugin.appliesEffectsTogether()) {
                entries.append(PluginEffects::MenuEntry{plugin.name(), [plugin, cid, stackFor, firstId = effects.constFirst().id]() {
                                    PluginEffects::applyAll(stackFor(firstId, cid), plugin, QString());
                                }});
            } else if (!multiple && !effects.isEmpty()) {
                for (const PluginEffect &effect : effects) {
                    // A plugin that works on both kinds of clip still
                    // brings each effect for one of them: a sound effect
                    // needs a clip that has sound, a picture effect a clip
                    // on a video track (a voiceover belongs on silent
                    // footage too).
                    const bool audioEffect = EffectsRepository::get()->isAudioEffect(effect.id);
                    if ((audioEffect && !clipHasAudio) || (!audioEffect && !video)) {
                        continue;
                    }
                    // the effect list's own, translated name
                    entries.append(PluginEffects::MenuEntry{EffectsRepository::get()->getName(effect.id), [plugin, effect, cid, stackFor]() {
                                        // an effect that works inside a region brings that region along
                                        PluginEffects::apply(stackFor(effect.id, cid), plugin, effect, QString());
                                    }, effect.id});
                }
            } else if (effects.isEmpty() && (!multiple || (plugin.inputMultiple() && (plugin.target() == QLatin1String("video") ? video : clipHasAudio)))) {
                const QString pluginId = plugin.id();
                const QString target = plugin.target();
                entries.append(PluginEffects::MenuEntry{plugin.name(), [this, pluginId, target, cid]() {
                                                            PluginManager::instance().runPlugin(pluginId, buildPluginClipInput(target, cid));
                                                        }});
            }
        }
        // generators belong on any clip's menu too: right-clicking a clip
        // is as good a way as any to ask for something new
        const auto clipActionCount = entries.size();
        entries += cardEntries(plugin);
        if (entries.isEmpty()) {
            continue;
        }
        if (!separated) {
            mark(aiMenu->addSeparator());
            separated = true;
        }
        if (QAction *entry = PluginEffects::addToMenu(aiMenu, plugin, entries)) {
            mark(entry);
            entry->setProperty("clipActionCount", clipActionCount);
        }
    }
}

void TimelineWidget::refreshMonitorActions()
{
    if (!rootObject() || !model() || !pCore->currentDoc() || pCore->currentDoc()->closing || pCore->window()->getCurrentTimeline() != this) {
        return;
    }
    if (m_monitorMenu) {
        m_monitorMenu->deleteLater();
    }
    m_monitorMenu = new MenuModel(this);
    m_monitorSelection = timelineController.selection();
    m_monitorMainItem = rootObject()->property("mainItemId").toInt();
    const auto &ids = m_monitorSelection;
    int cid = ids.contains(m_monitorMainItem) ? m_monitorMainItem : ids.value(0, -1);
    const bool clipsOnly = !ids.isEmpty() && std::all_of(ids.cbegin(), ids.cend(), [this](int id) { return model()->isClip(id); });
    QString filter;
    QString name;
    if (clipsOnly) {
        // Linked video and audio are a single edit. Respect which half was clicked.
        const bool pair = ids.size() == 2 && model()->getClipSplitPartner(cid) == (cid == ids.first() ? ids.last() : ids.first());
        if (pair && !ids.contains(m_monitorMainItem) && !clipTargets(model(), cid).video) {
            cid = model()->getClipSplitPartner(cid);
        }
        const bool multiple = ids.size() > 1 && !pair;
        if (!multiple) {
            name = model()->getClipName(cid);
        }
        auto targets = clipTargets(model(), cid);
        if (multiple) {
            for (int id : ids) {
                const auto other = clipTargets(model(), id);
                targets.video &= other.video;
                targets.audio &= other.audio;
            }
        }
        if (targets.video || targets.audio) {
            filter = targets.video ? QStringLiteral("video") : QStringLiteral("audio");
        }
        addClipPlugins(m_monitorMenu, cid, targets.video, targets.audio, multiple);
        if (!multiple && targets.video) {
            m_monitorMenu->addAction(pCore->commands().action(QStringLiteral("ai_object_mask")));
            if (auto *faces = pCore->commands().action(QStringLiteral("ai_detect_faces"))) {
                auto *toggle = m_monitorMenu->addAction(faces->icon(), faces->text());
                configureFaces(toggle, model(), cid, model()->getClipBinId(cid));
                connect(toggle, &QAction::triggered, this, [this, faces, cid]() {
                    if (model()->isClip(cid)) {
                        configureFaces(faces, model(), cid, model()->getClipBinId(cid));
                        faces->trigger();
                    }
                });
            }
        }
        if (!multiple && targets.audio) {
            m_monitorMenu->addAction(pCore->commands().action(QStringLiteral("audio_recognition")));
        }
    } else {
        addGeneratorEntries(m_monitorMenu);
        if (ids.isEmpty()) {
            m_monitorMenu->addAction(pCore->commands().action(QStringLiteral("add_clip")));
        }
    }
    m_monitorMenu->addAction(QIcon::fromTheme(QStringLiteral("plugins")), i18n("Plugins"), this, [filter]() {
        pCore->window()->showPluginSettings({});
        if (auto *dialog = WunjoSettingsDialog::instance()) {
            dialog->filterPlugins(filter);
        }
    });
    updateChatContext(filter, name);
    Q_EMIT monitorActionsChanged();
}

namespace {
QString actionCaption(QAction *action)
{
    const auto title = KLocalizedString::removeAcceleratorMarker(action->text());
    // Only the built-in mask command has a known explanatory suffix.
    if (action->objectName() == QLatin1String("ai_object_mask")) {
        return title.section(QLatin1Char('('), 0, 0).section(QChar(0xff08), 0, 0).trimmed();
    }
    return title;
}
} // namespace

void TimelineWidget::updateChatContext(const QString &target, const QString &name)
{
    using namespace Qt::StringLiterals;
    QVariantList choices;
    const bool selected = !m_monitorSelection.isEmpty();
    auto append = [&choices](QAction *action, const QString &icon, bool external = false) {
        if (action && action->isEnabled() && action->isVisible() && !action->isSeparator()) {
            const auto title = action->property("pluginTitle").toString();
            choices.append(QVariantMap{{u"command"_s, QVariant::fromValue(action)},
                                       {u"label"_s, title.isEmpty() ? actionCaption(action) : KLocalizedString::removeAcceleratorMarker(title)},
                                       {u"kind"_s, action->property("pluginKind")}, {u"pluginIcon"_s, action->property("pluginIcon")},
                                       {u"example"_s, action->property("example")}, {u"provider"_s, action->property("pluginName")},
                                       {u"symbol"_s, icon}, {u"external"_s, external}});
        }
    };

    // Keep one command per plugin before offering a second. Use only the
    // leading clip entries on a selection, never generators or update links.
    auto actions = m_monitorMenu->actions();
    auto *settings = actions.takeLast();
    QList<QAction *> first, more, builtins;
    for (auto *action : std::as_const(actions)) {
        const auto key = action->objectName();
        if (key == u"add_clip") {
            append(action, u"list-add"_s);
        } else if (selected && key != u"ai_plugin_dynamic") {
            builtins.append(action);
        } else {
            auto *menu = MenuModel::submenu(action);
            const auto commands = menu ? menu->actions() : QList<QAction *>{action};
            const int count = selected ? action->property("clipActionCount").toInt() : commands.size();
            for (int i = 0; i < count && i < commands.size() && !commands[i]->isSeparator(); ++i) {
                (i ? more : first).append(commands[i]);
            }
        }
    }
    // Reserve one place for a visual example without hiding the other plugins.
    auto example = std::find_if(first.begin(), first.end(), [](QAction *entry) { return !entry->property("example").toMap().isEmpty(); });
    if (example != first.end()) {
        std::rotate(first.begin(), example, example + 1);
    }
    for (auto *command : std::as_const(first)) {
        append(command, u"tools-wizard"_s);
    }
    // Keep illustrated clip commands accessible even with several plugins installed.
    if (selected) {
        more.removeIf([&append](QAction *entry) {
            if (entry->property("example").toMap().isEmpty()) {
                return false;
            }
            append(entry, u"tools-wizard"_s);
            return true;
        });
    }
    for (auto *action : std::as_const(builtins)) {
        append(action, action->objectName() == u"audio_recognition" ? u"waveform"_s : u"tools-wizard"_s);
    }
    for (auto *command : std::as_const(more)) {
        // Only limit secondary suggestions, never the first action of a compatible plugin.
        if (choices.size() >= 4) {
            break;
        }
        append(command, u"tools-wizard"_s);
    }
    if (choices.size() < 3 && (!selected || !target.isEmpty())) {
        QSet<QString> installed;
        for (const auto &plugin : PluginManager::instance().installedPlugins()) {
            installed.insert(plugin.id());
        }
        for (const auto &entry : PluginCatalog::instance().entries()) {
            const auto url = QUrl(entry.url);
            const auto topic = selected ? target : u"generator"_s;
            if (installed.contains(entry.id) || !entry.topics.contains(topic) || !entry.fitsThisApp()
                || (!entry.os.isEmpty() && !entry.os.contains(PluginManifest::currentOs())) || url.scheme() != u"https") {
                continue;
            }
            auto *link = new QAction(entry.name, m_monitorMenu);
            connect(link, &QAction::triggered, m_monitorMenu, [url] { QDesktopServices::openUrl(url); });
            append(link, u"plugins"_s, true);
            break;
        }
    }
    if (choices.size() < 3) {
        append(settings, u"plugins"_s);
    }
    m_chatContext = {{u"selected"_s, selected}, {u"name"_s, name}, {u"choices"_s, choices}};
}

bool TimelineWidget::monitorContextCurrent()
{
    return m_monitorMenu && rootObject() && model() && pCore->currentDoc() && !pCore->currentDoc()->closing
        && pCore->window()->getCurrentTimeline() == this && m_monitorSelection == timelineController.selection()
        && m_monitorMainItem == rootObject()->property("mainItemId").toInt();
}

void TimelineWidget::triggerChatAction(QAction *action, QQuickItem *anchor)
{
    if (!anchor || !action || !monitorContextCurrent() || !action->isEnabled() || !action->isVisible()) {
        return;
    }
    const auto rows = m_chatContext.value(QStringLiteral("choices")).toList();
    for (const auto &row : rows) {
        if (row.toMap().value(QStringLiteral("command")).value<QAction *>() == action) {
            action->trigger();
            return;
        }
    }
}

QVariantList TimelineWidget::monitorActions() const
{
    QVariantList rows;
    if (m_monitorMenu) {
        const auto actions = m_monitorMenu->actions();
        for (auto *action : actions) {
            const QString title = KLocalizedString::removeAcceleratorMarker(action->text());
            const QString caption = actionCaption(action);
            rows.append(QVariantMap{{QStringLiteral("command"), QVariant::fromValue(action)},
                                    {QStringLiteral("label"), caption.isEmpty() ? title : caption},
                                    {QStringLiteral("fullLabel"), title},
                                    {QStringLiteral("symbol"), action->icon().name()},
                                    {QStringLiteral("submenu"), MenuModel::submenu(action) != nullptr}});
        }
    }
    return rows;
}

void TimelineWidget::triggerMonitorAction(int index, QQuickItem *anchor, const QList<int> &shown)
{
    if (!anchor || !monitorContextCurrent()) {
        return;
    }
    const auto actions = m_monitorMenu->actions();
    if (index < 0 && !shown.isEmpty()) {
        // Reuse the original actions and submenus without changing the full
        // menu used when the monitor has no room for a shortcut row.
        auto *overflow = new MenuModel(m_monitorMenu);
        for (int i = 0; i < actions.size(); ++i) {
            if (!shown.contains(i)) {
                overflow->addAction(actions.at(i));
            }
        }
        QuickMenu::popupTemporary(overflow, anchor, anchor->mapToGlobal({0, anchor->height()}));
        return;
    }
    auto *action = actions.value(index);
    auto *menu = index < 0 ? m_monitorMenu : MenuModel::submenu(action);
    if (menu) {
        QuickMenu::popup(menu, anchor, anchor->mapToGlobal({0, anchor->height()}));
    } else if (action && action->isEnabled() && action->isVisible()) {
        action->trigger();
    }
}

QJsonObject TimelineWidget::buildPluginClipInput(const QString &target, int cid)
{
    // Operate on the whole selection when the clicked clip belongs to it,
    // otherwise just on the clicked clip — the convention users expect.
    std::unordered_set<int> ids = model()->getCurrentSelection();
    if (ids.find(cid) == ids.end()) {
        ids.clear();
        ids.insert(cid);
    }
    QJsonArray clips;
    for (int id : ids) {
        if (!model()->isClip(id)) {
            continue;
        }
        const int trackId = model()->getClipTrackId(id);
        const bool onAudioTrack = trackId > -1 && model()->isAudioTrack(trackId);
        const QString binId = model()->getClipBinId(id);
        std::shared_ptr<ProjectClip> binClip = pCore->projectItemModel()->getClipByBinID(binId);
        const bool hasAudio = onAudioTrack || (binClip && (binClip->hasAudioAndVideo() || binClip->clipType() == ClipType::Audio));
        if (target == QLatin1String("video") && onAudioTrack) {
            continue;
        }
        if (target == QLatin1String("audio") && !hasAudio) {
            continue;
        }
        QJsonObject clip;
        clip.insert(QStringLiteral("bin_id"), binId);
        if (binClip) {
            clip.insert(QStringLiteral("path"), binClip->url());
        }
        clip.insert(QStringLiteral("in"), 0);
        clip.insert(QStringLiteral("out"), model()->getClipPlaytime(id));
        clips.append(clip);
    }
    QJsonObject input;
    input.insert(QStringLiteral("clips"), clips);
    return input;
}

void TimelineWidget::showMixMenu(int /*cid*/)
{
    // Show mix menu
    QuickMenu::popup(m_timelineMixMenu, rootObject(), m_clickPos);
}

void TimelineWidget::showCompositionMenu()
{
    QuickMenu::popup(m_timelineCompositionMenu, rootObject(), m_clickPos);
}

void TimelineWidget::showHeaderMenu()
{
    bool isAudio = timelineController.isActiveTrackAudio();
    QList<QAction *> menuActions = m_headerMenu->actions();
    QList<QAction *> audioActions;
    QStringList allowedActions = {QLatin1String("show_track_record"), QLatin1String("separate_channels"), QLatin1String("normalize_channels")};
    for (QAction *ac : std::as_const(menuActions)) {
        if (allowedActions.contains(ac->data().toString())) {
            if (ac->data().toString() == QLatin1String("separate_channels")) {
                ac->setChecked(WunjoSettings::displayallchannels());
            }
            audioActions << ac;
        }
    }
    if (!isAudio) {
        // Video track
        int currentThumbs = timelineController.getActiveTrackProperty(QStringLiteral("wunjo:thumbs_format")).toInt();
        QList<QAction *> actions = m_thumbsMenu->actions();
        for (QAction *ac : std::as_const(actions)) {
            if (ac->data().toInt() == currentThumbs) {
                ac->setChecked(true);
                break;
            }
        }
        m_thumbsMenu->menuAction()->setVisible(true);
        for (auto ac : std::as_const(audioActions)) {
            ac->setVisible(false);
        }
    } else {
        // Audio track
        m_thumbsMenu->menuAction()->setVisible(false);
        for (auto ac : std::as_const(audioActions)) {
            ac->setVisible(true);
            if (ac->data().toString() == QLatin1String("show_track_record")) {
                ac->setChecked(timelineController.getActiveTrackProperty(QStringLiteral("wunjo:audio_rec")).toInt() == 1);
            }
        }
    }
    QuickMenu::popup(m_headerMenu, rootObject(), m_clickPos);
}

void TimelineWidget::showTargetMenu(int tid)
{
    int currentTargetStream;
    if (tid == -1) {
        // Called through shortcut
        tid = timelineController.activeTrack();
        if (tid == -1) {
            return;
        }
        if (timelineController.clipTargets() < 2 || !model()->isAudioTrack(tid)) {
            pCore->displayMessage(i18n("No available stream"), MessageType::ErrorMessage);
            return;
        }
        QVariant returnedValue;
        QMetaObject::invokeMethod(rootObject(), "getActiveTrackStreamPos", Qt::DirectConnection, Q_RETURN_ARG(QVariant, returnedValue));
        m_clickPos = rootObject()->mapToGlobal(QPointF(5, 0)).toPoint() + QPoint(0, returnedValue.toInt());
    }
    QMap<int, QString> possibleTargets = timelineController.getCurrentTargets(tid, currentTargetStream);
    m_targetsMenu->clear();
    if (m_targetsGroup) {
        delete m_targetsGroup;
    }
    m_targetsGroup = new QActionGroup(this);
    QMapIterator<int, QString> i(possibleTargets);
    while (i.hasNext()) {
        i.next();
        QAction *ac = m_targetsMenu->addAction(i.value());
        ac->setData(i.key());
        m_targetsGroup->addAction(ac);
        ac->setCheckable(true);
        if (i.key() == currentTargetStream) {
            ac->setChecked(true);
        }
    }
    connect(m_targetsGroup, &QActionGroup::triggered, this, [this, tid](QAction *action) {
        int targetStream = action->data().toInt();
        timelineController.assignAudioTarget(tid, targetStream);
    });
    if (m_targetsMenu->isEmpty() || possibleTargets.isEmpty()) {
        QuickMenu::popup(m_headerMenu, rootObject(), m_clickPos);
    } else {
        QuickMenu::popup(m_targetsMenu, rootObject(), m_clickPos);
    }
}

void TimelineWidget::refreshMarkerMenu()
{
    m_guideMenu->clear();
    const auto guides = pCore->currentDoc()->getGuideModel(m_uuid)->getAllMarkers();
    const double fps = pCore->getCurrentFps();
    const int currentPos = rootObject()->property("consumerPosition").toInt();
    bool atMarker = false;
    for (const auto &guide : guides) {
        auto *action = m_guideMenu->addAction(guide.comment());
        const int frame = guide.time().frames(fps);
        action->setData(frame);
        atMarker |= frame == currentPos;
        connect(action, &QAction::triggered, this, [this, frame] { timelineController.setPosition(frame); });
    }
    m_editGuideAction->setEnabled(atMarker);
}

void TimelineWidget::showRulerMenu()
{
    refreshMarkerMenu();
    QuickMenu::popup(m_timelineRulerMenu, rootObject(), m_clickPos);
}

void TimelineWidget::showTimelineMenu()
{
    refreshMarkerMenu();
    QObject::disconnect(m_addMenuConnection);
    m_addMenuConnection = connect(m_addClipMenu, &MenuModel::aboutToShow, this, [this]() {
        QPoint posInWidget = rootObject()->mapFromGlobal(m_clickPos).toPoint();
        int addClipFrame = timelineController.getMousePos(posInWidget);
        int addClipTrack = timelineController.getMouseTrack(posInWidget);
        // Calculate maximum available space on this track
        int maxSpace = timelineController.getFreeSpace(addClipTrack, addClipFrame);
        pCore->bin()->setSuggestedDuration(maxSpace);
        pCore->bin()->setReadyCallBack([this, addClipTrack, addClipFrame](const QString &clipId) {
            qDebug() << "CALLBACK TRIGGERED FOR CLIP:" << clipId;
            // Process with insertion
            timelineController.insertClips(addClipTrack, addClipFrame, QStringList(clipId), true, true);
        });
        QObject::disconnect(m_addMenuConnection);
    });
    if (m_generateMenu) {
        PluginEffects::clearMenuEntries(m_generateMenu);
        addGeneratorEntries(m_generateMenu);
        m_generateMenu->menuAction()->setVisible(!m_generateMenu->isEmpty());
    }
    QuickMenu::popup(m_timelineMenu, rootObject(), m_clickPos);
}

void TimelineWidget::showSubtitleClipMenu()
{
    QuickMenu::popup(m_timelineSubtitleClipMenu, rootObject(), m_clickPos);
}

void TimelineWidget::updateAddClipMenuStatus()
{
    int tid = timelineController.getMouseTrack();
    if (tid == -2 || tid == -1 || !model()->isTrack(tid) || model()->isAudioTrack(tid)) {
        m_addClipMenu->setEnabled(false);
    } else {
        m_addClipMenu->setEnabled(true);
    }
}

void TimelineWidget::slotChangeZoom(int value, bool zoomOnMouse)
{
    double pixelScale = QFontMetrics(QFontDatabase::systemFont(QFontDatabase::SmallestReadableFont)).maxWidth() * 2;
    timelineController.setScaleFactorOnMouse(pixelScale / comboScale[value], zoomOnMouse);
}

void TimelineWidget::slotCenterView()
{
    QMetaObject::invokeMethod(rootObject(), "centerViewOnCursor");
}

void TimelineWidget::slotFitZoom()
{
    QVariant returnedValue;
    double prevScale = timelineController.scaleFactor();
    QMetaObject::invokeMethod(rootObject(), "fitZoom", Qt::DirectConnection, Q_RETURN_ARG(QVariant, returnedValue));
    double scale = returnedValue.toDouble();
    QMetaObject::invokeMethod(rootObject(), "scrollPos", Qt::DirectConnection, Q_RETURN_ARG(QVariant, returnedValue));
    int scrollPos = returnedValue.toInt();
    if (qFuzzyCompare(prevScale, scale) && scrollPos == 0) {
        scale = m_prevScale;
        scrollPos = m_scrollPos;
    } else {
        m_prevScale = prevScale;
        m_scrollPos = scrollPos;
        scrollPos = 0;
    }
    timelineController.setScaleFactorOnMouse(scale, false);
    // Update zoom slider
    Q_EMIT timelineController.updateZoom(scale);
    QMetaObject::invokeMethod(rootObject(), "goToStart", Q_ARG(QVariant, scrollPos));
}

Mlt::Tractor *TimelineWidget::tractor()
{
    return timelineController.tractor();
}

TimelineController *TimelineWidget::controller()
{
    return &timelineController;
}

std::shared_ptr<TimelineItemModel> TimelineWidget::model()
{
    return timelineController.getModel();
}

void TimelineWidget::zoneUpdated(const QPoint &zone)
{
    timelineController.setZone(zone, false);
}

void TimelineWidget::zoneUpdatedWithUndo(const QPoint &oldZone, const QPoint &newZone)
{
    timelineController.updateZone(oldZone, newZone);
}

QPair<int, int> TimelineWidget::getAvTracksCount() const
{
    return timelineController.getAvTracksCount();
}

void TimelineWidget::slotUngrabHack()
{
    // Workaround bug: https://bugreports.qt.io/browse/QTBUG-59044
    // https://phabricator.kde.org/D5515
    QTimer::singleShot(250, this, [this]() {
        // Reset menu position, necessary if user closes the menu without selecting any action
        rootObject()->setProperty("clickFrame", -1);
        QObject::disconnect(m_addMenuConnection);
    });
    if (rootObject()->window()) {
        if (rootObject()->window()->mouseGrabberItem()) {
            rootObject()->window()->mouseGrabberItem()->ungrabMouse();
            QPoint mousePos = rootObject()->mapFromGlobal(QCursor::pos()).toPoint();
            QMetaObject::invokeMethod(rootObject(), "regainFocus", Qt::DirectConnection, Q_ARG(QVariant, mousePos));
        } else {
            QMetaObject::invokeMethod(rootObject(), "endDrag", Qt::DirectConnection);
        }
    }
}

void TimelineWidget::slotResetContextPos(QAction *)
{
    rootObject()->setProperty("clickFrame", -1);
    m_clickPos = QPoint();
}

int TimelineWidget::zoomForScale(double value) const
{
    int scale = int(100 / value);
    int ix = 13;
    while (comboScale[ix] > scale && ix > 0) {
        ix--;
    }
    return ix;
}

void TimelineWidget::focusTimeline()
{
    focusPanel();
    if (rootObject()) {
        rootObject()->setFocus(true);
    }
}

void TimelineWidget::endDrag()
{
    if (rootObject()) {
        QMetaObject::invokeMethod(rootObject(), "endBinDrag");
    }
}

void TimelineWidget::startAudioRecord(int tid)
{
    if (rootObject()) {
        QMetaObject::invokeMethod(rootObject(), "startAudioRecord", Qt::DirectConnection, Q_ARG(QVariant, tid));
    }
}

void TimelineWidget::stopAudioRecord()
{
    if (rootObject()) {
        QMetaObject::invokeMethod(rootObject(), "stopAudioRecord", Qt::DirectConnection);
    }
}

void TimelineWidget::regainFocus()
{
    if (rootObject() && rootObject()->contains(rootObject()->mapFromGlobal(QCursor::pos()))) {
        QPoint mousePos = rootObject()->mapFromGlobal(QCursor::pos()).toPoint();
        QMetaObject::invokeMethod(rootObject(), "regainFocus", Qt::DirectConnection, Q_ARG(QVariant, mousePos));
    }
}

bool TimelineWidget::hasSubtitles() const
{
    return timelineController.getModel()->hasSubtitleModel();
}

void TimelineWidget::connectSubtitleModel(bool firstConnect)
{
    qDebug() << "root context get sub model new function";
    if (!model()->hasSubtitleModel()) {
        return;
    }

    if (firstConnect) {
        rootObject()->setProperty("subtitleModel", QVariant::fromValue(model()->getSubtitleModel().get()));
        QQmlEngine::setObjectOwnership(model()->getSubtitleModel().get(), QQmlEngine::CppOwnership);
    }
}
