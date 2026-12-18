// SPDX-FileCopyrightText: 2019 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "mixermanager.hpp"
#include "capture/mediacapture.h"
#include "core.h"
#include "effects/effectsrepository.hpp"
#include "mixerchannel.hpp"
#include "mixercontrols.h"
#include "timeline2/model/timelineitemmodel.hpp"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <QQuickItem>
#include <mlt++/MltTractor.h>

MixerManager::MixerManager(QObject *parent)
    : QuickPanel(Core::sharedQmlEngine(), parent)
    , m_controls(new MixerControls)
{
    connect(this, &QuickPanel::panelVisibilityChanged, this, &MixerManager::connectMixer);
}

MixerManager::~MixerManager()
{
    connectMixer(false);
    unload();
}

void MixerManager::createPanel()
{
    setInitialProperties({{"controls", QVariant::fromValue(m_controls.data())}, {"tracks", m_order}, {"master", QVariant::fromValue(m_master.get())},
                          {"collapsed", WunjoSettings::mixerCollapse()}, {"captureVolume", WunjoSettings::audiocapturevolume()},
                          {"captureNeutral", WunjoSettings::audiocapturevolume()}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("AudioMixerPanel"));
    auto *panel = rootObject();
    connect(panel, SIGNAL(muteRequested(int,bool)), this, SLOT(setMute(int,bool)));
    connect(panel, SIGNAL(soloRequested(int,bool,bool)), this, SLOT(setSolo(int,bool,bool)));
    connect(panel, SIGNAL(monitorRequested(int,bool)), this, SLOT(requestMonitor(int,bool)));
    connect(panel, SIGNAL(effectsRequested(int)), this, SIGNAL(showEffectStack(int)));
    connect(panel, SIGNAL(collapseRequested(bool)), this, SLOT(setCollapsed(bool)));
    connect(panel, SIGNAL(volumeEdited(int,double)), this, SLOT(setGain(int,double)));
    connect(panel, SIGNAL(balanceEdited(int,int)), this, SLOT(setBalance(int,int)));
    connect(panel, SIGNAL(captureEdited(int)), this, SLOT(setCaptureVolume(int)));
}

void MixerManager::checkAudioLevelVersion()
{
    m_filterIsV2 = EffectsRepository::get()->exists(QStringLiteral("audiolevel")) && EffectsRepository::get()->getVersion(QStringLiteral("audiolevel")) > 100;
}

void MixerManager::attachChannel(MixerChannel *strip)
{
    connect(strip, &MixerChannel::filterChanged, this, [this] {
        Q_EMIT purgeCache();
        pCore->setDocumentModified();
    });
    connect(this, &MixerManager::clearMixers, strip, &MixerChannel::clear);
}

void MixerManager::registerTrack(int tid, Mlt::Tractor *service, const QString &trackTag, const QString &trackName)
{
    if (m_tracks.contains(tid)) {
        return;
    }
    auto *strip = new MixerChannel(tid, service, trackTag, trackName, m_filterIsV2);
    // Repeater releases track delegates asynchronously. Their controls and channels
    // must remain valid until the deferred deletions from unload() have run.
    strip->setParent(m_controls.data());
    attachChannel(strip);
    connect(pCore.get(), &Core::updateMixerLevels, strip, &MixerChannel::updateAudioLevel);
    strip->connectMixer(m_visible && !WunjoSettings::mixerCollapse());
    m_tracks.insert(tid, strip);
    m_order.prepend(QVariant::fromValue(strip));
    // Timeline rebuild registers all tracks in reverse order in a single event loop turn.
    if (m_order.size() == 1) {
        QMetaObject::invokeMethod(this, &MixerManager::publishTracks, Qt::QueuedConnection);
    }
}

void MixerManager::publishTracks()
{
    if (rootObject()) {
        rootObject()->setProperty("tracks", m_order);
    }
}

void MixerManager::cleanup()
{
    m_order.clear();
    publishTracks();
    // QML releases removed delegates at the end of this event loop turn.
    for (auto *strip : std::as_const(m_tracks)) {
        strip->connectMixer(false);
        strip->deleteLater();
    }
    m_tracks.clear();
    m_soloTracks.clear();
    m_mutedBeforeSolo.clear();
    m_monitorTrack = -1;
}

void MixerManager::unsetModel()
{
    if (m_model) {
        disconnect(m_model.get(), &TimelineItemModel::dataChanged, this, &MixerManager::updateTrack);
        m_model.reset();
    }
}

void MixerManager::setModel(std::shared_ptr<TimelineItemModel> model)
{
    unsetModel();
    m_model = std::move(model);
    connect(m_model.get(), &TimelineItemModel::dataChanged, this, &MixerManager::updateTrack);
    auto master = std::make_unique<MixerChannel>(-1, m_model->tractor(), i18n("Master"), QString(), m_filterIsV2);
    attachChannel(master.get());
    master->connectMixer(m_visible);
    m_master.swap(master);
    if (!rootObject()) {
        createPanel();
    } else {
        rootObject()->setProperty("master", QVariant::fromValue(m_master.get()));
    }
}

void MixerManager::updateTrack(const QModelIndex &index, const QModelIndex &, const QList<int> &roles)
{
    auto *strip = m_tracks.value(int(index.internalId()));
    if (!strip) {
        return;
    }
    if (roles.contains(TimelineModel::IsDisabledRole)) {
        strip->setMuted(index.data(TimelineModel::IsDisabledRole).toBool());
    }
    if (roles.contains(TimelineModel::NameRole)) {
        strip->setName(index.data(TimelineModel::NameRole).toString());
    }
}

MixerChannel *MixerManager::channel(int tid) const
{
    return tid == -1 ? m_master.get() : m_tracks.value(tid);
}

void MixerManager::setGain(int tid, double gain)
{
    if (auto *strip = channel(tid)) {
        strip->setGain(gain);
    }
}

void MixerManager::setBalance(int tid, int balance)
{
    if (auto *strip = channel(tid)) {
        strip->setBalance(balance);
    }
}

void MixerManager::setTrackMute(int tid, bool muted)
{
    if (m_model && m_tracks.contains(tid) && m_tracks.value(tid)->muted() != muted) {
        m_model->setTrackProperty(tid, QStringLiteral("hide"), muted ? QStringLiteral("3") : QStringLiteral("1"));
    }
}

void MixerManager::setMute(int tid, bool mute)
{
    if (tid == -1 && m_master) {
        m_master->setMuted(mute);
    } else {
        if (!m_soloTracks.isEmpty()) {
            if (mute) {
                m_mutedBeforeSolo.insert(tid);
            } else {
                m_mutedBeforeSolo.remove(tid);
            }
        }
        setTrackMute(tid, mute);
        pCore->setDocumentModified();
    }
}

void MixerManager::setSolo(int tid, bool solo, bool additive)
{
    if (!m_tracks.contains(tid)) {
        return;
    }
    const bool enteringSolo = m_soloTracks.isEmpty();
    if (solo) {
        if (!additive) {
            m_soloTracks.clear();
        }
        m_soloTracks.insert(tid);
    } else if (!m_soloTracks.remove(tid)) {
        return;
    }
    for (auto it = m_tracks.cbegin(); it != m_tracks.cend(); ++it) {
        const int id = it.key();
        if (enteringSolo && it.value()->muted()) {
            m_mutedBeforeSolo.insert(id);
        }
        const bool selected = m_soloTracks.contains(id);
        it.value()->setSolo(selected);
        setTrackMute(id, m_soloTracks.isEmpty() ? m_mutedBeforeSolo.contains(id) : !selected);
    }
    if (m_soloTracks.isEmpty()) {
        m_mutedBeforeSolo.clear();
    }
}

void MixerManager::requestMonitor(int tid, bool monitor)
{
    if (!monitor && pCore->isMediaCapturing()) {
        Q_EMIT pCore->recordAudio(tid, false);
    }
    monitorAudio(tid, monitor);
}

void MixerManager::monitorAudio(int tid, bool monitor)
{
    if (monitor && !m_tracks.contains(tid)) {
        return;
    }
    if (m_monitorTrack != -1 && m_monitorTrack != tid && monitor) {
        if (auto *old = m_tracks.value(m_monitorTrack)) {
            old->setMonitoring(false);
        }
        pCore->monitorAudio(m_monitorTrack, false);
    } else {
        pCore->getAudioDevice()->switchMonitorState(monitor);
    }
    m_monitorTrack = monitor ? tid : -1;
    if (auto *strip = m_tracks.value(tid)) {
        strip->setMonitoring(monitor);
    }
    if (monitor && rootObject()) {
        rootObject()->setProperty("captureNeutral", WunjoSettings::audiocapturevolume());
        rootObject()->setProperty("captureVolume", WunjoSettings::audiocapturevolume());
    }
    pCore->monitorAudio(tid, monitor);
}

void MixerManager::setCaptureVolume(int percent)
{
    percent = qBound(0, percent, 100);
    WunjoSettings::setAudiocapturevolume(percent);
    rootObject()->setProperty("captureVolume", percent);
    Q_EMIT updateRecVolume();
}

void MixerManager::recordStateChanged(int tid, bool recording)
{
    if (auto *strip = m_tracks.value(tid)) {
        strip->setRecording(recording);
    }
    Q_EMIT pCore->switchTimelineRecord(recording);
}

void MixerManager::setCollapsed(bool collapsed)
{
    WunjoSettings::setMixerCollapse(collapsed);
    rootObject()->setProperty("collapsed", collapsed);
    connectMixer(m_visible);
}

void MixerManager::connectMixer(bool visible)
{
    m_visible = visible;
    for (auto *strip : std::as_const(m_tracks)) {
        strip->connectMixer(visible && !WunjoSettings::mixerCollapse());
    }
    if (m_master) {
        m_master->connectMixer(visible);
    }
}

void MixerManager::pauseMonitoring(bool pause)
{
    for (auto *strip : std::as_const(m_tracks)) {
        strip->pauseMonitoring(pause || !m_visible || WunjoSettings::mixerCollapse());
    }
    if (m_master) {
        m_master->pauseMonitoring(pause || !m_visible);
    }
}
