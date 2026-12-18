// SPDX-FileCopyrightText: 2019 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "widgets/quickpanel.h"
#include <QSet>
#include <memory>

namespace Mlt {
class Tractor;
}
class MixerChannel;
class MixerControls;
class TimelineItemModel;

class MixerManager final : public QuickPanel
{
    Q_OBJECT
public:
    explicit MixerManager(QObject *parent);
    ~MixerManager() override;
    void registerTrack(int tid, Mlt::Tractor *service, const QString &trackTag, const QString &trackName);
    void setModel(std::shared_ptr<TimelineItemModel> model);
    void cleanup();
    void connectMixer(bool visible);
    void pauseMonitoring(bool pause);
    void unsetModel();
    void checkAudioLevelVersion();
    int recordTrack() const { return m_monitorTrack; }

public Q_SLOTS:
    void recordStateChanged(int tid, bool recording);
    void monitorAudio(int tid, bool monitor);

Q_SIGNALS:
    void purgeCache();
    void clearMixers();
    void updateRecVolume();
    void showEffectStack(int tid);

private Q_SLOTS:
    void setMute(int tid, bool mute);
    void setSolo(int tid, bool solo, bool additive);
    void setCollapsed(bool collapsed);
    void setGain(int tid, double gain);
    void setBalance(int tid, int balance);
    void setCaptureVolume(int percent);
    void requestMonitor(int tid, bool monitor);

private:
    void createPanel();
    void publishTracks();
    void attachChannel(MixerChannel *channel);
    void setTrackMute(int tid, bool muted);
    void updateTrack(const QModelIndex &index, const QModelIndex &, const QList<int> &roles);
    MixerChannel *channel(int tid) const;
    std::shared_ptr<TimelineItemModel> m_model;
    QScopedPointer<MixerControls, QScopedPointerDeleteLater> m_controls;
    std::unique_ptr<MixerChannel> m_master;
    QHash<int, MixerChannel *> m_tracks;
    QVariantList m_order;
    QSet<int> m_mutedBeforeSolo;
    QSet<int> m_soloTracks;
    int m_monitorTrack{-1};
    bool m_visible{false};
    bool m_filterIsV2{false};
};
