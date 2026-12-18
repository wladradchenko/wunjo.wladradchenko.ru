// SPDX-FileCopyrightText: 2019 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "mixerchannel.hpp"
#include "capture/mediacapture.h"
#include "core.h"
#include <mlt++/MltEvent.h>
#include <mlt++/MltFilter.h>
#include <mlt++/MltTractor.h>
#include <cmath>

MixerChannel::MixerChannel(int tid, Mlt::Tractor *service, const QString &tag, const QString &name, bool dbPeak)
    : m_tid(tid)
    , m_channels(pCore->audioChannels())
    , m_maxLevels(qMax(30, int(service->get_fps() * 1.5)))
    , m_dbPeak(dbPeak)
    , m_tag(tag)
    , m_muted(tid != -1 && (service->get_int("hide") & 2))
    , m_values(m_channels, -100.)
{
    setName(name);
    setupFilters(service);
}

MixerChannel::~MixerChannel()
{
    m_listener.reset();
}

void MixerChannel::setupFilters(Mlt::Tractor *service)
{
    // Check if we already have built-in filters for this tractor
    int max = service->filter_count();
    for (int i = 0; i < max; i++) {
        std::shared_ptr<Mlt::Filter> fl(service->filter(i));
        if (!fl->is_valid()) {
            continue;
        }
        const QString filterService = fl->get("mlt_service");
        if (filterService == QLatin1String("audiolevel")) {
            m_monitorFilter = fl;
            m_monitorFilter->set("disable", 0);
        } else if (filterService == QLatin1String("volume")) {
            m_levelFilter = fl;
            m_gain = fl->get_double("level");
            if (m_tid == -1 && m_gain < -999) {
                m_muted = true;
                m_gain = fl->get_double("wunjo:muted_level");
            }
        } else if (m_channels == 2 && filterService == QLatin1String("panner")) {
            m_balanceFilter = fl;
            m_balance = qRound(fl->get_double("start") * 100) - 50;
        }
    }
    // Build default filters if not found
    if (m_levelFilter == nullptr) {
        m_levelFilter.reset(new Mlt::Filter(service->get_profile(), "volume"));
        if (m_levelFilter->is_valid()) {
            m_levelFilter->set("internal_added", 237);
            m_levelFilter->set("disable", 1);
            service->attach(*m_levelFilter.get());
        }
    }
    if (m_balanceFilter == nullptr && m_channels == 2) {
        m_balanceFilter.reset(new Mlt::Filter(service->get_profile(), "panner"));
        if (m_balanceFilter->is_valid()) {
            m_balanceFilter->set("internal_added", 237);
            m_balanceFilter->set("start", 0.5);
            m_balanceFilter->set("disable", 1);
            service->attach(*m_balanceFilter.get());
        }
    }
    // Monitoring should be appended last so that other effects are reflected in audio monitor
    if (m_monitorFilter == nullptr && m_tid != -1) {
        m_monitorFilter.reset(new Mlt::Filter(service->get_profile(), "audiolevel"));
        if (m_monitorFilter->is_valid()) {
            m_monitorFilter->set("iec_scale", 0);
            m_monitorFilter->set("internal_added", 237);
            if (m_dbPeak) {
                m_monitorFilter->set("dbpeak", 1);
            }
            service->attach(*m_monitorFilter.get());
        }
    }
}

void MixerChannel::setName(const QString &name)
{
    m_name = name.isEmpty() ? m_tag : m_tag + QStringLiteral(" - ") + name;
    Q_EMIT stateChanged();
}

void MixerChannel::setMuted(bool muted)
{
    if (m_muted == muted) {
        return;
    }
    if (m_tid == -1 && m_levelFilter->is_valid()) {
        if (muted) {
            m_levelFilter->set("wunjo:muted_level", m_gain);
        }
        m_levelFilter->set("level", muted ? -1000. : m_gain);
        m_levelFilter->set("disable", !muted && qFuzzyIsNull(m_gain) ? 1 : 0);
        Q_EMIT filterChanged();
    }
    m_muted = muted;
    reset();
    Q_EMIT stateChanged();
}

void MixerChannel::setSolo(bool solo)
{
    if (solo != m_solo) {
        m_solo = solo;
        Q_EMIT stateChanged();
    }
}

void MixerChannel::setGain(double gain)
{
    if (m_muted || m_monitoring || !m_levelFilter->is_valid() || !std::isfinite(gain)) {
        return;
    }
    m_gain = qBound(-50., gain, 24.);
    m_levelFilter->set("level", m_gain);
    m_levelFilter->set("disable", qFuzzyIsNull(m_gain) ? 1 : 0);
    clear();
    Q_EMIT stateChanged();
    Q_EMIT filterChanged();
}

void MixerChannel::setBalance(int balance)
{
    if (m_muted || m_monitoring || !m_balanceFilter || !m_balanceFilter->is_valid()) {
        return;
    }
    m_balance = qBound(-50, balance, 50);
    m_balanceFilter->set("start", (m_balance + 50) / 100.);
    m_balanceFilter->set("disable", m_balance == 0 ? 1 : 0);
    clear();
    Q_EMIT stateChanged();
    Q_EMIT filterChanged();
}

void MixerChannel::setRecording(bool recording)
{
    m_recording = recording;
    Q_EMIT stateChanged();
}

void MixerChannel::setMonitoring(bool monitoring)
{
    if (m_monitoring == monitoring) {
        return;
    }
    m_monitoring = monitoring;
    if (monitoring) {
        m_input = connect(pCore->getAudioDevice().get(), &MediaCapture::audioLevels, this, [this](const QVector<qreal> &levels) {
            if (m_monitoring) {
                publish(levels);
            }
        });
    } else {
        disconnect(m_input);
    }
    reset();
    Q_EMIT stateChanged();
}

void MixerChannel::publish(const QVector<double> &values)
{
    if (m_muted) {
        return;
    }
    m_values = values;
    Q_EMIT levelsChanged();
}

void MixerChannel::propertyChanged(mlt_service, MixerChannel *channel, mlt_event_data data)
{
    if (strcmp(Mlt::EventData(data).to_string(), "_position") != 0) {
        return;
    }
    const auto props = MLT_FILTER_PROPERTIES(channel->m_monitorFilter->get_filter());
    const int position = mlt_properties_get_int(props, "_position");
    QVector<double> values(channel->m_channels);
    for (int i = 0; i < channel->m_channels; ++i) {
        const double level = mlt_properties_get_double(props, QStringLiteral("_audio_level.%1").arg(i).toUtf8().constData());
        values[i] = channel->m_dbPeak ? level : (level > 0 ? 20 * std::log10(level / 1.18) : -100.);
    }
    QMutexLocker lock(&channel->m_mutex);
    channel->m_levels.insert(position, std::move(values));
    if (channel->m_levels.size() > channel->m_maxLevels) {
        channel->m_levels.erase(channel->m_levels.begin());
    }
}

void MixerChannel::updateAudioLevel(int position)
{
    if (m_monitoring || !m_listener || m_muted) {
        return;
    }
    QMutexLocker lock(&m_mutex);
    auto values = m_levels.value(position);
    lock.unlock();
    publish(values.isEmpty() ? QVector<double>(m_channels, -100.) : values);
}

void MixerChannel::reset()
{
    clear();
    m_values.fill(-100., m_channels);
    Q_EMIT levelsChanged();
}

void MixerChannel::clear()
{
    QMutexLocker lock(&m_mutex);
    m_levels.clear();
}

void MixerChannel::connectMixer(bool active)
{
    if (m_tid == -1) {
        if (active) {
            connect(pCore.get(), &Core::audioLevelsAvailable, this, &MixerChannel::publish, Qt::UniqueConnection);
        } else {
            disconnect(pCore.get(), &Core::audioLevelsAvailable, this, &MixerChannel::publish);
        }
    } else if (active && !m_listener && m_monitorFilter->is_valid()) {
        m_listener.reset(m_monitorFilter->listen("property-changed", this, reinterpret_cast<mlt_listener>(propertyChanged)));
    } else if (!active) {
        m_listener.reset();
    }
    pauseMonitoring(!active);
}

void MixerChannel::pauseMonitoring(bool pause)
{
    if (m_monitorFilter && m_monitorFilter->is_valid()) {
        m_monitorFilter->set("disable", pause ? 1 : 0);
    }
}
