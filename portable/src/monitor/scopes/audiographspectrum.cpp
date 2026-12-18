/*
    SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>
    This file is part of Wunjo. See www.wunjo.online.

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "audiographspectrum.h"
#include <QEvent>
#include "../monitormanager.h"
#include "core.h"
#include "wunjosettings.h"

#include <QQuickItem>
#include <QtConcurrentRun>
#include <cmath>

#include <mlt++/MltFilter.h>
#include <mlt++/MltFrame.h>

// Code borrowed from Shotcut's audiospectum by Brian Matherly <code@brianmatherly.com> (GPL)

static const int WINDOW_SIZE = 8000; // 6 Hz FFT bins at 48kHz

struct band
{
    float low;    // Low frequency
    float center; // Center frequency
    float high;   // High frequency
    const char *label;
};

// Preferred frequencies from ISO R 266-1997 / ANSI S1.6-1984
static const band BAND_TAB[] = {
    //     Low      Preferred  High                Band
    //     Freq      Center    Freq     Label       Num
    {1.12f, 1.25f, 1.41f, "1.25"},            //  1
    {1.41f, 1.60f, 1.78f, "1.6"},             //  2
    {1.78f, 2.00f, 2.24f, "2.0"},             //  3
    {2.24f, 2.50f, 2.82f, "2.5"},             //  4
    {2.82f, 3.15f, 3.55f, "3.15"},            //  5
    {3.55f, 4.00f, 4.44f, "4.0"},             //  6
    {4.44f, 5.00f, 6.00f, "5.0"},             //  7
    {6.00f, 6.30f, 7.00f, "6.3"},             //  8
    {7.00f, 8.00f, 9.00f, "8.0"},             //  9
    {9.00f, 10.00f, 11.00f, "10"},            // 10
    {11.00f, 12.50f, 14.00f, "12.5"},         // 11
    {14.00f, 16.00f, 18.00f, "16"},           // 12
    {18.00f, 20.00f, 22.00f, "20"},           // 13 - First in audible range
    {22.00f, 25.00f, 28.00f, "25"},           // 14
    {28.00f, 31.50f, 35.00f, "31"},           // 15
    {35.00f, 40.00f, 45.00f, "40"},           // 16
    {45.00f, 50.00f, 56.00f, "50"},           // 17
    {56.00f, 63.00f, 71.00f, "63"},           // 18
    {71.00f, 80.00f, 90.00f, "80"},           // 19
    {90.00f, 100.00f, 112.00f, "100"},        // 20
    {112.00f, 125.00f, 140.00f, "125"},       // 21
    {140.00f, 160.00f, 179.00f, "160"},       // 22
    {179.00f, 200.00f, 224.00f, "200"},       // 23
    {224.00f, 250.00f, 282.00f, "250"},       // 24
    {282.00f, 315.00f, 353.00f, "315"},       // 25
    {353.00f, 400.00f, 484.00f, "400"},       // 26
    {484.00f, 500.00f, 560.00f, "500"},       // 27
    {560.00f, 630.00f, 706.00f, "630"},       // 28
    {706.00f, 800.00f, 897.00f, "800"},       // 29
    {897.00f, 1000.00f, 1121.00f, "1k"},      // 30
    {1121.00f, 1250.00f, 1401.00f, "1.3k"},   // 31
    {1401.00f, 1600.00f, 1794.00f, "1.6k"},   // 32
    {1794.00f, 2000.00f, 2242.00f, "2k"},     // 33
    {2242.00f, 2500.00f, 2803.00f, "2.5k"},   // 34
    {2803.00f, 3150.00f, 3531.00f, "3.2k"},   // 35
    {3531.00f, 4000.00f, 4484.00f, "4k"},     // 36
    {4484.00f, 5000.00f, 5605.00f, "5k"},     // 37
    {5605.00f, 6300.00f, 7062.00f, "6.3k"},   // 38
    {7062.00f, 8000.00f, 8908.00f, "8k"},     // 39
    {8908.00f, 10000.00f, 11210.00f, "10k"},  // 40
    {11210.00f, 12500.00f, 14012.00f, "13k"}, // 41
    {14012.00f, 16000.00f, 17936.00f, "16k"}, // 42
    {17936.00f, 20000.00f, 22421.00f, "20k"}, // 43 - Last in audible range
};

static const int FIRST_AUDIBLE_BAND_INDEX = 12;
static const int LAST_AUDIBLE_BAND_INDEX = 42;
static const int AUDIBLE_BAND_COUNT = LAST_AUDIBLE_BAND_INDEX - FIRST_AUDIBLE_BAND_INDEX + 1;
const float log_factor = 1.0f / log10f(1.0f / 127);

static inline float levelToDB(float dB)
{
    if (dB <= 0) {
        return 0;
    }
    return (1.0f - log10f(dB) * log_factor);
}

AudioGraphSpectrum::AudioGraphSpectrum(MonitorManager *manager, QObject *parent)
    : QuickPanel(Core::sharedQmlEngine(), parent)
    , m_manager(manager)
    , m_filter(std::make_unique<Mlt::Filter>(pCore->getProjectProfile(), "fft"))
{
    const bool available = m_filter->is_valid();
    if (available) {
        m_filter->set("window_size", WINDOW_SIZE);
    } else {
        WunjoSettings::setEnableaudiospectrum(false);
    }
    QStringList frequencies;
    for (int i = FIRST_AUDIBLE_BAND_INDEX; i <= LAST_AUDIBLE_BAND_INDEX; ++i) {
        frequencies << QString::fromLatin1(BAND_TAB[i].label);
    }
    setInitialProperties({{"frequencies", frequencies}, {"available", available}, {"active", WunjoSettings::enableaudiospectrum()}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("AudioSpectrumPanel"));
    connect(rootObject(), SIGNAL(activationRequested(bool)), this, SLOT(activate(bool)));
    connect(&m_worker, &QFutureWatcher<QVector<float>>::finished, this, [this] {
        const auto levels = m_worker.result();
        if (!levels.isEmpty() && m_visible && WunjoSettings::enableaudiospectrum()) {
            rootObject()->setProperty("bands", QVariant::fromValue(levels));
        }
        m_busy = false;
        processNext();
    });
}

AudioGraphSpectrum::~AudioGraphSpectrum()
{
    m_worker.waitForFinished();
}

void AudioGraphSpectrum::dockVisible(bool visible)
{
    m_visible = visible;
    if (visible && WunjoSettings::enableaudiospectrum() && m_filter->is_valid()) {
        connect(m_manager, &MonitorManager::frameDisplayed, this, &AudioGraphSpectrum::enqueue, Qt::UniqueConnection);
    } else {
        disconnect(m_manager, &MonitorManager::frameDisplayed, this, &AudioGraphSpectrum::enqueue);
        m_pending.clear();
    }
}

void AudioGraphSpectrum::activate(bool enable)
{
    enable = enable && m_filter->is_valid();
    WunjoSettings::setEnableaudiospectrum(enable);
    rootObject()->setProperty("active", enable);
    dockVisible(m_visible);
}

void AudioGraphSpectrum::enqueue(const SharedFrame &frame)
{
    if (!m_visible || !WunjoSettings::enableaudiospectrum() || !frame.is_valid() || frame.get_audio_samples() < 1) {
        return;
    }
    if (m_pending.size() == 3) {
        m_pending.removeFirst();
    }
    m_pending.append(frame);
    processNext();
}

void AudioGraphSpectrum::processNext()
{
    if (m_busy || m_pending.isEmpty()) {
        return;
    }
    m_busy = true;
    m_worker.setFuture(QtConcurrent::run(&AudioGraphSpectrum::processSpectrum, this, m_pending.takeFirst()));
}

QVector<float> AudioGraphSpectrum::processSpectrum(const SharedFrame &frame)
{
    mlt_audio_format format = mlt_audio_s16;
    int channels = frame.get_audio_channels();
    int frequency = frame.get_audio_frequency();
    int samples = frame.get_audio_samples();
    Mlt::Frame copy = frame.clone(true, false, false);
    // Raw producers can deliver interleaved float audio without a consumer conversion callback.
    if (!copy.get_frame()->convert_audio && frame.get_audio_format() != mlt_audio_s16 && frame.get_audio_format() != mlt_audio_float) {
        Mlt::Filter converter(m_filter->get_profile(), "audioconvert");
        if (!converter.is_valid()) {
            return {};
        }
        converter.process(copy);
    }
    m_filter->process(copy);
    copy.get_audio(format, frequency, channels, samples);
    if (!samples || !format) {
        return {};
    }
    QVector<float> bands(AUDIBLE_BAND_COUNT);
    auto *bins = static_cast<float *>(m_filter->get_data("bins"));
    int bin_count = m_filter->get_int("bin_count");
    float bin_width = float(m_filter->get_double("bin_width"));

    if (!bins || bin_count <= 0 || bin_width <= 0) {
        return {};
    }
    int band = 0;
    bool firstBandFound = false;
    for (int bin = 0; bin < bin_count; bin++) {
        // Loop through all the FFT bins and align bin frequencies with
        // band frequencies.
        float F = bin_width * bin;

        if (!firstBandFound) {
            // Skip bins that come before the first band.
            if (BAND_TAB[band + FIRST_AUDIBLE_BAND_INDEX].low > F) {
                continue;
            } else {
                firstBandFound = true;
                bands[band] = bins[bin];
            }
        } else if (BAND_TAB[band + FIRST_AUDIBLE_BAND_INDEX].high < F) {
            // This bin is outside of this band - move to the next band.
            band++;
            if ((band + FIRST_AUDIBLE_BAND_INDEX) > LAST_AUDIBLE_BAND_INDEX) {
                // Skip bins that come after the last band.
                break;
            }
            bands[band] = bins[bin];
        } else if (bands[band] < bins[bin]) {
            // Pick the highest bin level within this band to represent the
            // whole band.
            bands[band] = bins[bin];
        }
    }

    // At this point, bands contains the magnitude of the signal for each
    // band. Convert to dB.
    for (band = 0; band < bands.size(); band++) {
        float mag = bands[band];
        float dB = mag > 0.0f ? levelToDB(mag) : -100.0;
        bands[band] = dB;
    }

    return bands;
}
