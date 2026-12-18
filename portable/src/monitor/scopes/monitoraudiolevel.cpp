// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "monitoraudiolevel.h"
#include "sharedframe.h"

#include <cmath>
#include <limits>

void MonitorAudioLevel::onNewFrame(const SharedFrame &frame)
{
    if (!frame.is_valid()) {
        return;
    }
    // Match the MLT audiolevel filter's 200-sample window.
    const int samples = qMin(200, frame.get_audio_samples());
    const int channels = frame.get_audio_channels();
    if (samples <= 0 || channels <= 0) {
        return;
    }
    const int16_t *audio = frame.get_audio();
    if (!audio) {
        return;
    }
    QVector<double> levels(channels);
    for (int channel = 0; channel < channels; ++channel) {
        int peak = 0;
        for (int sample = 0; sample < samples; ++sample) {
            peak = qMax(peak, std::abs(int(audio[sample * channels + channel])));
        }
        levels[channel] = peak ? 20 * std::log10(double(peak) / std::numeric_limits<int16_t>::max()) : -100.;
    }
    Q_EMIT audioLevelsAvailable(levels);
}
