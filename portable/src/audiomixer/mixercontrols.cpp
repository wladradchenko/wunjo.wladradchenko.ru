// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "mixercontrols.h"
#include "audiolevels/audiolevelconfig.h"
#include "audiolevels/audiolevelstyleprovider.h"
#include "core.h"
#include "iecscale.h"
#include <QGuiApplication>
#include <QLinearGradient>

MixerControls::MixerControls(QObject *parent)
    : QObject(parent)
{
    if (pCore) {
        connect(pCore.get(), &Core::audioLevelsConfigChanged, this, &MixerControls::styleChanged);
    }
}

QVariantList MixerControls::stops() const
{
    auto &style = AudioLevelStyleProvider::instance();
    QVariantList result;
    auto append = [&](double position, const QColor &color) {
        result.append(QVariantMap{{"position", position}, {"color", color}});
    };
    if (gradient()) {
        const auto stops = style.getLevelsFillGradient(Qt::Vertical, 0).stops();
        for (auto it = stops.crbegin(); it != stops.crend(); ++it) {
            append(1 - it->first, it->second);
        }
    } else {
        const auto colors = style.getLevelsFillColors();
        const double redEnd = 1 - meterPosition(colors.yellowThreshold);
        const double yellowEnd = 1 - meterPosition(colors.greenThreshold);
        append(0, colors.red);
        // Qt Quick merges coincident gradient stops. Keep the transition below a pixel.
        append(redEnd - 0.0001, colors.red);
        append(redEnd, colors.yellow);
        append(yellowEnd - 0.0001, colors.yellow);
        append(yellowEnd, colors.green);
        append(1, colors.green);
    }
    return result;
}

QColor MixerControls::peakColor(double level) const
{
    return AudioLevelStyleProvider::instance().getPeakColor(QGuiApplication::palette(), level);
}

bool MixerControls::gradient() const
{
    return AudioLevelConfig::instance().levelStyle() == AudioLevel::LevelStyle::Gradient;
}

void MixerControls::setGradient(bool enabled)
{
    AudioLevelConfig::instance().setLevelStyle(enabled ? AudioLevel::LevelStyle::Gradient : AudioLevel::LevelStyle::Solid);
}

bool MixerControls::blocks() const
{
    return AudioLevelConfig::instance().drawBlockLines();
}

void MixerControls::setBlocks(bool enabled)
{
    AudioLevelConfig::instance().setDrawBlockLines(enabled);
}

bool MixerControls::colorful() const
{
    return AudioLevelConfig::instance().peakIndicatorStyle() == AudioLevel::PeakIndicatorStyle::Colorful;
}

void MixerControls::setColorful(bool enabled)
{
    AudioLevelConfig::instance().setPeakIndicatorStyle(enabled ? AudioLevel::PeakIndicatorStyle::Colorful : AudioLevel::PeakIndicatorStyle::Monochrome);
}

double MixerControls::meterPosition(double db) const
{
    return IEC_Scale(qBound(-100., db, 0.));
}

double MixerControls::faderPosition(double db) const
{
    return qBound(0., fromDB(qBound(-50., db, 24.)), 100.);
}

double MixerControls::faderGain(double position) const
{
    return qBound(-50., toDB(qBound(0., position, 100.)), 24.);
}

bool MixerControls::shiftPressed() const
{
    return QGuiApplication::keyboardModifiers().testFlag(Qt::ShiftModifier);
}
