// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "mediasettings.h"
#include "core.h"
#include "dialogs/encodingprofilesmanager.h"
#include "encodingprofilesettings.h"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <QAudioDevice>
#include <QFile>
#include <QGuiApplication>
#include <QProcess>
#include <QRegularExpression>
#include <QScreen>
#include <QStandardPaths>
#include <mlt++/Mlt.h>

using namespace Qt::StringLiterals;

namespace
{
QVariantMap choice(const QString &name, const QVariant &value)
{
    return {{u"name"_s, name}, {u"value"_s, value}};
}

int indexOf(const QVariantList &items, const QVariant &value)
{
    for (int i = 0; i < items.size(); ++i) {
        if (items.at(i).toMap().value(u"value"_s) == value) {
            return i;
        }
    }
    return -1;
}

QStringList decklinkDevices(Mlt::Service &service)
{
    QStringList result;
    if (service.is_valid()) {
        service.set("list_devices", 1);
        const int count = service.get_int("devices");
        for (int i = 0; i < count; ++i) {
            result << QString::fromUtf8(service.get(qPrintable(u"device.%1"_s.arg(i))));
        }
    }
    return result;
}

QString profilePrefix(int category)
{
    return category == EncodingProfilesManager::ScreenCapture ? u"grab_"_s : u"decklink_"_s;
}
}

MediaSettings::MediaSettings(bool gpuAllowed, EncodingProfileSettings *profiles, QObject *parent)
    : SettingsDraft({u"play_monitor_on_click"_s, u"fullscreen_monitor"_s, u"mirrorMonitorOnFullscreen"_s, u"gpu_accel"_s,
                     u"audiodrivername"_s, u"audiodevicename"_s, u"audiobackend"_s, u"external_display"_s, u"blackmagic_output_device"_s,
                     u"grab_capture_type"_s, u"grab_follow_mouse"_s, u"grab_hide_frame"_s, u"grab_hide_mouse"_s, u"grab_offsetx"_s,
                     u"grab_offsety"_s, u"grab_width"_s, u"grab_height"_s, u"grab_fps"_s, u"grab_profile"_s, u"grab_parameters"_s,
                     u"grab_extension"_s, u"decklink_capturedevice"_s, u"decklink_profile"_s, u"decklink_filename"_s,
                     u"decklink_parameters"_s, u"decklink_extension"_s, u"defaultaudiocapture"_s, u"audiocapturevolume"_s,
                     u"audiocapturechannels"_s, u"audiocapturesamplerate"_s, u"audiocapturesampleformat"_s, u"disablereccountdown"_s}, parent)
    , m_profiles(profiles)
    , m_gpuAllowed(gpuAllowed)
{
    loadPlaybackDevices();
    if (WunjoSettings::decklink_device_found()) {
        refreshDecklink();
    }
    if (!gpuAllowed) {
        m_defaults[u"gpu_accel"_s] = m_saved.value(u"gpu_accel"_s);
    }
    connect(qGuiApp, &QGuiApplication::screenAdded, this, &MediaSettings::screensChanged);
    connect(qGuiApp, &QGuiApplication::screenRemoved, this, &MediaSettings::screensChanged);
    connect(&m_audio, &QMediaDevices::audioInputsChanged, this, [this] {
        Q_EMIT inputsChanged();
        Q_EMIT formatsChanged();
    });
    connect(profiles, &EncodingProfileSettings::profilesChanged, this, &MediaSettings::refreshProfiles);
}

bool MediaSettings::restartRequired() const
{
    return modified(u"gpu_accel"_s);
}

int MediaSettings::captureTab() const
{
    return qBound(0, WunjoSettings::defaultcapture(), 2);
}

void MediaSettings::refreshDecklink()
{
    Mlt::Profile profile;
    Mlt::Producer input(profile, "decklink");
    Mlt::Consumer output(profile, "decklink");
    m_decklinkInputs = decklinkDevices(input);
    m_decklinkOutputs = decklinkDevices(output);
    WunjoSettings::setDecklink_device_found(!m_decklinkInputs.isEmpty() || !m_decklinkOutputs.isEmpty());
    Q_EMIT decklinkChanged();
}

QVariantList MediaSettings::screens() const
{
    QVariantList items{choice(i18n("auto"), QString())};
    const auto screens = QGuiApplication::screens();
    for (int i = 0; i < screens.size(); ++i) {
        auto *screen = screens.at(i);
        auto name = screen->name().isEmpty() ? i18n("Monitor %1", i + 1) : u"%1: %2"_s.arg(i + 1).arg(screen->name());
        if (!screen->model().isEmpty()) {
            name += u" - "_s + screen->model();
        }
        if (!screen->manufacturer().isEmpty()) {
            name += u" ("_s + screen->manufacturer() + u')';
        }
        items.append(choice(name, u"%1:%2"_s.arg(i).arg(screen->serialNumber())));
    }
    return items;
}

void MediaSettings::loadPlaybackDevices()
{
    m_drivers.append(choice(i18n("Automatic"), QString()));
#ifdef Q_OS_WIN
    m_drivers << choice(u"DirectSound"_s, u"directsound"_s) << choice(u"WinMM"_s, u"winmm"_s) << choice(u"Wasapi"_s, u"wasapi"_s);
#elif !defined(Q_OS_MACOS)
    m_drivers << choice(i18n("ALSA"), u"alsa"_s) << choice(i18n("PulseAudio"), u"pulseaudio"_s) << choice(i18n("PipeWire"), u"pipewire"_s)
              << choice(i18n("OSS"), u"dsp"_s) << choice(i18n("Esound Daemon"), u"esd"_s) << choice(i18n("ARTS Daemon"), u"artsc"_s);
#endif
    m_backends.append(choice(i18n("SDL"), WunjoSettings::sdlAudioBackend()));
    auto consumers = WunjoSettings::consumerslist();
    if (consumers.isEmpty()) {
        std::unique_ptr<Mlt::Properties> available(pCore->getMltRepository()->consumers());
        for (int i = 0; i < available->count(); ++i) {
            consumers << QString::fromUtf8(available->get_name(i));
        }
        WunjoSettings::setConsumerslist(consumers);
    }
    if (consumers.contains(u"rtaudio"_s)) {
        m_backends.append(choice(i18n("RtAudio"), u"rtaudio"_s));
    }
    if (m_defaults.value(u"audiobackend"_s).toString().isEmpty()) {
        m_defaults[u"audiobackend"_s] = WunjoSettings::sdlAudioBackend();
    }
    m_devices.append(choice(i18n("Default"), QString()));
#ifdef Q_OS_LINUX
    QFile pcm(u"/proc/asound/pcm"_s);
    if (pcm.open(QIODevice::ReadOnly)) {
        const auto lines = QString::fromLocal8Bit(pcm.readAll()).split(u'\n');
        for (const auto &line : lines) {
            if (line.contains(u"playback")) {
                const auto id = line.section(u':', 0, 0);
                m_devices.append(choice(line.section(u':', 1, 1).trimmed(), u"plughw:%1,%2"_s.arg(id.section(u'-', 0, 0).toInt()).arg(id.section(u'-', 1, 1).toInt())));
            }
        }
    } else if (const auto aplay = QStandardPaths::findExecutable(u"aplay"_s); !aplay.isEmpty()) {
        auto *process = new QProcess(this);
        auto environment = QProcessEnvironment::systemEnvironment();
        environment.insert(u"LC_ALL"_s, u"C"_s);
        process->setProcessEnvironment(environment);
        connect(process, &QProcess::finished, this, [this, process] {
            const auto lines = QString::fromLocal8Bit(process->readAllStandardOutput()).split(u'\n');
            const QRegularExpression pattern(u"^card (\\d+): .*device (\\d+): (.*)$"_s);
            for (const auto &line : lines) {
                auto match = pattern.match(line);
                if (match.hasMatch()) {
                    m_devices.append(choice(match.captured(3), u"plughw:%1,%2"_s.arg(match.captured(1), match.captured(2))));
                }
            }
            Q_EMIT devicesChanged();
            process->deleteLater();
        });
        process->start(aplay, {u"-l"_s});
    }
#endif
}

QStringList MediaSettings::inputs() const
{
    return pCore->getAudioCaptureDevices();
}

QAudioDevice MediaSettings::inputDevice() const
{
    const auto name = m_values.value(u"defaultaudiocapture"_s).toString();
    const auto devices = QMediaDevices::audioInputs();
    for (const auto &device : devices) {
        if (device.description() == name) {
            return device;
        }
    }
    return QMediaDevices::defaultAudioInput();
}

QVariantMap MediaSettings::formats() const
{
    QVariantList channels, rates, formats;
    const auto device = inputDevice();
    if (!device.isNull()) {
        const auto preferred = device.preferredFormat();
        const int max = qMax(preferred.channelCount(), qMin(6, device.maximumChannelCount()));
        for (int i = qMax(1, device.minimumChannelCount()); i <= max; ++i) {
            const auto label = i == 1 ? i18n("Mono (1 channel)") : i == 2 ? i18n("Stereo (2 channels)") : i18n("%1 channels", i);
            channels.append(choice(label, i));
        }
        QList<int> candidates{44100, 48000, 96000, preferred.sampleRate()};
        if (device.maximumSampleRate() < 44100) {
            candidates.append(device.maximumSampleRate());
        }
        std::sort(candidates.begin(), candidates.end());
        for (int rate : std::as_const(candidates)) {
            if (rate >= device.minimumSampleRate() && rate <= device.maximumSampleRate() && indexOf(rates, rate) < 0) {
                rates.append(choice(i18n("%1 Hz", rate), rate));
            }
        }
        const auto sampleFormats = device.supportedSampleFormats();
        for (auto format : sampleFormats) {
            switch (format) {
            case QAudioFormat::UInt8: formats.append(choice(i18n("Unsigned 8 bit"), int(format))); break;
            case QAudioFormat::Int16: formats.append(choice(i18n("Signed 16 bit"), int(format))); break;
            case QAudioFormat::Int32: formats.append(choice(i18n("Signed 32 bit"), int(format))); break;
            case QAudioFormat::Float: formats.append(choice(i18n("Float"), int(format))); break;
            default: break;
            }
        }
    }
    return {{u"audiocapturechannels"_s, channels}, {u"audiocapturesamplerate"_s, rates}, {u"audiocapturesampleformat"_s, formats}};
}

void MediaSettings::selectInput(const QString &name)
{
    setValue(u"defaultaudiocapture"_s, name);
    updateInput(false);
}

void MediaSettings::useDeviceDefaults()
{
    updateInput(true);
}

void MediaSettings::updateInput(bool defaults)
{
    Q_EMIT formatsChanged();
    const auto preferred = inputDevice().preferredFormat();
    const QVariantMap fallback{{u"audiocapturechannels"_s, preferred.channelCount()}, {u"audiocapturesamplerate"_s, preferred.sampleRate()},
                               {u"audiocapturesampleformat"_s, int(preferred.sampleFormat())}};
    const auto available = formats();
    for (auto it = available.cbegin(); it != available.cend(); ++it) {
        const auto choices = it.value().toList();
        if (!choices.isEmpty() && (defaults || indexOf(choices, m_values.value(it.key())) < 0)) {
            const int index = qMax(0, indexOf(choices, fallback.value(it.key())));
            setValue(it.key(), choices.at(index).toMap().value(u"value"_s));
        }
    }
}

void MediaSettings::selectProfile(int category, int index)
{
    const auto profiles = m_profiles->encodingProfiles(category);
    if (index < 0 || index >= profiles.size()) {
        return;
    }
    const auto entry = profiles.at(index).toMap();
    const auto prefix = profilePrefix(category);
    setValue(prefix + u"profile"_s, index);
    setValue(prefix + u"parameters"_s, entry.value(u"params"_s));
    setValue(prefix + u"extension"_s, entry.value(u"extension"_s));
}

void MediaSettings::refreshProfiles(int category, const QString &previous, const QString &replacement)
{
    if (category != EncodingProfilesManager::ScreenCapture && category != EncodingProfilesManager::DecklinkCapture) {
        return;
    }
    const auto prefix = profilePrefix(category);
    QString current = m_values.value(prefix + u"parameters"_s).toString() + u';' + m_values.value(prefix + u"extension"_s).toString();
    if (previous == current) {
        current = replacement;
    }
    const auto entries = m_profiles->encodingProfiles(category);
    for (int i = 0; i < entries.size(); ++i) {
        const auto entry = entries.at(i).toMap();
        if (entry.value(u"params"_s).toString() + u';' + entry.value(u"extension"_s).toString() == current) {
            selectProfile(category, i);
            return;
        }
    }
    if (entries.isEmpty()) {
        setValue(prefix + u"profile"_s, -1);
        setValue(prefix + u"parameters"_s, QString());
        setValue(prefix + u"extension"_s, QString());
    } else {
        selectProfile(category, 0);
    }
}

void MediaSettings::restoreDefaults()
{
    SettingsDraft::restoreDefaults();
    updateInput(false);
}

void MediaSettings::apply()
{
    for (const auto category : {EncodingProfilesManager::ScreenCapture, EncodingProfilesManager::DecklinkCapture}) {
        const auto prefix = profilePrefix(category);
        if (m_values.value(prefix + u"parameters"_s).toString().isEmpty()) {
            selectProfile(category, m_values.value(prefix + u"profile"_s).toInt());
        }
    }
    const bool external = modified(u"external_display"_s) || (m_values.value(u"external_display"_s).toBool() && modified(u"blackmagic_output_device"_s));
    const bool fullReset = external || modified(u"audiobackend"_s);
    if (modified(u"audiodrivername"_s) && m_values.value(u"audiodrivername"_s).toString() != u"alsa") {
        setValue(u"audiodevicename"_s, QString());
    }
    const bool playback = fullReset || modified(u"audiodrivername"_s) || modified(u"audiodevicename"_s);
    const bool recording = modified(u"defaultaudiocapture"_s) || modified(u"audiocapturechannels"_s) || modified(u"audiocapturevolume"_s)
        || modified(u"audiocapturesamplerate"_s) || modified(u"audiocapturesampleformat"_s);
    if (playback) {
        WunjoSettings::setAudio_driver(qMax(0, indexOf(m_drivers, m_values.value(u"audiodrivername"_s))));
        WunjoSettings::setAudio_device(qMax(0, indexOf(m_devices, m_values.value(u"audiodevicename"_s))));
        WunjoSettings::setAudio_backend(qMax(0, indexOf(m_backends, m_values.value(u"audiobackend"_s))));
    }
    SettingsDraft::apply();
    if (recording) {
        pCore->resetAudioMonitoring();
    }
    if (playback) {
        Q_EMIT resetConsumer(fullReset);
    }
}
