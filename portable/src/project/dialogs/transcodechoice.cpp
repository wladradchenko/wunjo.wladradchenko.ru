// SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "transcodechoice.h"
#include "wunjosettings.h"
#include <KConfigGroup>
#include <KLocalizedString>
#include <QStandardPaths>

using namespace Qt::StringLiterals;

namespace {
QString accelerator(const QString &params)
{
    if (params.contains(u"h264_nvenc")) {
        return u"nvenc"_s;
    }
    return params.contains(u"h264_vaapi") ? u"vaapi"_s : QString();
}
}

TranscodeChoice::TranscodeChoice(bool userRequest, bool forceReplace, bool showReplace)
{
    KConfig config(u"transcodingrc"_s, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    m_profiles = config.group("intermediate").entryMap();
    for (auto it = m_profiles.cbegin(); it != m_profiles.cend(); ++it) {
        if (it.value().endsWith(u";audio")) {
            m_audioProfile = it.value();
            break;
        }
    }
    m_profile = WunjoSettings::transcodeFriendly();
    if (m_profile.isEmpty()) {
        m_profile = u"Lossy x264 I frame only"_s;
        const auto codecs = WunjoSettings::supportedHWCodecs();
        if (codecs.contains(u"h264_nvenc"_s)) {
            m_profile += u" (NVidia GPU)"_s;
        } else if (codecs.contains(u"h264_vaapi"_s)) {
            m_profile += u" (VAAPI GPU)"_s;
        }
    }
    if (!m_profiles.contains(m_profile)) {
        m_profile = m_profiles.keys().value(0);
    }
    m_initial = {{u"profiles"_s, m_profiles.keys()}, {u"userRequest"_s, userRequest}, {u"showReplace"_s, showReplace},
                 {u"replace"_s, forceReplace || WunjoSettings::transcodingReplace()}};
}

void TranscodeChoice::setProfile(const QString &name)
{
    if (m_profiles.contains(name) && name != m_profile) {
        m_profile = name;
        Q_EMIT profileChanged();
    }
}

QString TranscodeChoice::action(const QString &name) const
{
    const auto params = m_profiles.value(name);
    if (params.endsWith(u";audio")) {
        return i18n("Audio transcode");
    }
    return params.endsWith(u";video") ? i18n("Video transcode") : i18n("Transcode");
}

void TranscodeChoice::rememberProfile() const
{
    if (m_profiles.value(m_profile).endsWith(u";av")) {
        WunjoSettings::setTranscodeFriendly(m_profile);
    }
}

TranscodeSeek::Encoding TranscodeChoice::encoding(const TranscodeSeek::TranscodeInfo &clip) const
{
    const auto selected = m_profiles.value(m_profile);
    const bool audio = clip.type == ClipType::Audio && !selected.endsWith(u";audio") && !m_audioProfile.isEmpty();
    return TranscodeSeek::encoding(audio ? m_audioProfile : selected, clip);
}

void TranscodeChoice::addClip(const QString &id, const TranscodeSeek::TranscodeInfo &info, const QString &suffix, const QString &message)
{
    if (m_clips.contains(id)) {
        return;
    }
    m_clips.insert(id, {info, suffix});
    m_sources.append(info.url);
    if (!message.isEmpty() && m_message.size() < 120) {
        if (!m_message.isEmpty()) {
            m_message += u'\n';
        }
        QString plain = message;
        m_message += plain.remove(u"<b>"_s).remove(u"</b>"_s);
    }
    const QString current = m_profiles.value(m_profile);
    QString streamType;
    if (m_sources.size() == 1) {
        if (info.type == ClipType::Audio) {
            streamType = u";audio"_s;
        } else if (info.type == ClipType::Video) {
            streamType = u";video"_s;
        }
    } else if ((info.type != ClipType::Audio && current.endsWith(u";audio")) || (info.type != ClipType::Video && current.endsWith(u";video"))) {
        streamType = u";av"_s;
    }
    if (!streamType.isEmpty() && !current.endsWith(streamType)) {
        const auto device = accelerator(current);
        for (auto it = m_profiles.cbegin(); it != m_profiles.cend(); ++it) {
            if (it.value().endsWith(streamType) && (streamType == u";audio" || accelerator(it.value()) == device)) {
                setProfile(it.key());
                break;
            }
        }
    }
    Q_EMIT sourcesChanged();
}
