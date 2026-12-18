/*
    SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "encodingprofilesmanager.h"

#include <KConfig>
#include <KConfigGroup>
#include <QStandardPaths>

QStringList EncodingProfilesManager::hardwareCodecs()
{
    QStringList codecs;
#if defined(Q_OS_WIN)
    codecs << "h264_nvenc";
    codecs << "hevc_nvenc";
    codecs << "av1_nvenc";
    codecs << "h264_amf";
    codecs << "hevc_amf";
    codecs << "av1_amf";
    codecs << "h264_qsv";
    codecs << "hevc_qsv";
    codecs << "vp9_qsv";
    codecs << "av1_qsv";
#elif defined(Q_OS_MAC)
    codecs << "h264_videotoolbox";
    codecs << "hevc_videotoolbox";
#else
    codecs << "h264_nvenc";
    codecs << "hevc_nvenc";
    codecs << "av1_nvenc";
    codecs << "h264_vaapi";
    codecs << "hevc_vaapi";
    codecs << "vp9_vaapi";
#endif
    return codecs;
}

QString EncodingProfilesManager::configGroupName(ProfileType type)
{
    QString groupName;
    switch (type) {
    case ProfileType::ProxyClips:
        groupName = QStringLiteral("proxy");
        break;
    case ProfileType::ProxyAlphaClips:
        groupName = QStringLiteral("proxy-alpha");
        break;
    case ProfileType::V4LCapture:
        groupName = QStringLiteral("video4linux");
        break;
    case ProfileType::ScreenCapture:
        groupName = QStringLiteral("screengrab");
        break;
    case ProfileType::DecklinkCapture:
        groupName = QStringLiteral("decklink");
        break;
    case ProfileType::TimelinePreview:
    default:
        groupName = QStringLiteral("timelinepreview");
        break;
    }
    return groupName;
}

QMap<QString, QString> EncodingProfilesManager::profiles(ProfileType type)
{
    KConfig config(QStringLiteral("encodingprofiles.rc"), KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    return KConfigGroup(&config, configGroupName(type)).entryMap();
}

QString EncodingProfilesManager::hardwareCodec(const QString &profile)
{
    const auto tokens = profile.section(QLatin1Char(';'), 0, 0).split(QLatin1Char(' '), Qt::SkipEmptyParts);
    for (const auto &token : tokens) {
        if (token.startsWith(QLatin1String("vcodec=")) || token.startsWith(QLatin1String("codec:v=")) || token.startsWith(QLatin1String("c:v="))) {
            const auto codec = token.section(QLatin1Char('='), 1);
            return hardwareCodecs().contains(codec) ? codec : QString();
        }
    }
    return {};
}

bool EncodingProfilesManager::matchesFrameRate(const QString &profile, double fps)
{
    const auto tokens = profile.section(QLatin1Char(';'), 0, 0).split(QLatin1Char(' '), Qt::SkipEmptyParts);
    for (const auto &token : tokens) {
        if (token.startsWith(QLatin1String("r="))) {
            const auto value = QStringView(token).sliced(2).toDouble();
            return value <= 0 || qAbs(value - fps) <= 0.01;
        }
    }
    return true;
}
