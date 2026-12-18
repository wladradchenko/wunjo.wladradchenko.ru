/*
    SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QMap>
#include <QStringList>

class EncodingProfilesManager
{
public:
    enum ProfileType { ProxyClips = 0, ProxyAlphaClips, TimelinePreview, V4LCapture, ScreenCapture, DecklinkCapture };
    static QString configGroupName(ProfileType type);
    static QMap<QString, QString> profiles(ProfileType type);
    static QStringList hardwareCodecs();
    static QString hardwareCodec(const QString &profile);
    static bool matchesFrameRate(const QString &profile, double fps);
};
