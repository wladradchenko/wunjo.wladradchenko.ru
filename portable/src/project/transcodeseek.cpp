/*
SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>

This file is part of Wunjo. See www.wunjo.online.

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "transcodeseek.h"

#include <QStringList>

using namespace Qt::StringLiterals;

namespace {
void disableAudio(QStringList &options)
{
    for (const auto &key : {u"-codec:a"_s, u"-c:a"_s, u"-ab"_s, u"-b:a"_s}) {
        const auto index = options.indexOf(key);
        if (index >= 0 && index + 1 < options.size()) {
            options.remove(index, 2);
        }
    }
    if (!options.contains(u"-an"_s)) {
        options.prepend(u"-an"_s);
    }
}

void applyFrameRate(QStringList &options, const std::pair<int, int> &fps)
{
    if (options.isEmpty() || fps.first <= 0 || fps.second <= 0) {
        return;
    }
    const auto filter = u"fps=fps=%1/%2"_s.arg(fps.first).arg(fps.second);
    for (const auto &key : {u"-vf"_s, u"-filter:v"_s, u"-f:v"_s}) {
        const auto index = options.indexOf(key);
        if (index >= 0 && index + 1 < options.size()) {
            options[index + 1].append(u',').append(filter);
            return;
        }
    }
    options.insert(options.size() - 1, u"-filter:v"_s);
    options.insert(options.size() - 1, filter);
}
}

TranscodeSeek::Encoding TranscodeSeek::encoding(const QString &profile, const TranscodeInfo &clip)
{
    QStringList options = profile.section(u';', 0, 0).split(u' ', Qt::SkipEmptyParts);
    const auto input = options.indexOf(u"-i"_s);
    QStringList before;
    if (input >= 0) {
        before = options.first(input);
        options = options.sliced(input + 1);
    }
    before.append(u"-noautorotate"_s);
    if (clip.type == ClipType::Video && profile.endsWith(u";av")) {
        disableAudio(options);
    }
    if (clip.type != ClipType::Audio && !profile.endsWith(u";audio")) {
        applyFrameRate(options, clip.fps_info);
        const auto nvenc = options.indexOf(u"h264_nvenc"_s);
        if (nvenc >= 0 && clip.vCodec.contains(u"p10")) {
            // H.264 NVENC needs 8-bit input.
            options.insert(nvenc + 1, u"-pix_fmt"_s);
            options.insert(nvenc + 2, u"yuv420p"_s);
        }
    }
    return {before.join(u' '), options.join(u' ')};
}
