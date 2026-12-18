/*
SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>

This file is part of Wunjo. See www.wunjo.online.

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "definitions.h"

namespace TranscodeSeek
{
struct TranscodeInfo
{
    QString url;
    ClipType::ProducerType type{ClipType::Unknown};
    std::pair<int, int> fps_info{};
    QString vCodec;
};

struct Encoding
{
    QString beforeInput;
    QString parameters;
};

Encoding encoding(const QString &profile, const TranscodeInfo &clip);
}
