// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QVariant>
#include <optional>
#include <unordered_map>

namespace ClipStabilize {
using Parameters = std::unordered_map<QString, QVariant>;
std::optional<Parameters> requestParameters();
}
