// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QStringList>

namespace TextClip {
// Keep the qtext producer, its editor and thumbnail clones in sync.
inline const QStringList properties{"text", "fgcolour", "bgcolour", "olcolour", "outline", "pad", "family", "size", "style", "weight"};
}
