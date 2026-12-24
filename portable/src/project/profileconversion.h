// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QDomDocument>
#include <functional>

class ProfileInfo;

namespace ProfileConversion {
// A project includes the bin and its embedded sources. A playable MLT playlist alone is insufficient.
bool valid(const QDomDocument &doc);
bool apply(QDomDocument &doc, const ProfileInfo &profile, const QString &path, double sourceFps, const std::function<QString(int)> &framesToClock);
bool write(const QDomDocument &doc, const QString &path);
}
