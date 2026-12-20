// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QString>
#include <functional>

class QObject;

namespace PluginSetup {
// Only interactive commands may show a window. A deferred command is
// resumed once, while its original owner and project still exist.
bool defer(const QString &id, QObject *owner, std::function<void()> resume);
bool pending(const QString &id);
}
