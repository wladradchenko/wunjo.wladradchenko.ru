/*
SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "pluginmanifest.h"

namespace PluginAbout {
QList<QPair<QString, QString>> usageSteps(const PluginManifest &manifest);
QString html(const PluginManifest &manifest);
}
