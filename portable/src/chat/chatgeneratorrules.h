// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QJsonObject>
#include <QStringList>

struct PluginGenerator;
struct PluginMediaKind;

namespace ChatGeneratorRules {
QStringList kindNames(const QJsonObject &entries, const PluginMediaKind &kind);
int allowed(const PluginMediaKind &kind, const QJsonObject &values);
QString gate(const PluginGenerator &generator, const QJsonObject &values, const QJsonObject &answer, int *price = nullptr);
QString missing(const PluginGenerator &generator, const QJsonObject &values);
}
