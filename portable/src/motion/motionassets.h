// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QJsonObject>
#include <QVariantMap>

namespace MotionAssets
{
QVariantList candidates();
QVariantList list(const QJsonObject &scene);
QVariantMap change(QJsonObject &scene, const QVariantMap &args);
// Private renderer input. Never include this map in project sources or tool responses.
QJsonObject resolve(const QJsonObject &scene);
}
