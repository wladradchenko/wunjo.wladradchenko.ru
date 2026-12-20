// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <QJsonObject>
#include <QVariantMap>

namespace MotionFiles
{
QVariantMap guidance(const QString &runtime, const QString &name = {});
bool validId(const QString &id);
bool validName(const QString &name);
bool validPath(const QString &path);
bool validScene(const QJsonObject &files);
QString revision(const QString &source);
QJsonObject example(const QString &runtime);
QJsonObject decodeScenes(const QString &json);
QString addScene(QJsonObject &scenes, const QString &name, const QJsonObject &files);
bool exportScene(const QString &parent, const QString &sceneId, const QJsonObject &files, const QJsonObject &assets = {});
QString idFromMedia(QString path, const QJsonObject &scenes);
}
