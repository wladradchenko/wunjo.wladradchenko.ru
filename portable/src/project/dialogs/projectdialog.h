// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QString>
#include <Qt>
#include <functional>
#include <memory>

class QObject;
class QQmlEngine;
class QWindow;

namespace ProjectDialog
{
QWindow *persistentOwner(QWindow *window);
std::unique_ptr<QWindow> createWindow(QQmlEngine *engine, QWindow *owner, const QString &type, QObject *backend);

// The window owns its backend until it closes. The callback runs before either is released.
void open(QQmlEngine *engine, QWindow *owner, QObject *project, const QString &type,
          std::unique_ptr<QObject> backend, std::function<void()> closed = {}, Qt::WindowModality modality = Qt::NonModal);
void exec(QWindow *window);
void exec(QQmlEngine *engine, QWindow *owner, const QString &type, QObject *backend);
}
