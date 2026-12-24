// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QColor>
#include <QUrl>

class QWindow;

namespace FilePicker {
QUrl openUrl(const QString &title, const QString &path, const QString &filters);
QString open(const QString &title, const QString &path, const QString &filters);
QList<QUrl> openUrls(const QString &title, const QString &path, const QString &filters, QWindow *owner = nullptr);
QStringList openMany(const QString &title, const QString &path, const QString &filters);
QString save(const QString &title, const QString &path, const QString &filters, const QStringList &extensions = {}, QWindow *owner = nullptr);
QString folder(const QString &title, const QString &path, QWindow *owner = nullptr);
QString resolveConflict(const QString &path);
QColor color(const QString &title, const QColor &initial);
}
