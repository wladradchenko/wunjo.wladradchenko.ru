// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include <KFileItem>

class MenuModel;
namespace MediaFiles {
void addCreateMenu(MenuModel *menu, const QUrl &folder, QObject *owner);
void properties(const KFileItemList &files, QObject *owner);
void rename(const KFileItemList &files, QObject *owner);
void trash(const KFileItemList &files, QObject *owner);
QStringList plannedNames(const KFileItemList &files, const QString &pattern, int start, const QString &find = {}, int position = 0);
}
