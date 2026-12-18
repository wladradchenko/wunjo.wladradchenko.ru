// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QString>
#include <optional>

class QWindow;
class QDomDocument;

namespace StackDialog {
enum class Form { Effect, Stack, Preset };
struct Entry {
    QString name;
    QString description;
};
std::optional<Entry> edit(QWindow *owner, Form form, const Entry &initial = {});
bool confirm(QWindow *owner, const QString &message, const QString &action, const QString &rememberKey = {});
QString effectPath(QWindow *owner, const QString &name);
bool saveEffect(QWindow *owner, const QString &path, const QDomDocument &doc);
void notify(QWindow *owner, const QString &message, const QString &title = {});
}
