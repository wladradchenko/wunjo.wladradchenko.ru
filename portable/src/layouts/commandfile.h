// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QDomDocument>
#include <QHash>
#include <QKeySequence>

class EditorCommands;

// Edit the user's unmerged XML. The merged document also contains KDE's
// standard menus and must never be written back to ui.rc.
namespace CommandFile {
using Keys = QHash<QString, QList<QKeySequence>>;
QDomDocument read(const QString &path);
QDomDocument local(const EditorCommands &commands);
bool write(const QDomDocument &doc, const QString &path);
QString schemePath(const QString &name);
bool readKeys(const QString &path, Keys &keys);
QDomElement properties(QDomDocument &doc, const QString &scheme);
void apply(EditorCommands &commands);
}
