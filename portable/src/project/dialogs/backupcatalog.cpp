// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
// SPDX-FileCopyrightText: 2011 Jean-Baptiste Mardelle <jb@kdenlive.org>
#include "backupcatalog.h"

#include <KLocalizedString>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QLocale>
#include <QSet>
#include <QStandardPaths>

using namespace Qt::StringLiterals;

namespace
{
QString backupProject(const QString &prefix)
{
    // Legacy backups can omit the numeric document id. Preserve dots and dashes in the name.
    const auto separator = prefix.lastIndexOf(u'-');
    if (separator > 0) {
        bool numeric = false;
        prefix.mid(separator + 1).toLongLong(&numeric);
        if (numeric || separator == prefix.size() - 1) {
            return prefix.left(separator);
        }
    }
    return prefix;
}
}

BackupCatalog::BackupCatalog(const QUrl &project, const QUrl &projectFolder, const QString &projectId, QObject *parent)
    : QObject(parent)
    , m_projectName(project.fileName())
{
    const auto stem = QFileInfo(m_projectName).completeBaseName();
    const QString expected = stem + u'-' + projectId;
    const QLocale locale;
    const QString filter = u"*-????"_s + u"-??"_s.repeated(4) + u".wmproj"_s;
    QSet<QString> visited;
    const QStringList roots{QStandardPaths::writableLocation(QStandardPaths::AppDataLocation), projectFolder.toLocalFile()};
    for (const auto &root : roots) {
        if (root.isEmpty()) {
            continue;
        }
        const QDir directory(QDir(root).filePath(u".backup"_s));
        const auto canonical = directory.canonicalPath();
        if (canonical.isEmpty() || visited.contains(canonical)) {
            continue;
        }
        visited.insert(canonical);
        const auto files = directory.entryInfoList({filter}, QDir::Files, QDir::Time);
        for (const auto &file : files) {
            const auto base = file.completeBaseName();
            const auto prefix = base.section(u'-', 0, -6);
            const auto name = backupProject(prefix);
            if (!allProjects()) {
                const bool matches = projectId.isEmpty() ? (prefix == stem || name == stem) : prefix == expected;
                if (!matches) {
                    continue;
                }
            }
            const auto stamp = base.section(u'-', -5);
            const auto date = QDateTime::fromString(stamp, u"yyyy-MM-dd-HH-mm"_s);
            const auto label = locale.toString(date.isValid() ? date : file.lastModified(), QLocale::ShortFormat);
            const auto path = file.absoluteFilePath();
            const QString preview = path + u".jpg"_s;
            m_entries.append(QVariantMap{
                {u"index"_s, m_entries.size()}, {u"project"_s, allProjects() ? name + u".wmproj"_s : m_projectName},
                {u"date"_s, label}, {u"stamp"_s, stamp}, {u"path"_s, path},
                {u"preview"_s, QFileInfo(preview).isFile() ? QUrl::fromLocalFile(preview) : QUrl()}});
        }
    }
}

QString BackupCatalog::heading() const
{
    return allProjects() ? i18n("Showing all backup files in folder") : i18n("Showing backup files for %1", m_projectName);
}

QString BackupCatalog::pathAt(int index) const
{
    return index >= 0 && index < m_entries.size() ? m_entries.at(index).toMap().value(u"path"_s).toString() : QString();
}

bool BackupCatalog::choose(int index)
{
    m_selectedFile.clear();
    QFile file(pathAt(index));
    if (file.fileName().isEmpty() || !QFileInfo(file).isFile() || !file.open(QIODevice::ReadOnly) || file.size() == 0) {
        return false;
    }
    m_selectedFile = file.fileName();
    return true;
}

void BackupCatalog::reveal(int index)
{
    const auto path = pathAt(index);
    if (!path.isEmpty()) {
        Q_EMIT revealRequested(QUrl::fromLocalFile(path));
    }
}
