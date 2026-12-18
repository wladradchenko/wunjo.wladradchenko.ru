// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
// SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>

#include "cachemanager.h"
#include "doc/wunjodoc.h"
#include "projectcache.h"
#include "wunjosettings.h"

#include <KIO/Global>
#include <KLocalizedString>
#include <QDateTime>
#include <QDesktopServices>
#include <QDirIterator>
#include <QFutureWatcher>
#include <QUrl>
#include <QStandardPaths>
#include <QtConcurrent/QtConcurrentRun>
#include <utility>

using namespace Qt::StringLiterals;

namespace
{
constexpr int SortRole = Qt::UserRole + 1;
constexpr int FolderRole = Qt::UserRole + 2;
constexpr quint64 SmallCacheBytes = 200000;

struct Folder {
    QString name;
    QString label;
    QString icon;
    QDateTime modified;
    quint64 bytes;
};

struct Scan {
    QList<Folder> folders;
    quint64 total = 0;
    quint64 backups = 0;
    quint64 proxies = 0;
};

bool safeDirectory(const QString &path)
{
    const QFileInfo info(path);
    return info.isAbsolute() && !info.isRoot() && info.isDir() && !info.isSymLink();
}

quint64 folderSize(const QString &path)
{
    if (!safeDirectory(path)) {
        return 0;
    }
    quint64 size = 0;
    QDirIterator files(path, QDir::Files | QDir::Hidden | QDir::NoSymLinks, QDirIterator::Subdirectories);
    while (files.hasNext()) {
        size += files.nextFileInfo().size();
    }
    return size;
}

Scan scanCache(const QString &root, const QString &backup, const QString &proxy)
{
    Scan result;
    if (!safeDirectory(root)) {
        return result;
    }
    const auto entries = QDir(root).entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot | QDir::NoSymLinks, QDir::NoSort);
    for (const auto &entry : entries) {
        const auto name = entry.fileName();
        if (name == u"attica" || name == u"knewstuff" || name == u"proxy") {
            continue;
        }
        const QDir dir(entry.absoluteFilePath());
        Folder folder{name, name, u"folder"_s, entry.lastModified(), folderSize(dir.absolutePath())};
        const auto projects = dir.entryList({u".*.wmproj"_s}, QDir::Files | QDir::Hidden | QDir::NoSymLinks, QDir::Time);
        if (!projects.isEmpty()) {
            const auto path = QUrl::fromPercentEncoding(projects.first().mid(1).toUtf8());
            folder.label = u"%1 (%2)"_s.arg(QFileInfo(path).fileName(), name);
            folder.icon = QFileInfo::exists(path) ? u"video-x-generic"_s : u"dialog-close"_s;
        }
        result.total += folder.bytes;
        result.folders.append(folder);
    }
    result.backups = folderSize(backup);
    result.proxies = folderSize(proxy);
    return result;
}

QStandardItem *cell(const QString &text, const QVariant &sortValue)
{
    auto *item = new QStandardItem(text);
    item->setEditable(false);
    item->setData(sortValue, SortRole);
    return item;
}

QVariantMap prompt(const QString &message, const QStringList &names = {})
{
    return {{u"message"_s, message}, {u"names"_s, names}};
}
}

CacheManager::CacheManager(WunjoDoc *doc, ProjectCache *project, QObject *parent)
    : QObject(parent)
    , m_project(project)
{
    bool ok = false;
    const auto root = doc->getCacheDir(SystemCacheRoot, &ok);
    if (ok && !root.isRoot()) {
        m_root = root.absolutePath();
        m_proxy = root.filePath(u"proxy"_s);
    }
    const auto data = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
    if (!data.isEmpty()) {
        m_backup = QDir(data).filePath(u".backup"_s);
    }
    m_folders.setColumnCount(3);
    m_folders.setSortRole(SortRole);
    connect(&m_selection, &QItemSelectionModel::selectionChanged, this, &CacheManager::selectionChanged);
    refresh();
}

int CacheManager::months() const
{
    return qBound(1, WunjoSettings::cleanCacheMonths(), 48);
}

void CacheManager::setMonths(int value)
{
    if (value >= 1 && value <= 48 && months() != value) {
        WunjoSettings::setCleanCacheMonths(value);
        Q_EMIT monthsChanged();
    }
}

void CacheManager::refresh()
{
    if (m_scanning) {
        return;
    }
    cancel();
    m_scanning = true;
    Q_EMIT changed();
    auto *watcher = new QFutureWatcher<Scan>(this);
    connect(watcher, &QFutureWatcherBase::finished, this, [this, watcher] {
        const auto scan = watcher->result();
        watcher->deleteLater();
        m_folders.removeRows(0, m_folders.rowCount());
        const QLocale locale;
        for (const auto &folder : scan.folders) {
            auto *name = cell(folder.label, folder.label.toLower());
            name->setData(folder.name, FolderRole);
            name->setData(folder.icon, Qt::DecorationRole);
            m_folders.appendRow({name, cell(formatSize(folder.bytes), folder.bytes),
                                 cell(locale.toString(folder.modified, QLocale::ShortFormat), folder.modified)});
        }
        sort(m_column, m_descending);
        if (m_folders.rowCount()) {
            m_selection.setCurrentIndex(m_folders.index(0, 0), QItemSelectionModel::ClearAndSelect | QItemSelectionModel::Rows);
        }
        const auto limit = WunjoSettings::maxcachesize();
        QString warning;
        if (limit > 0 && scan.total + scan.backups + scan.proxies > quint64(limit) * 1048576) {
            warning = i18n("Your cache and backup data exceeds %1, cleanup is recommended.", formatSize(quint64(limit) * 1048576));
        }
        m_report = {{u"bytes"_s, scan.total}, {u"size"_s, formatSize(scan.total)}, {u"warning"_s, warning},
                    {u"backup"_s, m_backup}, {u"backupSize"_s, formatSize(scan.backups)},
                    {u"proxy"_s, m_proxy}, {u"proxySize"_s, formatSize(scan.proxies)}, {u"available"_s, safeDirectory(m_root)}};
        m_scanning = false;
        Q_EMIT changed();
    });
    watcher->setFuture(QtConcurrent::run(scanCache, m_root, m_backup, m_proxy));
}

void CacheManager::sort(int column, bool descending)
{
    if (column >= 0 && column < m_folders.columnCount()) {
        m_column = column;
        m_descending = descending;
        m_folders.sort(column, descending ? Qt::DescendingOrder : Qt::AscendingOrder);
    }
}

quint64 CacheManager::selectedBytes() const
{
    quint64 total = 0;
    const auto selected = m_selection.selectedRows(1);
    for (const auto &index : selected) {
        total += index.data(SortRole).toULongLong();
    }
    return total;
}

QString CacheManager::formatSize(quint64 bytes) const
{
    return KIO::convertSize(bytes);
}

void CacheManager::openFolder(int row) const
{
    const auto name = m_folders.index(row, 0).data(FolderRole).toString();
    if (!name.isEmpty() && safeDirectory(m_root)) {
        QDesktopServices::openUrl(QUrl::fromLocalFile(QDir(m_root).filePath(name)));
    }
}

QVariantMap CacheManager::prepareFolders(bool selectedOnly)
{
    cancel();
    if (m_scanning || !safeDirectory(m_root)) {
        return prompt(i18n("Cache folder is unavailable."));
    }
    const auto now = QDateTime::currentDateTime();
    const int age = months();
    quint64 total = 0;
    QStringList names;
    QList<Removal::Entry> entriesToRemove;
    for (int row = 0; row < m_folders.rowCount(); ++row) {
        const auto size = m_folders.index(row, 1).data(SortRole).toULongLong();
        const auto modified = m_folders.index(row, 2).data(SortRole).toDateTime();
        const bool eligible = selectedOnly ? m_selection.isRowSelected(row) : (size < SmallCacheBytes || modified.addMonths(age) < now);
        if (eligible) {
            names << m_folders.index(row, 0).data(FolderRole).toString();
            entriesToRemove.append({names.last(), modified, true});
            total += size;
        }
    }
    if (names.isEmpty()) {
        return prompt(i18n("No cache folders match the cleanup criteria."));
    }
    m_pending = {m_root, std::move(entriesToRemove), true};
    const auto message = selectedOnly ? i18n("Delete the selected cache folders (%1) from %2?", formatSize(total), m_root)
        : i18n("Delete cache folders (%1) older than %2 months or smaller than 200 kB?", formatSize(total), age);
    return prompt(message + u'\n' + i18n("All cached data can be recreated from the source files on project opening."), names);
}

QVariantMap CacheManager::prepareFiles(const QString &category, bool oldOnly)
{
    cancel();
    const bool backup = category == u"backup";
    const auto path = backup ? m_backup : m_proxy;
    if (m_scanning || (!backup && category != u"proxy") || !safeDirectory(m_root) || QFileInfo(path).isSymLink()) {
        return prompt(i18n("Cache folder is unavailable."));
    }
    const auto now = QDateTime::currentDateTime();
    const int age = months();
    quint64 total = 0;
    QStringList names;
    QList<Removal::Entry> entriesToRemove;
    if (safeDirectory(path)) {
        const auto flags = oldOnly ? QDir::Filters(QDir::Files) : QDir::AllEntries | QDir::Hidden | QDir::NoDotAndDotDot;
        const auto entries = QDir(path).entryInfoList(flags | QDir::NoSymLinks, QDir::Time);
        for (const auto &file : entries) {
            if (!oldOnly || file.lastModified().addMonths(age) < now) {
                names << file.fileName();
                entriesToRemove.append({file.fileName(), file.lastModified(), file.isDir()});
                total += file.isDir() ? folderSize(file.absoluteFilePath()) : file.size();
            }
        }
    }
    if (names.isEmpty()) {
        if (!oldOnly) {
            return prompt(backup ? i18n("No backup data found.") : i18n("No proxy clips found."));
        }
        return prompt(backup ? i18n("No backup data older than %1 months was found.", age) : i18n("No proxy clip older than %1 months found.", age));
    }
    m_pending = {path, std::move(entriesToRemove), false};
    QString message;
    if (backup) {
        message = oldOnly ? i18n("Delete backups (%1) older than %2 months?", formatSize(total), age)
                          : i18n("Delete all backup data (%1) in %2?", formatSize(total), path);
        message += u'\n' + i18n("These previous versions of your projects cannot be recovered.");
    } else {
        message = oldOnly ? i18n("Delete proxy clips (%1) older than %2 months?", formatSize(total), age)
                          : i18n("Delete all proxy clips (%1) in %2?", formatSize(total), path);
        message += u'\n' + i18n("Proxy clips can be recreated if you have the original source clips.");
    }
    return prompt(message, names);
}

QString CacheManager::removeConfirmed()
{
    const auto removal = std::exchange(m_pending, Removal{});
    if (removal.entries.isEmpty() || !safeDirectory(m_root) || !safeDirectory(removal.path)) {
        return i18n("The cache folder changed. Refresh and try again.");
    }
    QDir parent(removal.path);
    const QString current = m_project->currentPath();
    bool failed = false;
    for (const auto &entry : removal.entries) {
        const QFileInfo target(parent, entry.name);
        if (!target.exists() || target.isSymLink() || target.isDir() != entry.directory || target.lastModified() != entry.modified) {
            failed = true;
            continue;
        }
        if (removal.folders && target.absoluteFilePath() == current) {
            failed |= !m_project->clearCurrentFolder(current).isEmpty();
        } else if (target.isDir()) {
            failed |= !QDir(target.absoluteFilePath()).removeRecursively();
        } else {
            failed |= !parent.remove(entry.name);
        }
    }
    if (removal.path == m_proxy) {
        m_project->refresh();
    }
    refresh();
    return failed ? i18n("Some cache files could not be removed.") : QString();
}

void CacheManager::openStorage(const QString &category) const
{
    if (category != u"backup" && category != u"proxy") {
        return;
    }
    const auto path = category == u"backup" ? m_backup : m_proxy;
    if (safeDirectory(path)) {
        QDesktopServices::openUrl(QUrl::fromLocalFile(path));
    }
}

void CacheManager::selectAll()
{
    selectRows(0, m_folders.rowCount() - 1, false);
}

void CacheManager::selectRows(int anchor, int row, bool toggle)
{
    const auto first = m_folders.index(qMin(anchor, row), 0);
    const auto last = m_folders.index(qMax(anchor, row), 2);
    if (first.isValid() && last.isValid()) {
        const auto flags = !toggle ? QItemSelectionModel::ClearAndSelect
                                 : anchor == row ? QItemSelectionModel::Toggle : QItemSelectionModel::Select;
        m_selection.setCurrentIndex(m_folders.index(row, 0), QItemSelectionModel::NoUpdate);
        m_selection.select(QItemSelection(first, last), flags);
    }
}
