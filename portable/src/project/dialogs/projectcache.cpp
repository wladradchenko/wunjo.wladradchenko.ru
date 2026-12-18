// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "projectcache.h"
#include "doc/wunjodoc.h"

#include <KIO/Global>
#include <KLocalizedString>
#include <QDesktopServices>
#include <QDirIterator>
#include <QFutureWatcher>
#include <QUrl>
#include <QRegularExpression>
#include <QtConcurrent/QtConcurrentRun>

using namespace Qt::StringLiterals;

namespace
{
enum Section { Preview, Proxies, Audio, Thumbnails, Sequences, Total };
constexpr std::array<CacheType, 6> types{CachePreview, CacheProxy, CacheAudio, CacheThumbs, CacheSequence, CacheBase};

QStringList proxyFiles(WunjoDoc *doc, const QDir &dir)
{
    static const QRegularExpression invalidHash(u"[^a-zA-Z0-9_-]"_s);
    QStringList filters;
    const auto hashes = doc->getProxyHashList();
    for (const auto &hash : hashes) {
        if (!hash.isEmpty() && !hash.contains(invalidHash)) {
            filters << hash + u'*';
        }
    }
    return filters.isEmpty() ? QStringList() : dir.entryList(filters, QDir::Files | QDir::NoSymLinks);
}
}

ProjectCache::ProjectCache(WunjoDoc *doc, QObject *parent)
    : QObject(parent)
    , m_doc(doc)
{
    refresh();
}

QString ProjectCache::path(int index) const
{
    if (index < Preview || index > Total) {
        return {};
    }
    bool ok = false;
    const auto dir = m_doc->getCacheDir(types.at(index), &ok);
    if (!ok || dir.isRoot() || QFileInfo(dir.absolutePath()).isSymLink()) {
        return {};
    }
    return dir.absolutePath();
}

void ProjectCache::refresh()
{
    const int generation = ++m_generation;
    QStringList paths;
    for (int i = Preview; i <= Sequences; ++i) {
        paths << path(i);
    }
    bool ok = false;
    const auto work = m_doc->getCacheDir(CacheTmpWorkFiles, &ok);
    if (ok) {
        paths << work.absolutePath();
    }
    const auto proxies = paths.at(Proxies).isEmpty() ? QStringList() : proxyFiles(m_doc, QDir(paths.at(Proxies)));
    auto *watcher = new QFutureWatcher<decltype(m_sizes)>(this);
    connect(watcher, &QFutureWatcherBase::finished, this, [this, generation, watcher] {
        if (generation == m_generation) {
            m_sizes = watcher->result();
            Q_EMIT changed();
        }
        watcher->deleteLater();
    });
    watcher->setFuture(QtConcurrent::run([paths, proxies] {
        std::array<quint64, 5> sizes{};
        for (int i = 0; i < paths.size(); ++i) {
            const auto &folder = paths.at(i);
            if (folder.isEmpty()) {
                continue;
            }
            if (i == Proxies) {
                for (const auto &name : proxies) {
                    sizes[Proxies] += QFileInfo(QDir(folder), name).size();
                }
                continue;
            }
            QDirIterator files(folder, QDir::Files | QDir::Hidden | QDir::NoSymLinks, QDirIterator::Subdirectories);
            while (files.hasNext()) {
                sizes[qMin(i, int(Sequences))] += files.nextFileInfo().size();
            }
        }
        return sizes;
    }));
}

QVariantMap ProjectCache::report() const
{
    const QStringList labels{i18n("Timeline preview"), i18n("Proxy clips"), i18n("Audio thumbnails"), i18n("Video thumbnails"), i18n("Sequences")};
    quint64 total = 0;
    QVariantList rows;
    for (int i = Preview; i <= Sequences; ++i) {
        const auto bytes = m_sizes.at(i);
        total += bytes;
        rows.append(QVariantMap{{u"name"_s, labels.at(i)}, {u"size"_s, KIO::convertSize(bytes)}, {u"bytes"_s, bytes}});
    }
    return {{u"rows"_s, rows}, {u"bytes"_s, total}, {u"size"_s, KIO::convertSize(total)}, {u"path"_s, path(Total)}};
}

void ProjectCache::openFolder() const
{
    const auto folder = path(Total);
    if (!folder.isEmpty()) {
        QDesktopServices::openUrl(QUrl::fromLocalFile(folder));
    }
}

QString ProjectCache::confirmation(int index)
{
    m_confirmedPath = path(index);
    if (m_confirmedPath.isEmpty()) {
        return {};
    }
    switch (index) {
    case Preview:
        return i18n("Delete all data in the preview folder:\n%1\nPreview folder contains the timeline previews, and can be recreated with the source project.", m_confirmedPath);
    case Proxies:
        m_proxies = proxyFiles(m_doc, QDir(m_confirmedPath));
        if (m_proxies.isEmpty()) {
            return {};
        }
        return i18n("Delete the following proxy clips for this project in %1?", m_confirmedPath) + u"\n\n"_s + m_proxies.join(u'\n');
    case Audio:
        return i18n("Delete all data in the cache audio folder:\n%1\nThis folder contains the data for audio thumbnails in this project.", m_confirmedPath);
    case Thumbnails:
        return i18n("Delete all data in the cache thumbnail folder:\n%1\nThis folder contains the data for video thumbnails in this project.", m_confirmedPath);
    case Total:
        return i18n("Delete all data in the cache folder:\n%1\nCache folder contains the audio and video thumbnails, as well as timeline previews. "
                    "All this data will be recreated on project opening.", m_confirmedPath);
    default:
        return {};
    }
}

QString ProjectCache::clear(int index)
{
    const QString location = path(index);
    const QStringList expected{u"preview"_s, u"proxy"_s, u"audiothumbs"_s, u"videothumbs"_s, QString(), m_doc->getDocumentProperty(u"documentid"_s)};
    QDir dir(location);
    if (location.isEmpty() || location != m_confirmedPath || index == Sequences || dir.dirName() != expected.at(index)) {
        return i18n("The cache folder changed. Refresh and try again.");
    }
    m_confirmedPath.clear();
    bool success = true;
    if (index == Proxies) {
        for (const auto &file : std::as_const(m_proxies)) {
            if (!dir.remove(file)) {
                success = false;
            }
        }
        Q_EMIT disableProxies();
    } else {
        if (index == Total || index == Preview) {
            Q_EMIT disablePreview();
        }
        if (index == Total) {
            Q_EMIT disableProxies();
        }
        success = dir.removeRecursively();
        if (index == Total) {
            m_doc->initCacheDirs();
        } else {
            success = dir.mkpath(u"."_s) && success;
        }
    }
    refresh();
    return success ? QString() : i18n("Some cache files could not be removed.");
}

QString ProjectCache::currentPath() const
{
    return path(Total);
}

QString ProjectCache::clearCurrentFolder(const QString &expectedPath)
{
    if (expectedPath.isEmpty() || path(Total) != expectedPath) {
        return i18n("The cache folder changed. Refresh and try again.");
    }
    m_confirmedPath = expectedPath;
    return clear(Total);
}
