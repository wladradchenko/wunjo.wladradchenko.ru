// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
// SPDX-FileCopyrightText: 2011 Jean-Baptiste Mardelle <jb@kdenlive.org>
#include "archiveplan.h"

#include <KLocalizedString>
#include <QDir>
#include <QRegularExpression>
#include <array>

using namespace Qt::StringLiterals;
namespace ProjectArchive
{
namespace
{
struct Category {
    QString folder;
    QString icon;
    KLocalizedString label;
};

const Category &category(Kind kind)
{
    static const std::array<Category, 10> categories{{
        {u"videos"_s, u"video-x-generic"_s, ki18n("Video Clips")},
        {u"sounds"_s, u"audio-x-generic"_s, ki18n("Audio Clips")},
        {u"images"_s, u"image-x-generic"_s, ki18n("Image Clips")},
        {u"slideshows"_s, u"image-x-generic"_s, ki18n("Slideshow Clips")},
        {u"texts"_s, u"text-plain"_s, ki18n("Text Clips")},
        {u"playlist"_s, u"video-mlt-playlist"_s, ki18n("Playlist Clips")},
        {u"others"_s, u"unknown"_s, ki18n("Other Clips")},
        {u"lumas"_s, u"image-x-generic"_s, ki18n("Luma Files")},
        {u"proxy"_s, u"video-x-generic"_s, ki18n("Proxy Clips")},
        {QString(), u"text-plain"_s, ki18n("Subtitles")},
    }};
    return categories.at(static_cast<size_t>(kind));
}

QList<File> frames(const QFileInfo &source, const QString &folder)
{
    const auto pattern = source.fileName().section(u'?', 0, 0);
    const auto suffix = QRegularExpression::escape(pattern.section(u'.', -1));
    const auto prefix = pattern.startsWith(u".all.") ? u".*"_s : QRegularExpression::escape(pattern.section(u'%', 0, 0)) + u"\\d+"_s;
    const QRegularExpression match(QRegularExpression::anchoredPattern(prefix + u"\\."_s + suffix));
    QList<File> files;
    const auto entries = source.dir().entryInfoList(QDir::Files);
    for (const auto &frame : entries) {
        if (match.match(frame.fileName()).hasMatch()) {
            files.append({frame.absoluteFilePath(), folder + frame.fileName(), Kind::Slideshow, frame.size()});
        }
    }
    return files;
}
}

void Plan::add(Kind kind, const QString &source, const QString &id, bool used)
{
    const QFileInfo info(source);
    if (source.isEmpty() || info.fileName().isEmpty()) {
        return;
    }
    auto &clips = m_clips[kind];
    const auto &dir = category(kind).folder;
    QString folder = dir.isEmpty() ? QString() : dir + u'/';
    if (kind == Kind::Slideshow) {
        folder += QString::number(clips.size()) + u'/';
        clips.append({id, source, folder + info.fileName(), frames(info, folder), used});
        return;
    }
    auto &names = m_names[kind];
    QString name = info.fileName();
    if (names.contains(name)) {
        int suffix = 1;
        do {
            name = info.completeBaseName() + QString::asprintf("-%04d.", suffix++) + info.suffix();
        } while (names.contains(name));
    }
    names.insert(name);
    const QString target = folder + name;
    clips.append({id, source, target, {{source, target, kind, info.size()}}, used});
    if (kind == Kind::Proxy && !id.isEmpty() && info.size() > 0) {
        m_proxyIds.insert(id);
    }
}

Selection Plan::select(bool proxyOnly, bool timelineOnly) const
{
    Selection result;
    if (timelineOnly) {
        result.excludedIds = unusedIds;
    }
    for (auto it = m_clips.cbegin(); it != m_clips.cend(); ++it) {
        const auto &group = category(it.key());
        QVariantList rows;
        int included = 0;
        for (const auto &clip : it.value()) {
            if ((timelineOnly && !clip.used) || result.paths.contains(clip.source)) {
                continue;
            }
            const bool skip = proxyOnly && it.key() != Kind::Proxy && m_proxyIds.contains(clip.id);
            const bool missing = clip.files.isEmpty() || (it.key() != Kind::Slideshow && clip.files.first().size <= 0);
            rows.append(QVariantMap{{u"id"_s, clip.source}, {u"name"_s, clip.source}, {u"excluded"_s, skip},
                                    {u"icon"_s, missing ? u"edit-delete"_s : group.icon}});
            if (skip) {
                continue;
            }
            ++included;
            result.missing += missing;
            result.paths.insert(clip.source, clip.destination);
            for (const auto &file : clip.files) {
                result.files.append(file);
                result.bytes += file.size;
            }
        }
        if (!rows.isEmpty()) {
            const QString name = group.label.toString() + u' ' + i18np("(%1 item)", "(%1 items)", included);
            result.groups.append(QVariantMap{{u"name"_s, name}, {u"icon"_s, group.icon}, {u"items"_s, rows}, {u"key"_s, group.folder}});
        }
    }
    return result;
}
}
