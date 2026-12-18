// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
// SPDX-FileCopyrightText: 2011 Jean-Baptiste Mardelle <jb@kdenlive.org>
#include "archiveplan.h"
#include "bin/bin.h"
#include "bin/projectclip.h"
#include "bin/projectfolder.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "project/dialogs/projectfiles.h"
#include "titler/titledocument.h"

using namespace Qt::StringLiterals;

namespace ProjectArchive
{
Plan Plan::current(const QString &xml, const QStringList &lumas, const QStringList &effects)
{
    Plan plan;
    auto *doc = pCore->currentDoc();
    plan.xml = xml;
    plan.sourceProject = doc->url().toLocalFile();
    plan.modified = doc->isModified();
    const auto unused = pCore->projectItemModel()->getUnusedClipIds();
    plan.unusedIds = QSet<QString>(unused.cbegin(), unused.cend());
    const auto usedIds = pCore->bin()->getUsedClipIds();
    const QSet<int> timeline(usedIds.cbegin(), usedIds.cend());
    const auto subtitles = doc->getAllSubtitlesPath(true);
    for (const auto &path : subtitles) {
        plan.add(Kind::Subtitle, path);
    }
    for (const auto &path : lumas) {
        plan.add(Kind::Luma, path);
    }
    QStringList dependencies = effects;
    const auto clips = pCore->projectItemModel()->getRootFolder()->childClips();
    for (const auto &clip : clips) {
        const auto type = clip->clipType();
        if (type == ClipType::Color || type == ClipType::Timeline) {
            continue;
        }
        const auto path = clip->clipUrl();
        const auto id = clip->binId();
        const bool used = timeline.contains(id.toInt());
        dependencies << clip->filesUsedByEffects();
        if (type == ClipType::Text || type == ClipType::TextTemplate) {
            auto data = clip->getProducerProperty(u"xmldata"_s);
            if (type == ClipType::TextTemplate) {
                QFile file(path);
                if (file.open(QIODevice::ReadOnly)) {
                    data = QString::fromUtf8(file.readAll());
                }
                plan.add(Kind::Title, path, id, used);
            }
            const auto images = TitleDocument::extractImageList(data, doc->documentRoot());
            for (const auto &image : images) {
                plan.add(Kind::Image, image);
            }
        } else if (type == ClipType::Playlist) {
            plan.add(Kind::Playlist, path, id, used);
            QStringList slideshows;
            dependencies << ProjectFiles::extractPlaylistUrls(path, &slideshows);
            for (const auto &slide : std::as_const(slideshows)) {
                plan.add(Kind::Slideshow, slide, id, used);
            }
        } else if (type == ClipType::SlideShow) {
            plan.add(Kind::Slideshow, path, id, used);
        } else if (type == ClipType::Image) {
            plan.add(Kind::Image, path, id, used);
        } else if (type == ClipType::Audio) {
            plan.add(Kind::Audio, path, id, used);
        } else if (type != ClipType::QText && !path.isEmpty()) {
            plan.add(Kind::Video, path, id, used);
            const auto proxy = clip->getProducerProperty(u"wunjo:proxy"_s);
            if (proxy != u"-" && QFileInfo(proxy).isFile()) {
                plan.add(Kind::Proxy, proxy, id, used);
            }
        }
    }
    dependencies.removeDuplicates();
    for (const auto &file : std::as_const(dependencies)) {
        const bool playlist = file.endsWith(u".mlt") || file.endsWith(u".wmproj");
        plan.add(playlist ? Kind::Playlist : Kind::Other, file);
    }
    return plan;
}
}
