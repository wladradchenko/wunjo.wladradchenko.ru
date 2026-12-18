// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
// SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>
#include "projectfiles.h"
#include "bin/bin.h"
#include "bin/projectclip.h"
#include "bin/projectfolder.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "mainwindow.h"
#include "titler/titledocument.h"
#include "xml/xml.hpp"

#include <KIO/Global>
#include <KLocalizedString>
#include <QRegularExpression>
#include <QSaveFile>

using namespace Qt::StringLiterals;

namespace
{
QStringList slideshowFiles(const QString &url);

QStringList playlistFiles(const QString &path, QSet<QString> &visited, QStringList *slideshows)
{
    const QString canonical = QFileInfo(path).canonicalFilePath();
    if (canonical.isEmpty() || visited.contains(canonical)) {
        return {};
    }
    visited.insert(canonical);
    QStringList urls;
    QDomDocument doc;

    if (!Xml::docContentFromFile(doc, path, false)) {
        return urls;
    }
    QString root = doc.documentElement().attribute(QStringLiteral("root"));
    if (!root.isEmpty() && !root.endsWith(QLatin1Char('/'))) {
        root.append(QLatin1Char('/'));
    }
    QDomNodeList chains = doc.elementsByTagName(QStringLiteral("chain"));
    for (int i = chains.count() - 1; i >= 0; --i) {
        chains.item(i).toElement().setTagName(QStringLiteral("producer"));
    }
    QDomNodeList files = doc.elementsByTagName(QStringLiteral("producer"));
    for (int i = 0; i < files.count(); ++i) {
        QDomElement e = files.at(i).toElement();
        QString type = Xml::getXmlProperty(e, QStringLiteral("mlt_service"));
        if (type != QLatin1String("colour") && type != QLatin1String("color")) {
            QString url = Xml::getXmlProperty(e, QStringLiteral("resource"));
            if (type == QLatin1String("timewarp")) {
                url = Xml::getXmlProperty(e, QStringLiteral("warp_resource"));
            } else if (type == QLatin1String("framebuffer")) {
                url = url.section(QLatin1Char('?'), 0, 0);
            }
            if (!url.isEmpty() && url != QLatin1String("<producer>")) {
                if (QFileInfo(url).isRelative()) {
                    url.prepend(root);
                }
                const bool allImages = url.section(QLatin1Char('.'), 0, -2).endsWith(QLatin1String("/.all"));
                static const QRegularExpression sequencePattern(u"%[.0-9]*d[.]"_s);
                if (slideshows && (allImages || sequencePattern.match(url).hasMatch())) {
                    slideshows->append(url);
                } else if (allImages) {
                    urls << slideshowFiles(url);
                } else {
                    urls << url;
                }
                if (url.endsWith(QLatin1String(".mlt")) || url.endsWith(QLatin1String(".wmproj"))) {
                    urls << playlistFiles(url, visited, slideshows);
                }
            }
        }
    }

    // TODO merge with similar logic in DocumentChecker

    // luma files for transitions
    files = doc.elementsByTagName(QStringLiteral("transition"));
    for (int i = 0; i < files.count(); ++i) {
        QDomElement e = files.at(i).toElement();
        QString url = Xml::getXmlProperty(e, QStringLiteral("resource"));
        if (url.isEmpty()) {
            url = Xml::getXmlProperty(e, QStringLiteral("luma"));
        }
        if (!url.isEmpty()) {
            if (QFileInfo(url).isRelative()) {
                url.prepend(root);
            }
            urls << url;
        }
    }

    // urls for vidstab stabilization data and LUTs
    files = doc.elementsByTagName(QStringLiteral("filter"));
    for (int i = 0; i < files.count(); ++i) {
        QDomElement e = files.at(i).toElement();
        QString url = Xml::getXmlProperty(e, QStringLiteral("filename"));
        if (url.isEmpty()) {
            url = Xml::getXmlProperty(e, QStringLiteral("av.file"));
        }
        if (!url.isEmpty()) {
            if (QFileInfo(url).isRelative()) {
                url.prepend(root);
            }
            urls << url;
        }
    }

    return urls;
}

// static
QStringList slideshowFiles(const QString &url)
{
    QStringList urls;
    QString path = QFileInfo(url).absolutePath();
    QDir dir(path);
    if (url.contains(QStringLiteral(".all."))) {
        // this is a MIME slideshow, like *.jpeg
        QString ext = url.section(QLatin1Char('.'), -1);
        QStringList filters;
        filters << QStringLiteral("*.") + ext;
        dir.setNameFilters(filters);
        QStringList result = dir.entryList(QDir::Files);
        urls.append(dir.filePath(filters.at(0)) + QStringLiteral(" (") + i18np("1 image found", "%1 images found", result.count()) + QLatin1Char(')'));
    } else {
        // this is a pattern slideshow, like sequence%4d.jpg
        QString filter = QFileInfo(url).fileName();
        QString ext = filter.section(QLatin1Char('.'), -1);
        filter = filter.section(QLatin1Char('%'), 0, -2);
        QString regexp = QLatin1Char('^') + QRegularExpression::escape(filter) + QStringLiteral("\\d+\\.") + QRegularExpression::escape(ext) + QLatin1Char('$');
        const QRegularExpression rx(QRegularExpression::anchoredPattern(regexp));
        int count = 0;
        const QStringList result = dir.entryList(QDir::Files);
        for (const QString &p : result) {
            if (rx.match(p).hasMatch()) {
                count++;
            }
        }
        urls.append(url + QStringLiteral(" (") + i18np("1 image found", "%1 images found", count) + QLatin1Char(')'));
    }
    return urls;
}

}

QStringList ProjectFiles::extractPlaylistUrls(const QString &path, QStringList *slideshows)
{
    QSet<QString> visited;
    return playlistFiles(path, visited, slideshows);
}

ProjectFiles::ProjectFiles(WunjoDoc *doc, QObject *parent)
    : QObject(parent)
    , m_doc(doc)
{
    refresh();
}

void ProjectFiles::refresh()
{
    QStringList video, audio, slides, titles, playlists, fonts;
    auto images = m_doc->extractCompositionLumas();
    auto others = m_doc->extractExternalEffectFiles();
    const auto clips = pCore->projectItemModel()->getRootFolder()->childClips();
    for (const auto &clip : clips) {
        const auto path = clip->clipUrl();
        switch (clip->clipType()) {
        case ClipType::Color:
        case ClipType::Timeline:
            break;
        case ClipType::SlideShow:
            slides << slideshowFiles(path);
            break;
        case ClipType::Text: {
            if (!path.isEmpty()) {
                titles << path;
            }
            const auto data = clip->getProducerProperty(u"xmldata"_s);
            images << TitleDocument::extractImageList(data, m_doc->documentRoot());
            fonts << TitleDocument::extractFontList(data);
            break;
        }
        case ClipType::Audio: audio << path; break;
        case ClipType::Image: images << path; break;
        case ClipType::Playlist:
            playlists << path;
            others << extractPlaylistUrls(path);
            break;
        case ClipType::Unknown: others << path; break;
        default: video << path; break;
        }
    }

    QVariantList groups;
    int total = 0;
    const auto add = [&](const QString &name, const QString &icon, const QStringList &files) {
        if (!files.isEmpty()) {
            total += files.size();
            groups.append(QVariantMap{{u"name"_s, name}, {u"icon"_s, icon}, {u"paths"_s, files}});
        }
    };
    add(i18n("Video clips"), u"video-x-generic"_s, video);
    add(i18n("Audio clips"), u"audio-x-generic"_s, audio);
    add(i18n("Image clips"), u"image-x-generic"_s, images);
    add(i18n("Slideshow clips"), u"image-x-generic"_s, slides);
    add(i18n("Text clips"), u"text-plain"_s, titles);
    add(i18n("Playlist clips"), u"video-mlt-playlist"_s, playlists);
    add(i18n("Other clips"), u"unknown"_s, others);
    add(i18n("Subtitles"), u"text-plain"_s, m_doc->getAllSubtitlesPath(true));
    uint used = 0, unused = 0;
    qint64 usedSize = 0, unusedSize = 0;
    pCore->bin()->getBinStats(&used, &unused, &usedSize, &unusedSize);
    fonts.removeDuplicates();
    m_report = {{u"groups"_s, groups}, {u"fonts"_s, fonts}, {u"total"_s, total}, {u"used"_s, used}, {u"unused"_s, unused},
                {u"usedSize"_s, KIO::convertSize(usedSize)}, {u"unusedSize"_s, KIO::convertSize(unusedSize)}};
    Q_EMIT changed();
}

QStringList ProjectFiles::unusedFiles()
{
    m_files.clear();
    m_ids.clear();
    QSet<QString> used;
    QSet<QString> candidates;
    const auto clips = pCore->projectItemModel()->getRootFolder()->childClips();
    for (const auto &clip : clips) {
        const auto path = clip->getOriginalUrl();
        const QFileInfo file(path);
        if (clip->isIncludedInTimeline()) {
            used.insert(file.canonicalFilePath());
            continue;
        }
        m_ids << clip->clipId();
        const auto type = clip->clipType();
        if (type != ClipType::Color && type != ClipType::Text && type != ClipType::TextTemplate && file.isAbsolute() && file.isFile()) {
            candidates.insert(path);
        }
    }
    for (const auto &path : candidates) {
        if (!used.contains(QFileInfo(path).canonicalFilePath())) {
            m_files << path;
        }
    }
    m_files.sort();
    return m_files;
}

void ProjectFiles::removeUnused()
{
    if (!m_ids.isEmpty()) {
        if (m_files.isEmpty()) {
            pCore->window()->slotCleanProject();
        } else {
            pCore->projectItemModel()->requestTrashClips(m_ids, m_files);
        }
        m_ids.clear();
        m_files.clear();
        refresh();
    }
}

QString ProjectFiles::exportText(const QUrl &url, const QString &folder, const QString &profile) const
{
    QString text = i18n("Project folder: %1", folder) + u'\n';
    text += i18n("Project profile: %1", profile) + u'\n';
    text += i18n("Total clips: %1 (%2 used in timeline).", m_report.value(u"total"_s).toInt(), m_report.value(u"used"_s).toInt()) + u"\n\n"_s;
    const auto groups = m_report.value(u"groups"_s).toList();
    for (const auto &entry : groups) {
        const auto group = entry.toMap();
        text += u'\n' + group.value(u"name"_s).toString() + u":\n\n"_s + group.value(u"paths"_s).toStringList().join(u'\n') + u'\n';
    }
    QSaveFile output(url.toLocalFile());
    const auto bytes = text.toUtf8();
    if (!output.open(QIODevice::WriteOnly) || output.write(bytes) != bytes.size() || !output.commit()) {
        return output.errorString();
    }
    return {};
}
