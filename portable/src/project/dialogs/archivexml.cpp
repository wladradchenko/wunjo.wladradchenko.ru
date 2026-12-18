/*
    SPDX-FileCopyrightText: 2011 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-FileCopyrightText: 2021 Julius Künzel <jk.kdedev@smartalb.uber.space>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "archiveplan.h"
#include "xml/xml.hpp"

#include <QFileInfo>
#include <QUrl>

using namespace Qt::StringLiterals;

namespace ProjectArchive
{
namespace
{
class Rewrite
{
public:
    Rewrite(const Selection &files, const QString &prefix)
        : selection(files)
    {
        for (auto it = files.paths.cbegin(); it != files.paths.cend(); ++it) {
            m_replacementList.insert(QUrl::fromLocalFile(it.key()), QUrl::fromLocalFile(prefix + it.value()));
        }
    }
    QString project(const QDomDocument &doc, const QString &folder, bool compressed) const;
    QString title(const QDomDocument &doc) const;

private:
    void processElement(QDomElement e, const QString &root) const;
    void propertyProcessUrl(const QDomElement &e, const QString &propertyName, const QString &root) const;
    const Selection &selection;
    QHash<QUrl, QUrl> m_replacementList;
};

void Rewrite::processElement(QDomElement e, const QString &root) const
{
    if (e.isNull()) {
        return;
    }
    bool isTimewarp = Xml::getXmlProperty(e, QStringLiteral("mlt_service")) == QLatin1String("timewarp");
    QString src = Xml::getXmlProperty(e, QStringLiteral("resource"));
    if (!src.isEmpty()) {
        if (isTimewarp) {
            // Timewarp needs to be handled separately.
            src = Xml::getXmlProperty(e, QStringLiteral("warp_resource"));
        }
        if (QFileInfo(src).isRelative()) {
            src.prepend(root);
        }
        QUrl srcUrl = QUrl::fromLocalFile(src);
        QUrl dest = m_replacementList.value(srcUrl);
        if (!dest.isEmpty()) {
            if (isTimewarp) {
                Xml::setXmlProperty(e, QStringLiteral("warp_resource"), dest.toLocalFile());
                Xml::setXmlProperty(e, QStringLiteral("resource"),
                                    QStringLiteral("%1:%2").arg(Xml::getXmlProperty(e, QStringLiteral("warp_speed")), dest.toLocalFile()));
            } else {
                Xml::setXmlProperty(e, QStringLiteral("resource"), dest.toLocalFile());
            }
        }
    }
    src = Xml::getXmlProperty(e, QStringLiteral("wunjo:proxy"));
    if (src.size() > 2) {
        if (QFileInfo(src).isRelative()) {
            src.prepend(root);
        }
        QUrl srcUrl = QUrl::fromLocalFile(src);
        QUrl dest = m_replacementList.value(srcUrl);
        if (!dest.isEmpty()) {
            Xml::setXmlProperty(e, QStringLiteral("wunjo:proxy"), dest.toLocalFile());
        }
    }
    propertyProcessUrl(e, QStringLiteral("wunjo:originalurl"), root);
    src = Xml::getXmlProperty(e, QStringLiteral("xmldata"));
    if (!src.isEmpty() && (src.contains(QLatin1String("QGraphicsPixmapItem")) || src.contains(QLatin1String("QGraphicsSvgItem")))) {
        bool found = false;
        // Title with images, replace paths
        QDomDocument titleXML;
        titleXML.setContent(src);
        QDomNodeList images = titleXML.documentElement().elementsByTagName(QLatin1String("item"));
        for (int j = 0; j < images.count(); ++j) {
            QDomNode n = images.at(j);
            QDomElement url = n.firstChildElement(QLatin1String("content"));
            if (!url.isNull() && url.hasAttribute(QLatin1String("url"))) {
                QUrl srcUrl = QUrl::fromLocalFile(url.attribute(QLatin1String("url")));
                QUrl dest = m_replacementList.value(srcUrl);
                if (dest.isValid()) {
                    url.setAttribute(QLatin1String("url"), dest.toLocalFile());
                    found = true;
                }
            }
        }
        if (found) {
            // replace content
            Xml::setXmlProperty(e, QStringLiteral("xmldata"), titleXML.toString());
        }
    }
    propertyProcessUrl(e, QStringLiteral("luma_file"), root);
}

QString Rewrite::project(const QDomDocument &doc, const QString &folder, bool compressed) const
{
    const auto &clipsToRemove = selection.excludedIds;
    QDomElement mlt = doc.documentElement();
    QString root = mlt.attribute(QStringLiteral("root"));
    if (!root.isEmpty() && !root.endsWith(QLatin1Char('/'))) {
        root.append(QLatin1Char('/'));
    }

    const QString basePath = u"$CURRENTPATH"_s;
    // Switch to relative path
    mlt.removeAttribute(QStringLiteral("root"));

    // process mlt producers
    QDomNodeList prods = mlt.elementsByTagName(QStringLiteral("producer"));
    for (int i = 0; i < prods.count(); ++i) {
        processElement(prods.item(i).toElement(), root);
    }
    QDomNodeList chains = mlt.elementsByTagName(QStringLiteral("chain"));
    for (int i = 0; i < chains.count(); ++i) {
        processElement(chains.item(i).toElement(), root);
    }

    if (!clipsToRemove.isEmpty()) {
        // Find main playlist
        QDomNodeList playlists = mlt.elementsByTagName(QStringLiteral("playlist"));
        for (int i = 0; i < playlists.count(); ++i) {
            QDomElement pl = playlists.item(i).toElement();
            if (pl.attribute(QLatin1String("id")) == QLatin1String("main_bin")) {
                // process clip entries
                QDomNodeList entries = pl.elementsByTagName(QStringLiteral("entry"));
                for (int j = entries.count() - 1; j >= 0; --j) {
                    QDomElement en = entries.item(j).toElement();
                    if (clipsToRemove.contains(en.attribute(QLatin1String("producer")))) {
                        pl.removeChild(en);
                    }
                }
                break;
            }
        }
    }

    // process mlt transitions (for luma files)
    prods = mlt.elementsByTagName(QStringLiteral("transition"));
    for (int i = 0; i < prods.count(); ++i) {
        QDomElement e = prods.item(i).toElement();
        if (e.isNull()) {
            continue;
        }
        propertyProcessUrl(e, QStringLiteral("resource"), root);
        propertyProcessUrl(e, QStringLiteral("luma"), root);
        propertyProcessUrl(e, QStringLiteral("luma.resource"), root);
    }

    // process mlt filters
    prods = mlt.elementsByTagName(QStringLiteral("filter"));
    for (int i = 0; i < prods.count(); ++i) {
        QDomElement e = prods.item(i).toElement();
        if (e.isNull()) {
            continue;
        }
        // properties for vidstab files
        propertyProcessUrl(e, QStringLiteral("filename"), root);
        propertyProcessUrl(e, QStringLiteral("results"), root);
        // properties for LUT files
        propertyProcessUrl(e, QStringLiteral("av.file"), root);
    }

    QString playList = doc.toString();
    if (compressed) {
        QString startString(QStringLiteral("\""));
        startString.append(folder);
        QString endString(QStringLiteral("\""));
        endString.append(basePath);
        playList.replace(startString, endString);
        startString = QLatin1Char('>') + folder;
        endString = QLatin1Char('>') + basePath;
        playList.replace(startString, endString);
    }
    return playList;
}

QString Rewrite::title(const QDomDocument &doc) const
{
    QDomElement mlt = doc.documentElement();

    // process title urls
    QDomNodeList content = mlt.elementsByTagName(QStringLiteral("content"));
    for (int i = 0; i < content.count(); ++i) {
        QDomElement e = content.item(i).toElement();
        if (e.hasAttribute(QStringLiteral("url"))) {
            QUrl srcUrl = QUrl::fromLocalFile(e.attribute(QStringLiteral("url")));
            QUrl dest = m_replacementList.value(srcUrl);
            if (!dest.isEmpty()) {
                e.setAttribute(QStringLiteral("url"), dest.toLocalFile());
            }
        }
    }

    const QString playList = doc.toString();
    return playList;
}

void Rewrite::propertyProcessUrl(const QDomElement &e, const QString &propertyName, const QString &root) const
{
    QString src = Xml::getXmlProperty(e, propertyName);
    if (!src.isEmpty()) {
        if (QFileInfo(src).isRelative()) {
            src.prepend(root);
        }
        QUrl srcUrl = QUrl::fromLocalFile(src);
        QUrl dest = m_replacementList.value(srcUrl);
        if (!dest.isEmpty()) {
            Xml::setXmlProperty(e, propertyName, dest.toLocalFile());
        }
    }
}

}

QByteArray Selection::rewrite(const QString &xml, const QString &folder, bool compressed, Kind kind) const
{
    QDomDocument doc;
    if (!doc.setContent(xml)) {
        return {};
    }
    const bool nested = kind == Kind::Title || kind == Kind::Playlist;
    const Rewrite paths(*this, nested ? u"../"_s : QString());
    return (kind == Kind::Title ? paths.title(doc) : paths.project(doc, folder, compressed)).toUtf8();
}
}
