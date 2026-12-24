// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "profileconversion.h"
#include "profiles/profileinfo.hpp"
#include "xml/xml.hpp"

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

using namespace Qt::StringLiterals;

static QDomElement projectBin(const QDomDocument &doc)
{
    auto playlist = doc.documentElement().firstChildElement(u"playlist"_s);
    while (!playlist.isNull() && playlist.attribute(u"id"_s) != u"main_bin") {
        playlist = playlist.nextSiblingElement(u"playlist"_s);
    }
    return playlist;
}

bool ProfileConversion::valid(const QDomDocument &doc)
{
    const auto root = doc.documentElement();
    return root.tagName() == u"mlt" && !root.firstChildElement(u"profile"_s).isNull() && !root.elementsByTagName(u"track"_s).isEmpty()
        && !projectBin(doc).firstChildElement(u"entry"_s).isNull();
}

bool ProfileConversion::apply(QDomDocument &doc, const ProfileInfo &profile, const QString &path, double sourceFps,
                              const std::function<QString(int)> &framesToClock)
{
    if (!valid(doc) || sourceFps <= 0 || path.isEmpty() || profile.frame_rate_num() <= 0 || profile.frame_rate_den() <= 0) {
        return false;
    }
    auto mlt = doc.documentElement().firstChildElement(u"profile"_s);
    mlt.setAttribute(u"frame_rate_num"_s, profile.frame_rate_num());
    mlt.setAttribute(u"frame_rate_den"_s, profile.frame_rate_den());
    mlt.setAttribute(u"display_aspect_num"_s, profile.display_aspect_num());
    mlt.setAttribute(u"display_aspect_den"_s, profile.display_aspect_den());
    mlt.setAttribute(u"sample_aspect_num"_s, profile.sample_aspect_num());
    mlt.setAttribute(u"sample_aspect_den"_s, profile.sample_aspect_den());
    mlt.setAttribute(u"colorspace"_s, profile.colorspace());
    mlt.setAttribute(u"progressive"_s, profile.progressive());
    mlt.setAttribute(u"description"_s, profile.description());
    mlt.setAttribute(u"width"_s, profile.width());
    mlt.setAttribute(u"height"_s, profile.height());
    auto bin = projectBin(doc);
    Xml::setXmlProperty(bin, u"wunjo:docproperties.profile"_s, path);

    const double ratio = double(profile.frame_rate_num()) / profile.frame_rate_den() / sourceFps;
    const auto tractors = doc.elementsByTagName(u"tractor"_s);
    for (int i = 0; i < tractors.size(); ++i) {
        auto tractor = tractors.at(i).toElement();
        const auto key = u"wunjo:sequenceproperties.guides"_s;
        const auto data = Xml::getXmlProperty(tractor, key);
        if (data.isEmpty()) continue;
        auto guides = QJsonDocument::fromJson(data.toUtf8()).array();
        if (guides.isEmpty()) continue;
        for (int j = 0; j < guides.size(); ++j) {
            auto guide = guides.at(j).toObject();
            if (guide.value(u"pos"_s).isDouble()) {
                guide.insert(u"pos"_s, qRound(guide.value(u"pos"_s).toDouble() * ratio));
                const int duration = guide.value(u"duration"_s).toInt();
                if (duration > 0) guide.insert(u"duration"_s, qMax(1, qRound(duration * ratio)));
                guides.replace(j, guide);
            }
        }
        Xml::setXmlProperty(tractor, key, QString::fromUtf8(QJsonDocument(guides).toJson(QJsonDocument::Compact)));
    }
    for (const auto &tag : {u"producer"_s, u"chain"_s}) {
        const auto producers = doc.elementsByTagName(tag);
        for (int i = 0; i < producers.size(); ++i) {
            auto producer = producers.at(i).toElement();
            if (Xml::getXmlProperty(producer, u"mlt_service"_s) == u"qimage") {
                const auto resource = Xml::getXmlProperty(producer, u"resource"_s);
                if (resource.contains(u'%') || resource.contains(u"/.all.") || resource.contains(u"\\.all.")) {
                    Xml::setXmlProperty(producer, u"length"_s, u"0"_s);
                    Xml::removeXmlProperty(producer, u"wunjo:duration"_s);
                    producer.setAttribute(u"out"_s, -1);
                    continue;
                }
            }
            const int length = Xml::getXmlProperty(producer, u"length"_s).toInt();
            if (length > 0) Xml::setXmlProperty(producer, u"length"_s, framesToClock(length));
        }
    }
    return true;
}

bool ProfileConversion::write(const QDomDocument &doc, const QString &path)
{
    if (!path.endsWith(u".wmproj") || !valid(doc) || !Xml::docContentToFile(doc, path)) return false;
    QDomDocument saved;
    if (!Xml::docContentFromFile(saved, path, false) || !valid(saved)) return false;
    const auto before = projectBin(doc);
    const auto after = projectBin(saved);
    for (const auto &key : {u"wunjo:docproperties.uuid"_s, u"wunjo:docproperties.profile"_s, u"wunjo:docproperties.motionSources"_s,
                            u"wunjo:docproperties.scene3dSources"_s}) {
        if (Xml::getXmlProperty(before, key) != Xml::getXmlProperty(after, key)) return false;
    }
    return before.elementsByTagName(u"entry"_s).size() == after.elementsByTagName(u"entry"_s).size()
        && doc.elementsByTagName(u"entry"_s).size() == saved.elementsByTagName(u"entry"_s).size();
}
