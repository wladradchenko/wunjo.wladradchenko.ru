// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "core.h"
#include "monitor/videowidget.h"
#include "profiles/profilemodel.hpp"
#include "project/profileconversion.h"
#include "xml/xml.hpp"

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>

using namespace Qt::StringLiterals;

TEST_CASE("An idle monitor accepts profile changes and late playback events before preview starts", "[profileconversion][monitor]")
{
    REQUIRE(pCore->setCurrentProfile(u"atsc_1080p_25"_s));
    VideoWidget monitor(Wunjo::ProjectMonitor);
    REQUIRE_FALSE(monitor.isReady());
    REQUIRE(monitor.producer() != nullptr);

    for (const auto &profile : {u"vertical_hd_30"_s, u"atsc_1080p_25"_s}) {
        REQUIRE(pCore->setCurrentProfile(profile));
        monitor.reloadProfile();
        REQUIRE(monitor.updateScaling());
        monitor.requestRefresh();
        monitor.requestRefresh(true);
        monitor.requestSeek(0);
        CHECK_FALSE(monitor.checkFrameNumber(0, true));
        CHECK_FALSE(monitor.loopClip({0, 10}));
        CHECK_FALSE(monitor.switchPlay(true));
        monitor.stopCapture();
        CHECK_FALSE(monitor.isReady());
        CHECK(monitor.producer() != nullptr);
    }
}

TEST_CASE("Profile change preserves the project bin, embedded sources, tracks and guide metadata", "[profileconversion]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    QDomDocument project;
    REQUIRE(project.setContent(QByteArray(R"(<mlt><profile width="1920" height="1080" frame_rate_num="25" frame_rate_den="1"/>
        <chain id="clip"><property name="length">150</property></chain>
        <playlist id="v1"><entry producer="clip" in="00:00:00.000" out="00:00:05.960"/></playlist>
        <tractor id="sequence"><property name="wunjo:sequenceproperties.guides">[{"pos":50,"comment":"cut","duration":10,"type":1}]</property>
          <track producer="v1"/></tractor>
        <playlist id="main_bin">
          <property name="wunjo:docproperties.uuid">original</property>
          <property name="wunjo:docproperties.motionSources">{"motion":"Scene.jsx"}</property>
          <property name="wunjo:docproperties.scene3dSources">{"scene":"Scene.js"}</property>
          <entry producer="sequence"/><entry producer="clip"/>
        </playlist></mlt>)")));
    const auto original = folder.filePath(u"before.wmproj"_s);
    const auto converted = folder.filePath(u"converted.wmproj"_s);
    CHECK_FALSE(ProfileConversion::write(project, folder.filePath(u"wrong.mlt"_s)));
    REQUIRE(ProfileConversion::write(project, original));
    ProfileParam vertical(1080, 1920, 30, 1, 9, 16, 1, 1, 709, false);
    REQUIRE(ProfileConversion::apply(project, vertical, u"vertical_hd_30"_s, 25., [](int frames) {
        CHECK(frames == 150);
        return u"00:00:06.000"_s;
    }));
    REQUIRE(ProfileConversion::write(project, converted));
    QDomDocument after;
    REQUIRE(Xml::docContentFromFile(after, converted, false));
    const auto profile = after.documentElement().firstChildElement(u"profile"_s);
    CHECK(profile.attribute(u"width"_s) == u"1080"_s);
    CHECK(profile.attribute(u"height"_s) == u"1920"_s);
    CHECK(profile.attribute(u"frame_rate_num"_s) == u"30"_s);
    const auto bin = after.elementsByTagName(u"playlist"_s).at(1).toElement();
    CHECK(Xml::getXmlProperty(bin, u"wunjo:docproperties.profile"_s) == u"vertical_hd_30"_s);
    CHECK(Xml::getXmlProperty(bin, u"wunjo:docproperties.motionSources"_s) == u"{\"motion\":\"Scene.jsx\"}"_s);
    CHECK(Xml::getXmlProperty(bin, u"wunjo:docproperties.scene3dSources"_s) == u"{\"scene\":\"Scene.js\"}"_s);
    CHECK(after.elementsByTagName(u"entry"_s).size() == 3);
    const auto guides = Xml::getXmlProperty(after.elementsByTagName(u"tractor"_s).at(0).toElement(), u"wunjo:sequenceproperties.guides"_s);
    const auto guide = QJsonDocument::fromJson(guides.toUtf8()).array().first().toObject();
    CHECK(guide.value(u"pos"_s).toInt() == 60);
    CHECK(guide.value(u"duration"_s).toInt() == 12);
    QDomDocument before;
    REQUIRE(Xml::docContentFromFile(before, original, false));
    CHECK(before.documentElement().firstChildElement(u"profile"_s).attribute(u"width"_s) == u"1920"_s);
    before.documentElement().removeChild(before.documentElement().lastChildElement(u"playlist"_s));
    CHECK_FALSE(ProfileConversion::write(before, original));
    REQUIRE(Xml::docContentFromFile(before, original, false));
    CHECK(ProfileConversion::valid(before));
}
