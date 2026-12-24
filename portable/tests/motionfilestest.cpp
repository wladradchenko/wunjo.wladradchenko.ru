// SPDX-License-Identifier: GPL-3.0-only
#include "catch.hpp"
#include "motion/motionfiles.h"
#include "motion/motionselection.h"

#include <QDomDocument>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QTemporaryDir>

using namespace Qt::StringLiterals;

TEST_CASE("Motion skills are private to the engine and read by exact name", "[Motion]")
{
    const auto root = QFileInfo(QString::fromUtf8(__FILE__)).absoluteDir().absoluteFilePath(u"../data/motion"_s);
    const auto index = MotionFiles::guidance(root).value(u"skills"_s).toList();
    REQUIRE(index.size() >= 6);
    for (const auto &entry : index) {
        const auto name = entry.toMap().value(u"name"_s).toString();
        CHECK_FALSE(entry.toMap().value(u"hint"_s).toString().isEmpty());
        CHECK(MotionFiles::guidance(root, name).value(u"source"_s).toString().contains(name));
        CHECK_FALSE(QFile::exists(root + u"/../guidance/skills/"_s + name + u".md"_s));
    }
    const auto graphics = MotionFiles::guidance(root, u"motion-graphics"_s).value(u"source"_s).toString();
    CHECK(graphics.contains(u"motion_write"));
    CHECK(graphics.contains(u"inline_image=true"));
    const auto media = MotionFiles::guidance(root, u"motion-media"_s).value(u"source"_s).toString();
    CHECK(media.contains(u"import_media(file_paths="));
    CHECK(media.contains(u"motion_attach_asset"));
    CHECK(MotionFiles::guidance(root, u"../motion-graphics"_s).contains(u"error"_s));
}

TEST_CASE("Motion scenes with embedded assets survive a project save without their templates", "[Motion]")
{
    const auto root = QFileInfo(QString::fromUtf8(__FILE__)).absoluteDir().absoluteFilePath(u"../data/motion"_s);
    auto files = MotionFiles::example(root);
    REQUIRE(MotionFiles::validScene(files));
    CHECK(files.keys() == QStringList({u"Scene.jsx"_s, u"motion.json"_s}));
    QJsonObject scenes;
    for (int i = 0; i < 8; ++i) {
        files.insert(u"media/clip.json"_s, QString(1024 * 1024, QChar(char16_t('A' + i))));
        REQUIRE(MotionFiles::validScene(files));
        MotionFiles::addScene(scenes, u"Scene"_s, files);
    }
    REQUIRE(scenes.size() == 8);
    QDomDocument doc;
    auto property = doc.createElement(u"property"_s);
    property.appendChild(doc.createTextNode(QString::fromUtf8(QJsonDocument(scenes).toJson(QJsonDocument::Compact))));
    doc.appendChild(property);
    QDomDocument reopened;
    REQUIRE(bool(reopened.setContent(doc.toByteArray())));
    REQUIRE(MotionFiles::decodeScenes(reopened.documentElement().text()) == scenes);
}

TEST_CASE("Motion sources survive an XML project round trip and export", "[Motion]")
{
    const auto scene = QJsonObject{{u"Scene.jsx"_s, u"import Caption from './parts/Caption';\nexport default () => <Caption/>"_s},
                                   {u"parts/Caption.jsx"_s, u"export default () => <text>Привет &amp; hello</text>"_s},
                                   {u"motion.json"_s, u"{\"seconds\":3}"_s}};
    REQUIRE(MotionFiles::validScene(scene));
    QDomDocument doc;
    auto property = doc.createElement(u"property"_s);
    property.setAttribute(u"name"_s, u"wunjo:docproperties.motionSources"_s);
    QJsonObject scenes;
    const auto first = MotionFiles::addScene(scenes, u"Revenue"_s, scene);
    auto other = scene;
    other.insert(u"Scene.jsx"_s, u"export default () => <circle/>"_s);
    const auto second = MotionFiles::addScene(scenes, u"Revenue"_s, other);
    REQUIRE(first != second);
    REQUIRE(scenes.size() == 2);
    const QJsonDocument sources(scenes);
    property.appendChild(doc.createTextNode(QString::fromUtf8(sources.toJson(QJsonDocument::Compact))));
    doc.appendChild(property);
    QDomDocument reopened;
    REQUIRE(bool(reopened.setContent(doc.toByteArray())));
    const auto restored = MotionFiles::decodeScenes(reopened.documentElement().firstChild().nodeValue());
    REQUIRE(restored == scenes);
    QTemporaryDir dest;
    for (const auto &id : {first, second}) {
        const auto record = restored.value(id).toObject();
        CHECK(record.value(u"name"_s).toString() == u"Revenue");
        REQUIRE(MotionFiles::exportScene(dest.path(), id, record.value(u"files"_s).toObject()));
        CHECK_FALSE(MotionFiles::exportScene(dest.path(), id, other));
        QFile file(dest.filePath(id + u"/Scene.jsx"_s));
        REQUIRE(file.open(QIODevice::ReadOnly));
        CHECK(file.readAll() == (id == first ? scene : other).value(u"Scene.jsx"_s).toString().toUtf8());
        CHECK(QFile::exists(dest.filePath(id + u"/parts/Caption.jsx"_s)));
        CHECK(MotionFiles::idFromMedia(u"C:\\renders\\Revenue--"_s + id + u".motion.mov"_s, restored) == id);
        CHECK(MotionFiles::idFromMedia(u"/moved/Renamed--"_s + id + u".motion.mov"_s, restored) == id);
    }
    CHECK_FALSE(MotionFiles::exportScene(dest.path(), u"Revenue"_s, scene));
    CHECK_FALSE(QFile::exists(dest.filePath(u"Revenue"_s)));
    CHECK(MotionFiles::idFromMedia(u"/media/Revenue.motion.mov"_s, restored).isEmpty());
    CHECK(MotionFiles::idFromMedia(u"Revenue--045dd3ca-b678-4c04-834c-1688f8d5a289.motion.mov"_s, restored).isEmpty());
}

TEST_CASE("Old Motion projects retain links only to their managed renders", "[Motion]")
{
    const auto json = uR"({"Revenue":{"Scene.jsx":"export default () => <rect/>"}})"_s;
    auto scenes = MotionFiles::decodeScenes(json);
    REQUIRE(scenes.size() == 1);
    REQUIRE(scenes == MotionFiles::decodeScenes(json));
    const auto id = scenes.keys().first();
    REQUIRE(MotionFiles::validId(id));
    const auto path = u"/motion-workspaces/124d6900-96af-4528-b8fb-c96e9af56621/renders/19033cef-dde3-4127-83d2-82ffeaa438d5/Revenue.motion.mov"_s;
    CHECK(MotionFiles::idFromMedia(path, scenes) == id);
    CHECK(MotionFiles::idFromMedia(u"/other/Revenue.motion.mov"_s, scenes).isEmpty());
    MotionFiles::addScene(scenes, u"Revenue"_s, {{u"Scene.jsx"_s, u"new"_s}});
    const auto saved = QString::fromUtf8(QJsonDocument(scenes).toJson());
    CHECK(MotionFiles::idFromMedia(path, MotionFiles::decodeScenes(saved)) == id);
}

TEST_CASE("Motion rejects invalid virtual files before export", "[Motion]")
{
    CHECK_FALSE(MotionFiles::validPath(u"../x.jsx"_s));
    CHECK_FALSE(MotionFiles::validPath(u"/x.jsx"_s));
    CHECK_FALSE(MotionFiles::validPath(u"lib\\x.jsx"_s));
    CHECK_FALSE(MotionFiles::validPath(u"lib/CON.js"_s));
    CHECK_FALSE(MotionFiles::validScene({{u"Scene.jsx"_s, u""_s}, {u"scene.jsx"_s, u""_s}}));
    CHECK_FALSE(MotionFiles::validScene({{u"Scene.jsx"_s, QString(131073, u'x')}}));
}

TEST_CASE("Motion budgets illustration data separately from executable code", "[Motion]")
{
    QJsonObject files{{u"Scene.jsx"_s, u"export default () => null"_s}, {u"art.json"_s, QString(3 * 1024 * 1024, u'0')}};
    CHECK(MotionFiles::validScene(files));
    files.insert(u"other.json"_s, files.value(u"art.json"_s));
    CHECK_FALSE(MotionFiles::validScene(files));
    files.remove(u"other.json"_s);
    files.insert(u"art.json"_s, QString(4 * 1024 * 1024 + 1, u'0'));
    CHECK_FALSE(MotionFiles::validScene(files));
    CHECK(MotionFiles::example(QString()).isEmpty());
}

TEST_CASE("Motion selection covers only visible pixels in normalized frame coordinates", "[Motion]")
{
    MotionSelection selection;
    QImage image(8, 4, QImage::Format_ARGB32);
    image.fill(Qt::transparent);
    image.setPixel(2, 1, 0xff123456u);
    image.setPixel(5, 2, 0xff123456u);
    const auto elements = selection.load(image, {{u"fox"_s, 0x123456}, {u"occluded"_s, 0xabcdef}});
    REQUIRE(elements.size() == 1);
    const auto box = elements.constFirst().toMap();
    CHECK(box.value(u"id"_s).toString() == u"fox");
    CHECK(box.value(u"x"_s).toDouble() == .25);
    CHECK(box.value(u"y"_s).toDouble() == .25);
    CHECK(box.value(u"width"_s).toDouble() == .5);
    CHECK(box.value(u"height"_s).toDouble() == .5);
    CHECK(selection.pick(.26, .26) == u"fox");
    CHECK(selection.pick(.5, .5).isEmpty());
    CHECK(selection.pick(1, 0).isEmpty());
    CHECK(selection.pick(0, -1).isEmpty());
    selection.load({}, {});
    CHECK(selection.pick(.26, .26).isEmpty());
}
