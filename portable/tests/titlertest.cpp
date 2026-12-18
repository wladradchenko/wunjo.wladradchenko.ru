/*
    SPDX-FileCopyrightText: 2022 Eric Jiang
    SPDX-FileCopyrightText: 2022 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#include "test_utils.hpp"
#include "titler/titleassets.h"
#include "titler/titledocument.h"
#include <QImage>
#include <QTemporaryDir>

TEST_CASE("Title text alignment anchors", "[Titler]")
{
    TitleDocument doc;
    for (auto alignment : {Qt::AlignLeft, Qt::AlignRight, Qt::AlignHCenter}) {
        auto item = doc.create("text", {100, 0, 0, 0}, "Hello, world!", {{"align", int(alignment)}});
        const auto before = TitleDocument::bounds(item);
        TitleDocument::edit(item, {{"text", "Hello, longer string!"}});
        const auto after = TitleDocument::bounds(item);
        CHECK(after.width() > before.width());
        if (alignment == Qt::AlignLeft)
            CHECK(after.left() == Approx(before.left()));
        else if (alignment == Qt::AlignRight)
            CHECK(after.right() == Approx(before.right()));
        else
            CHECK(after.center().x() == Approx(before.center().x()));
    }
}

TEST_CASE("Title XML round trip", "[Titler]")
{
    TitleDocument doc({1280, 720}, 90);
    doc.background = "#80567890";
    doc.start = QRectF(10, 20, 640, 360);
    doc.items.append(doc.create("ellipse", {20, 30, 200, 100}, "", {{"fill", "#80aa0000"}}));
    auto text = doc.create("text", {100, 200, 0, 0}, "А & Б\n<%s>", {{"writer", 1}, {"rz", 25}, {"shadow", 1}});
    doc.items.append(text);
    QTemporaryDir dir;
    const auto path = dir.filePath("example.png");
    QImage image(64, 48, QImage::Format_RGB32);
    image.fill(Qt::red);
    REQUIRE(image.save(path));
    doc.items.append(doc.create("image", {}, path, {}));
    const auto saved = doc.xml(true);
    REQUIRE(QFile::remove(path));
    CHECK(doc.xml(true).documentElement().isNull());
    CHECK_FALSE(doc.xml(false).documentElement().isNull());
    TitleDocument copy;
    REQUIRE(copy.load(saved, dir.path()));
    REQUIRE(copy.items.size() == 3);
    CHECK(copy.duration == 90);
    CHECK(copy.background == doc.background);
    CHECK(copy.start == doc.start);
    CHECK(copy.end == doc.end);
    CHECK(TitleDocument::contains(copy.items.first(), {120, 80}));
    CHECK_FALSE(TitleDocument::contains(copy.items.first(), {20, 30}));
    CHECK(copy.items[1]["text"] == text["text"]);
    CHECK(copy.items[1]["writer"].toBool());
    CHECK(copy.items[1]["shadow"].toBool());
    CHECK(copy.items[1]["rz"].toInt() == 25);
    CHECK_FALSE(copy.items.last()["missing"].toBool());
    CHECK(copy.items.last()["w"].toInt() == 64);
    CHECK(copy.xml().toString().contains("base64="));
    CHECK_FALSE(copy.load(QDomDocument(), {}));
}

TEST_CASE("Title animation, layer order and typewriter XML codes survive editing", "[Titler]")
{
    TitleDocument doc({1920, 1080}, 125);
    doc.start = QRectF(120, 80, 960, 540);
    doc.end = QRectF(-240, -160, 3840, 2160);
    doc.background = "#7f001122";
    auto item = doc.create("text", {40, 120, 0, 0}, "Example", {});
    CHECK(item["mode"].toInt() == 1);
    const QString gradient = "#ff112233;#ff445566;10;85;135";
    for (int mode : {0, 1, 2, 3}) {
        TitleDocument::edit(item, {{"mode", mode}, {"step", 12}, {"writer", true}, {"sigma", 4}, {"seed", 9}, {"gradient", gradient}, {"z", -35}});
        doc.items = {item};
        const auto saved = doc.xml();
        const auto layer = saved.documentElement().firstChildElement("item");
        CHECK(layer.attribute("z-index") == "-35");
        CHECK(layer.firstChildElement("content").attribute("typewriter") == QString("1;12;%1;4;9").arg(mode));
        TitleDocument copy;
        REQUIRE(copy.load(saved, {}));
        CHECK(copy.start == doc.start);
        CHECK(copy.end == doc.end);
        CHECK(copy.background == doc.background);
        CHECK(copy.items.first()["gradient"].toString() == gradient);
        CHECK(copy.items.first()["mode"].toInt() == mode);
    }
}

TEST_CASE("Independent title image scales survive rotation and reopening", "[Titler]")
{
    TitleDocument doc;
    QTemporaryDir dir;
    const auto path = dir.filePath("layer.png");
    QImage image(160, 80, QImage::Format_RGB32);
    image.fill(Qt::blue);
    REQUIRE(image.save(path));
    auto item = doc.create("image", {}, path, {});
    REQUIRE(item["linked"].toBool());
    TitleDocument::edit(item, {{"zoom", 150.}, {"stretch", .5}, {"rz", 30}});
    doc.items.append(item);
    TitleDocument copy;
    REQUIRE(copy.load(doc.xml(), {}));
    auto &layer = copy.items.first();
    CHECK_FALSE(layer["linked"].toBool());
    CHECK(layer["stretch"].toDouble() == Approx(.5));
    TitleDocument::edit(layer, {{"rz", 0}});
    CHECK(TitleDocument::bounds(layer).width() == Approx(240.));
    CHECK(TitleDocument::bounds(layer).height() == Approx(60.));
}

TEST_CASE("Restore template names saved by both title dialogs", "[Titler]")
{
    CHECK(TitleAssets::templateKey("Zebra 42.kdenlivetitle") == "Zebra 42");
    CHECK(TitleAssets::templateKey("Титр.2.kdenlivetitle") == "Титр.2");
    CHECK(TitleAssets::templateKey("Титр.2") == "Титр.2");
    CHECK(TitleAssets::templateKey({}).isEmpty());
    const auto path = QDir::temp().absoluteFilePath("A #1 %20.kdenlivetitle");
    CHECK(TitleAssets::templateKey(path) == path);
    CHECK(TitleAssets::localPath(QUrl::fromLocalFile(path).toString(QUrl::FullyEncoded)) == path);
}
