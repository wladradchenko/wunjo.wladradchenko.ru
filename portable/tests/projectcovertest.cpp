// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "doc/projectcover.h"

#include <QDomDocument>
#include <QFile>
#include <QRandomGenerator>
#include <QTemporaryDir>

using namespace Qt::StringLiterals;

TEST_CASE("Project cover travels with the XML and is replaced on save", "[ProjectCover]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    QFile file(folder.filePath(u"Первый.wmproj"_s));
    QDomDocument scene;
    REQUIRE(scene.setContent(QByteArray("<?xml version=\"1.0\"?><mlt><profile/><tractor id=\"main\"/></mlt>")));
    const auto save = [&] {
        REQUIRE(file.open(QIODevice::WriteOnly));
        const auto xml = scene.toByteArray();
        REQUIRE(file.write(xml) == xml.size());
        file.close();
    };
    save();
    REQUIRE(ProjectCover::read(file.fileName()).isNull());

    QImage frame(1920, 1080, QImage::Format_RGB32);
    QRandomGenerator random(42);
    for (int y = 0; y < frame.height(); ++y) {
        auto *row = reinterpret_cast<QRgb *>(frame.scanLine(y));
        for (int x = 0; x < frame.width(); ++x) {
            row[x] = qRgb(random.bounded(256), 50, 25);
        }
    }
    ProjectCover::embed(scene, frame, frame.size());
    save();
    REQUIRE(file.size() > 8192);
    REQUIRE(file.rename(folder.filePath(u"Moved.wmproj"_s)));
    const QImage cover = ProjectCover::read(file.fileName());
    REQUIRE(cover.size() == QSize(960, 540));
    REQUIRE(file.open(QIODevice::ReadOnly));
    QDomDocument reopened;
    REQUIRE(reopened.setContent(&file));
    file.close();
    REQUIRE(reopened.documentElement().firstChildElement().tagName() == u"profile"_s);
    REQUIRE(reopened.elementsByTagName(u"tractor"_s).at(0).toElement().attribute(u"id"_s) == u"main"_s);

    scene = reopened;
    frame.fill(Qt::blue);
    ProjectCover::embed(scene, frame, QSize(1080, 1920));
    save();
    REQUIRE(scene.toByteArray().count("wunjo-cover-v1:") == 1);
    const auto vertical = ProjectCover::read(file.fileName());
    REQUIRE(vertical.size() == QSize(540, 960));
    REQUIRE(vertical.pixelColor(100, 100).blue() > 240);

    frame.fill(Qt::black);
    ProjectCover::embed(scene, frame, frame.size());
    save();
    REQUIRE(ProjectCover::read(file.fileName()).isNull());
    REQUIRE(scene.documentElement().firstChild().isElement());
}

TEST_CASE("Unavailable or broken project covers do not prevent startup", "[ProjectCover]")
{
    QTemporaryDir folder;
    QFile file(folder.filePath(u"broken.wmproj"_s));
    REQUIRE(ProjectCover::read(file.fileName()).isNull());
    for (const auto &payload : {QByteArray("!invalid!-->"), QByteArray("YWJjZA==-->"), QByteArray("YWJj"), QByteArray(600000, 'a') + "-->"}) {
        REQUIRE(file.open(QIODevice::WriteOnly));
        file.write("<mlt><!--wunjo-cover-v1:");
        file.write(payload);
        file.close();
        REQUIRE(ProjectCover::read(file.fileName()).isNull());
    }
}
