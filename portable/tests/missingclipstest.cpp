// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "doc/missingclipscontroller.h"

#include <QEventLoop>
#include <QTemporaryDir>
#include <QTimer>

using namespace Qt::StringLiterals;

namespace
{
using D = DocumentChecker;

D::DocumentResource resource(D::MissingType type, const QString &path, const QString &id)
{
    D::DocumentResource item;
    item.type = type;
    item.originalFilePath = path;
    item.clipId = id;
    return item;
}

void waitForSearch(MissingClipsController &controller)
{
    REQUIRE(controller.busy());
    QEventLoop loop;
    QObject::connect(&controller, &MissingClipsController::searchFinished, &loop, &QEventLoop::quit);
    QTimer::singleShot(5000, &loop, &QEventLoop::quit);
    loop.exec();
    REQUIRE_FALSE(controller.busy());
}
}

TEST_CASE("Proxy recovery respects missing originals and the user's choice", "[project][missingclips]")
{
    const auto original = resource(D::Clip, u"boat.mp4"_s, u"1"_s);
    const auto lost = resource(D::Proxy, u"boat-proxy.mp4"_s, u"1"_s);
    const auto available = resource(D::Proxy, u"beach-proxy.mp4"_s, u"2"_s);
    MissingClipsController controller({original, lost, available}, {});
    CHECK(controller.hasProxies());
    CHECK(controller.canRecreate());
    CHECK_FALSE(controller.accept(true));
    controller.usePlaceholders();
    REQUIRE(controller.canAccept());

    SECTION("Only a proxy with a usable source can be reloaded")
    {
        REQUIRE(controller.accept(true));
        const auto result = controller.items();
        CHECK(result.at(0).status == D::Placeholder);
        CHECK(result.at(1).status == D::Remove);
        CHECK(result.at(2).status == D::Reload);
    }
    SECTION("Disabling recreation removes unresolved proxies")
    {
        REQUIRE(controller.accept(false));
        CHECK(controller.items().at(2).status == D::Remove);
    }
}

TEST_CASE("Repair actions use source rows after sorting and respect protected resources", "[project][missingclips]")
{
    auto slides = resource(D::Clip, u"/original/Frame%04d.png"_s, u"1"_s);
    slides.clipType = ClipType::SlideShow;
    slides.hash = u"old-hash"_s;
    const auto image = resource(D::TitleImage, u"/original/Logo.png"_s, u"2"_s);
    const auto sound = resource(D::Clip, u"/original/Audio.wav"_s, u"3"_s);
    MissingClipsController controller({slides, image, sound}, {});
    controller.sort(2, false);
    controller.selectRows(0, 2, false);
    CHECK_FALSE(controller.canRemove());
    controller.removeSelected();
    CHECK(controller.items().first().status == D::Missing);

    SECTION("Manual slideshow repair preserves the image pattern")
    {
        QTemporaryDir directory;
        REQUIRE(directory.isValid());
        controller.selectRows(1, 1, false);
        REQUIRE(controller.editor().value(u"slides"_s).toBool());
        controller.replace(directory.path());
        const auto result = controller.items().first();
        CHECK(result.status == D::Fixed);
        CHECK(result.newFilePath == directory.filePath(u"Frame%04d.png"_s));
        CHECK(result.hash.isEmpty());
    }
    SECTION("Several clips can be removed together after sorting by status")
    {
        controller.selectRows(0, 1, false);
        controller.sort(1, true);
        REQUIRE(controller.canRemove());
        controller.removeSelected();
        const auto result = controller.items();
        CHECK(result.at(0).status == D::Remove);
        CHECK(result.at(1).status == D::Missing);
        CHECK(result.at(2).status == D::Remove);
        CHECK_FALSE(controller.canAccept());
    }
}

TEST_CASE("Recursive search distinguishes a proxy from an original with the same name", "[project][missingclips]")
{
    QTemporaryDir root;
    REQUIRE(root.isValid());
    REQUIRE(QDir(root.path()).mkdir(u"sub"_s));
    QFile file(root.filePath(u"sub/Boat.mp4"_s));
    REQUIRE(file.open(QIODevice::WriteOnly));
    REQUIRE(file.write("media") == 5);
    file.close();

    const auto clip = resource(D::Clip, u"/camera/Boat.mp4"_s, u"1"_s);
    const auto proxy = resource(D::Proxy, u"/proxy/Boat.mp4"_s, u"1"_s);
    MissingClipsController controller({proxy, clip}, {});
    CHECK_FALSE(controller.canRecreate());
    const auto folder = QUrl::fromLocalFile(root.path());
    controller.search(folder, false);
    waitForSearch(controller);
    CHECK(controller.canRecreate());
    CHECK(controller.hasProxies());
    CHECK(controller.items().last().newFilePath == file.fileName());
    controller.search(folder, true);
    waitForSearch(controller);
    CHECK_FALSE(controller.hasProxies());
    REQUIRE(controller.accept(true));
    const auto result = controller.items();
    CHECK(result.first().status == D::Fixed);
    CHECK(result.first().newFilePath == file.fileName());
}

TEST_CASE("Remote clips cannot be edited by an empty id", "[project][missingclips]")
{
    auto remote = resource(D::Clip, u"https://example.invalid/intro.mp4"_s, QString());
    remote.status = D::Remote;
    auto identified = remote;
    identified.clipId = u"24"_s;
    MissingClipsController controller({remote, identified}, {});
    controller.sort(-1, false); // Both rows have identical display values. Select in source order.
    controller.selectRows(0, 1, false);
    CHECK_FALSE(controller.canRemove());
    controller.selectRows(0, 0, false);
    CHECK_FALSE(controller.canEdit());
    controller.removeSelected();
    controller.replace(u"/file"_s);
    CHECK(controller.items().first().status == D::Remote);
    controller.selectRows(1, 1, false);
    REQUIRE(controller.canRemove());
    controller.removeSelected();
    CHECK(controller.items().last().status == D::Remove);
    CHECK(controller.hasRemote());
}
