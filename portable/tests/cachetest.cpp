/*
    SPDX-FileCopyrightText: 2022 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-FileCopyrightText: 2022 Eric Jiang
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#include "catch.hpp"
#include "test_utils.hpp"
// test specific headers
#include "doc/docundostack.hpp"
#include "doc/wunjodoc.h"

#include "core.h"
#include "project/dialogs/cachemanager.h"
#include "project/dialogs/projectcache.h"
#include <QTemporaryDir>
#include <QEventLoop>
#include <QTimer>
#include "utils/thumbnailcache.hpp"

#include <QStandardPaths>

TEST_CASE("Cache insert-remove", "[Cache]")
{
    // Create timeline
    auto binModel = pCore->projectItemModel();
    std::shared_ptr<DocUndoStack> undoStack = std::make_shared<DocUndoStack>(nullptr);

    // Here we do some trickery to enable testing.
    // We mock the project class so that the undoStack function returns our undoStack
    WunjoDoc document(undoStack);
    Mock<WunjoDoc> docMock(document);
    When(Method(docMock, getCacheDir)).AlwaysReturn(QDir(QStandardPaths::writableLocation(QStandardPaths::CacheLocation)));
    WunjoDoc &mockedDoc = docMock.get();

    pCore->projectManager()->testSetDocument(&mockedDoc);
    QDateTime documentDate = QDateTime::currentDateTime();
    WunjoTests::updateTimeline(false, QString(), QString(), documentDate, 0);
    auto timeline = mockedDoc.getTimeline(mockedDoc.uuid());
    pCore->projectManager()->testSetActiveTimeline(timeline);

    // Create bin clip
    QString binId = WunjoTests::createProducer(pCore->getProjectProfile(), "red", binModel, 20, false);

    SECTION("Insert and remove thumbnail")
    {
        QImage img(100, 100, QImage::Format_ARGB32_Premultiplied);
        img.fill(Qt::red);
        ThumbnailCache::get()->storeThumbnail(binId, 0, img, false);
        REQUIRE(ThumbnailCache::get()->checkIntegrity());
        ThumbnailCache::get()->storeThumbnail(binId, 0, img, false);
        REQUIRE(ThumbnailCache::get()->checkIntegrity());
    }
    pCore->projectManager()->closeCurrentDocument(false, false);
}

TEST_CASE("getAudioKey() should dereference `ok` param", "ThumbnailCache") {
    // Create timeline
    auto binModel = pCore->projectItemModel();
    std::shared_ptr<DocUndoStack> undoStack = std::make_shared<DocUndoStack>(nullptr);

    // Here we do some trickery to enable testing.
    // We mock the project class so that the undoStack function returns our undoStack
    WunjoDoc document(undoStack);
    Mock<WunjoDoc> docMock(document);
    When(Method(docMock, getCacheDir)).AlwaysReturn(QDir(QStandardPaths::writableLocation(QStandardPaths::CacheLocation)));
    WunjoDoc &mockedDoc = docMock.get();

    pCore->projectManager()->testSetDocument(&mockedDoc);
    QDateTime documentDate = QDateTime::currentDateTime();
    WunjoTests::updateTimeline(false, QString(), QString(), documentDate, 0);
    auto timeline = mockedDoc.getTimeline(mockedDoc.uuid());
    pCore->projectManager()->testSetActiveTimeline(timeline);

    // Create bin clip
    QString binId = WunjoTests::createProducer(pCore->getProjectProfile(), "red", binModel, 20, false);

    SECTION("Request invalid id")
    {
        // Catches a bug where, after setting *ok, the code checks
        //     if (ok) {
        // instead of
        //     if (*ok) {
        bool ok = true;
        WunjoTests::getAudioKey(QStringLiteral("nonexistent-key"), &ok);
        REQUIRE(ok == false);
    }
    SECTION("Request valid id")
    {
        bool ok = false;
        WunjoTests::getAudioKey(binId, &ok);
        REQUIRE(ok == true);
    }
    pCore->projectManager()->closeCurrentDocument(false, false);
}

TEST_CASE("Cache manager keeps selection and only deletes confirmed folders", "[Cache]")
{
    QTemporaryDir cache;
    REQUIRE(cache.isValid());
    const QDir root(cache.path());
    for (const auto &name : {QStringLiteral("101"), QStringLiteral("102"), QStringLiteral("103"), QStringLiteral("proxy"),
                             QStringLiteral("attica"), QStringLiteral("knewstuff")}) {
        REQUIRE(root.mkdir(name));
        QFile file(root.filePath(name + QStringLiteral("/data")));
        REQUIRE(file.open(QIODevice::WriteOnly));
        REQUIRE(file.resize(name == QStringLiteral("101") ? 200000 : 199999));
    }

    WunjoDoc document(std::make_shared<DocUndoStack>());
    Mock<WunjoDoc> mock(document);
    When(Method(mock, getCacheDir)).AlwaysDo([&](CacheType type, bool *ok, const QUuid) {
        *ok = type == SystemCacheRoot;
        return root;
    });
    ProjectCache project(&mock.get(), nullptr);
    CacheManager manager(&mock.get(), &project);
    QEventLoop waitForScan;
    QObject::connect(&manager, &CacheManager::changed, &waitForScan, &QEventLoop::quit);
    QTimer::singleShot(5000, &waitForScan, &QEventLoop::quit);
    if (manager.scanning()) {
        waitForScan.exec();
    }
    REQUIRE_FALSE(manager.scanning());
    REQUIRE(manager.selection()->model()->rowCount() == 3);
    manager.selectRows(0, 0, false);
    manager.selectRows(1, 1, true);
    REQUIRE(manager.selection()->selectedRows().size() == 2);
    const auto bytes = manager.selectedBytes();
    manager.sort(1, false);
    CHECK(manager.selectedBytes() == bytes);
    manager.selectRows(0, 2, false);
    CHECK(manager.selectedBytes() == 599998);

    const auto names = manager.prepareFolders(false).value(QStringLiteral("names")).toStringList();
    REQUIRE(names.size() == 2);
    CHECK_FALSE(names.contains(QStringLiteral("101")));
    manager.cancel();
    CHECK_FALSE(manager.removeConfirmed().isEmpty());
    REQUIRE(root.exists(QStringLiteral("102")));
    manager.prepareFolders(false);
    REQUIRE(manager.removeConfirmed().isEmpty());
    CHECK(root.exists(QStringLiteral("101")));
    CHECK_FALSE(root.exists(QStringLiteral("102")));
    CHECK_FALSE(root.exists(QStringLiteral("103")));
    CHECK(root.exists(QStringLiteral("proxy/data")));
}
