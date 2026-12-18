// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "project/dialogs/backupcatalog.h"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QLocale>
#include <QTemporaryDir>

using namespace Qt::StringLiterals;

TEST_CASE("Backup discovery preserves dotted names and limits recovery to the requested project", "[project][backup]")
{
    QTemporaryDir projectDir;
    REQUIRE(projectDir.isValid());
    const QDir folder(projectDir.filePath(u".backup"_s));
    REQUIRE(folder.mkpath(u"."_s));
    const QUrl root = QUrl::fromLocalFile(projectDir.path());
    const QString name = QDir(projectDir.path()).dirName() + u".reel-v2"_s;
    const QUrl project = QUrl::fromLocalFile(projectDir.filePath(name + u".wmproj"_s));
    const auto create = [&folder, &name](const QString &suffix) {
        QFile file(folder.filePath(name + suffix));
        REQUIRE(file.open(QIODevice::WriteOnly));
        REQUIRE(file.write("<mlt/>") == 6);
        return file.fileName();
    };
    const QString backup = create(u"-123-2024-10-31-17-35.wmproj"_s);
    const QString preview = create(u"-123-2024-10-31-17-35.wmproj.jpg"_s);
    const QString invalidDate = create(u"-456-2024-13-31-17-35.wmproj"_s);
    create(u"-2024-10-31-17-36.wmproj"_s);
    create(u"--2024-10-31-17-37.wmproj"_s);
    create(u"-copy-123-2024-10-31-17-35.wmproj"_s);

    SECTION("The open project has a known document id")
    {
        BackupCatalog catalog(project, root, u"123"_s);
        REQUIRE(catalog.entries().size() == 1);
        const auto entry = catalog.entries().first().toMap();
        const QDateTime date(QDate(2024, 10, 31), QTime(17, 35));
        CHECK(entry.value(u"date"_s).toString() == QLocale().toString(date, QLocale::ShortFormat));
        CHECK(entry.value(u"preview"_s).toUrl() == QUrl::fromLocalFile(preview));
        QUrl revealed;
        QObject::connect(&catalog, &BackupCatalog::revealRequested, [&](const QUrl &url) { revealed = url; });
        catalog.reveal(0);
        CHECK(revealed == QUrl::fromLocalFile(backup));
        REQUIRE(catalog.choose(0));
        CHECK(catalog.selectedFile() == backup);
        REQUIRE(QFile::remove(backup));
        CHECK_FALSE(catalog.choose(0));
        CHECK(catalog.selectedFile().isEmpty());
        CHECK_FALSE(catalog.choose(-1));
        CHECK_FALSE(catalog.choose(1));
    }

    SECTION("Recovery without an id includes legacy files but excludes similarly named projects")
    {
        BackupCatalog catalog(project, root, QString());
        CHECK(catalog.entries().size() == 4);
    }

    SECTION("An invalid timestamp falls back to the file modification date")
    {
        BackupCatalog catalog(project, root, u"456"_s);
        REQUIRE(catalog.entries().size() == 1);
        const auto entry = catalog.entries().first().toMap();
        CHECK(entry.value(u"date"_s).toString() == QLocale().toString(QFileInfo(invalidDate).lastModified(), QLocale::ShortFormat));
        CHECK(entry.value(u"preview"_s).toUrl().isEmpty());
        REQUIRE(QFile::resize(invalidDate, 0));
        CHECK_FALSE(catalog.choose(0));
    }
}
