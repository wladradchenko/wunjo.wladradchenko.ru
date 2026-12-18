// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "project/dialogs/archivejob.h"
#include "project/dialogs/projectfiles.h"

#include <QDir>
#include <QFile>
#include <QFuture>
#include <QTemporaryDir>

using namespace Qt::StringLiterals;
using namespace ProjectArchive;

namespace
{
QString store(const QDir &dir, const QString &name, const QByteArray &data)
{
    QFile file(dir.filePath(name));
    REQUIRE(dir.mkpath(QFileInfo(file).absolutePath()));
    REQUIRE(file.open(QIODevice::WriteOnly));
    REQUIRE(file.write(data) == data.size());
    return file.fileName();
}

QByteArray load(const QString &path)
{
    QFile file(path);
    REQUIRE(file.open(QIODevice::ReadOnly));
    return file.readAll();
}

QString run(const Job &job, bool cancel = false)
{
    QPromise<QString> progress;
    progress.start();
    if (cancel) {
        progress.future().cancel();
    }
    const auto error = job.run(progress);
    progress.finish();
    return error;
}
}

TEST_CASE("Archive filters count slideshow frames, subtitles and proxy replacements together", "[Archive]")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    QDir dir(temp.path());
    Plan plan;
    plan.add(Kind::Video, store(dir, u"intro.mp4"_s, "intro"), u"1"_s);
    plan.add(Kind::Video, store(dir, u"unused.mp4"_s, "unused"), u"2"_s, false);
    plan.add(Kind::Proxy, store(dir, u"1.mov"_s, "proxy"), u"1"_s);
    plan.add(Kind::Subtitle, store(dir, u"en.srt"_s, "sub"));
    store(dir, u"frame.001.png"_s, "A");
    store(dir, u"frame.002.png"_s, "BB");
    store(dir, u"frameX003.png"_s, "ignore");
    plan.add(Kind::Slideshow, dir.filePath(u"frame.%03d.png?begin=1"_s), u"3"_s);
    CHECK(plan.select(false, false).files.size() == 6);
    CHECK(plan.select(false, true).files.size() == 5);
    CHECK(plan.select(true, false).files.size() == 5);
    const auto filtered = plan.select(true, true);
    CHECK(filtered.files.size() == 4);
    CHECK(filtered.bytes == 11);
    CHECK(filtered.missing == 0);
    CHECK(plan.select(false, false).files.size() == 6);
}

TEST_CASE("Archive round trip preserves duplicate names and cancellation preserves the previous copy", "[Archive]")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const QDir dir(temp.path());
    Plan plan;
    const auto first = store(dir, u"a/logo.png"_s, "one");
    const auto second = store(dir, u"b/logo.png"_s, "two");
    plan.add(Kind::Image, first);
    plan.add(Kind::Image, second);
    Job job;
    job.xml = u"<mlt><chain><property name='resource'>%1</property></chain></mlt>"_s.arg(second.toHtmlEscaped());
    job.source = store(dir, u"source/test.wmproj"_s, job.xml.toUtf8());
    job.selection = plan.select(false, false);
    job.folder = temp.path();
    for (const auto format : {Format::Zip, Format::TarGz}) {
        job.format = format;
        REQUIRE(run(job).isEmpty());
        const QString path = dir.filePath(job.target());
        const auto original = load(path);
        job.overwrite.insert(job.target());
        REQUIRE_FALSE(run(job, true).isEmpty());
        CHECK(load(path) == original);

        Job extract;
        extract.source = path;
        extract.contents = Job::inspect(path);
        REQUIRE(extract.contents.error.isEmpty());
        REQUIRE(extract.contents.paths.size() == 3);
        extract.folder = path + u"-output"_s;
        REQUIRE(dir.mkpath(extract.folder));
        REQUIRE_FALSE(run(extract, true).isEmpty());
        REQUIRE(run(extract).isEmpty());
        QDir output(extract.folder);
        CHECK(load(output.filePath(u"images/logo.png"_s)) == "one");
        CHECK(load(output.filePath(u"images/logo-0001.png"_s)) == "two");
        CHECK(load(output.filePath(extract.target())).contains("images/logo-0001.png"));
        CHECK_FALSE(run(extract).isEmpty());
    }
}

TEST_CASE("Playlists expose slideshow source patterns separately from display labels", "[Archive]")
{
    QTemporaryDir temp;
    REQUIRE(temp.isValid());
    const QDir dir(temp.path());
    const QString path = store(dir, u"nested.mlt"_s,
                               u"<mlt root='%1'><producer><property name='resource'>.all.png</property></producer>"
                               u"<chain><property name='resource'>clip%03d.jpg</property></chain></mlt>"_s.arg(temp.path().toHtmlEscaped()).toUtf8());
    QStringList patterns;
    REQUIRE(ProjectFiles::extractPlaylistUrls(path, &patterns).isEmpty());
    REQUIRE(patterns.size() == 2);
    CHECK(patterns.contains(dir.filePath(u".all.png"_s)));
    CHECK(patterns.contains(dir.filePath(u"clip%03d.jpg"_s)));
    CHECK(ProjectFiles::extractPlaylistUrls(path).size() == 2);
}
