// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "project/dialogs/slideshowdialog.h"

#include <QEventLoop>
#include <QFile>
#include <QTemporaryDir>
#include <QTimer>

using namespace Qt::StringLiterals;

namespace {
void addFrame(const QString &path)
{
    QFile frame(path);
    REQUIRE(frame.open(QIODevice::WriteOnly));
}

void waitForImages(SequenceImages &images)
{
    QEventLoop loop;
    QObject::connect(&images, &SequenceImages::changed, &loop, &QEventLoop::quit);
    QTimer::singleShot(5000, &loop, &QEventLoop::quit);
    if (images.busy()) {
        loop.exec();
        REQUIRE_FALSE(images.busy());
    }
}
}

TEST_CASE("Color clip keeps the project duration and opaque MLT color", "[project][clipcreation]")
{
    const Timecode tc;
    ColorClipDialog color(tc, false, QColor(Qt::black), 125, 48);
    CHECK_FALSE(color.accepted());
    CHECK(color.property("initialDuration").toInt() == 48);
    CHECK(color.formatFrame(48, 0) == u"00:00:01:23"_s);
    CHECK(color.parseFrame(u"00:00:01:23"_s, 0) == 48);
    CHECK_FALSE(color.accept({}, QColor(), 25));
    CHECK_FALSE(color.accept({}, Qt::white, -1));
    REQUIRE(color.accept(u"Sea"_s, QColor(32, 118, 87, 50), 48));
    CHECK(color.duration() == 48);
    CHECK(color.name() == u"Sea"_s);
    CHECK(color.resource() == u"0x207657ff"_s);
    CHECK(color.color().alpha() == 255);

    ColorClipDialog frames(tc, true, Qt::white, 125, 500);
    CHECK(frames.property("initialDuration").toInt() == 125);
    CHECK(frames.formatFrame(125, 0) == u"125"_s);
    CHECK(frames.parseFrame(u"125"_s, 0) == 125);
    const ClipDuration dropFrame(Timecode(Timecode::HH_MM_SS_FF, 30000.0 / 1001));
    CHECK(dropFrame.parseFrame(dropFrame.formatFrame(1800, 0), 0) == 1800);
}

TEST_CASE("First frame, preview and saved MLT resource select the same files", "[project][clipcreation]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    const QString first = u"take.[A]+_0098.png"_s;
    const QString next = u"take.[A]+_0100.png"_s;
    const QString last = u"take.[A]+_0200.png"_s;
    for (const auto &name : {first, next, last, u"take.[A]+_0097.png"_s, u"take.[A]+_099.png"_s, u"takeXAA_0099.png"_s, u"take.[A]+_0301.png"_s}) {
        addFrame(folder.filePath(name));
    }
    const auto sequence = ImageSequence::scan(folder.filePath(first), {});
    CHECK(sequence.resource == folder.filePath(u"take.[A]+_%04d.png?begin=98"_s));
    const QStringList expected{first, next, last};
    CHECK(sequence.files == expected);
    CHECK(ImageSequence::scan(sequence.resource, {}).files == expected);
    CHECK(ImageSequence::scan(folder.filePath(u"take.[A]+_%04d.png?begin:98"_s), {}).files == expected);
    CHECK(ImageSequence::scan(folder.filePath(u"image.png"_s), {}).files.isEmpty());
    CHECK(ImageSequence::scan({}, u"png"_s).files.isEmpty());
    const auto all = ImageSequence::scan(folder.path(), u"png"_s);
    CHECK(all.resource == folder.filePath(u".all.png"_s));
    CHECK(all.files.size() == 7);
}

TEST_CASE("Changing the source while scanning cannot accept stale files", "[project][clipcreation]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    addFrame(folder.filePath(u"old.png"_s));
    addFrame(folder.filePath(u"new.jpg"_s));
    SequenceImages files;
    files.load(folder.path(), u"png"_s);
    files.load(folder.path(), u"jpg"_s);
    CHECK(files.busy());
    CHECK(files.rowCount() == 0);
    waitForImages(files);
    REQUIRE(files.rowCount() == 1);
    CHECK(files.data(files.index(0), Qt::DisplayRole).toString() == u"new.jpg"_s);
    files.setThumbnails(true);
    CHECK(files.data(files.index(0), Qt::DecorationRole).toUrl().toLocalFile() == folder.filePath(u"new.jpg"_s));
    files.setThumbnails(false);
    CHECK_FALSE(files.data(files.index(0), Qt::DecorationRole).isValid());
}

TEST_CASE("Image sequence preserves producer settings on edit and reopen", "[project][clipcreation]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    addFrame(folder.filePath(u"01.png"_s));
    addFrame(folder.filePath(u"02.png"_s));
    const QString path = folder.filePath(u".all.png"_s);
    const QMap<QString, QString> saved{{u"ttl"_s, u"50"_s}, {u"fade"_s, u"1"_s}, {u"loop"_s, u"1"_s}, {u"crop"_s, u"0"_s},
                                       {u"luma_duration"_s, u"12"_s}, {u"luma_file"_s, folder.filePath(u"custom.pgm"_s)},
                                       {u"softness"_s, u"35"_s}, {u"animation"_s, u"Custom pan"_s}, {u"low-pass"_s, u"1"_s}};
    SlideshowDialog editor(Timecode(), path, {}, saved);
    auto draft = editor.property("initial").toMap();
    CHECK(draft.value(u"editing"_s).toBool());
    CHECK(draft.value(u"byType"_s).toBool());
    CHECK(editor.property("formats").toList().size() == 13);
    CHECK_FALSE(editor.accept(draft));
    auto &images = *static_cast<SequenceImages *>(editor.images());
    images.load(draft.value(u"folder"_s).toString(), draft.value(u"extension"_s).toString());
    waitForImages(images);
    CHECK_FALSE(editor.accepted());
    SECTION("Saving without changes")
    {
        REQUIRE(editor.accept(draft));
        CHECK(editor.properties() == saved);
        CHECK(editor.duration() == 100);
        CHECK(editor.resource() == path);
    }
    SECTION("Changing duration and disabling a transition and animation")
    {
        draft.insert(u"ttl"_s, 0);
        CHECK_FALSE(editor.accept(draft));
        draft.insert(u"ttl"_s, 2147483647);
        CHECK_FALSE(editor.accept(draft));
        draft.insert(u"ttl"_s, 1);
        draft.insert(u"fade"_s, false);
        draft.insert(u"animation"_s, QString());
        REQUIRE(editor.accept(draft));
        CHECK(editor.duration() == 2);
        CHECK(editor.properties().value(u"luma_file"_s).isEmpty());
        CHECK(editor.properties().value(u"low-pass"_s) == u"0"_s);
        SlideshowDialog reopened(Timecode(), editor.resource(), {}, editor.properties());
        const auto values = reopened.property("initial").toMap();
        CHECK(values.value(u"ttl"_s).toInt() == 1);
        CHECK_FALSE(values.value(u"fade"_s).toBool());
        CHECK_FALSE(values.value(u"lowPass"_s).toBool());
    }
}
