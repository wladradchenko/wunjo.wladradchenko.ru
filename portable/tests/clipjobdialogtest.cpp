// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "jobs/clipjoboutput.h"
#include "project/dialogs/clipjobsettings.h"
#include "project/dialogs/transcodechoice.h"
#include "project/dialogs/transcodesession.h"

#include <KConfig>
#include <KConfigGroup>
#include <QFile>
#include <QTemporaryDir>

using namespace Qt::StringLiterals;

TEST_CASE("Cut clip handles missing streams and extension changes", "[project][clipjobs]")
{
    CutClipDialog cut(u"/folder.v1/take.mp4"_s, {}, u"h264"_s, u"aac"_s, true, true);
    CHECK_FALSE(cut.result().has_value());
    CHECK(cut.destination(u"/folder.v1/take"_s, u"libx264"_s, u"copy"_s) == u"/folder.v1/take.mov"_s);
    CHECK(cut.destination(u"take.mov"_s, u"copy"_s, u"copy"_s) == u"take.mp4"_s);
    CHECK(cut.parameters(u"copy"_s, u"copy"_s) == u"-c:a copy -c:v copy"_s);
    CHECK(cut.parameters({}, u"aac"_s) == u"-vn -c:a aac"_s);
    CHECK(cut.parameters(u"libx264"_s, {}) == u"-an -c:v libx264"_s);
    CHECK(cut.parameters({}, {}).isEmpty());
}

TEST_CASE("Custom job retains paths, list selections and the current frame token", "[project][clipjobs]")
{
    const QMap<QString, QString> job{{u"parameters"_s, u"-i {source} -i {param1} -s {param2} {output}"_s},
                                     {u"param1type"_s, u"file"_s}, {u"param2type"_s, u"list"_s}, {u"param2list"_s, u"full size  half size"_s}};
    CustomJobDialog dialog(job);
    REQUIRE(dialog.hasParameters());
    CHECK(dialog.parameters().isEmpty());
    CHECK_FALSE(CustomJobDialog({}).hasParameters());
    const auto fields = dialog.property("initial").toMap().value(u"fields"_s).toList();
    REQUIRE(fields.size() == 2);
    CHECK(fields.last().toMap().value(u"choices"_s).toStringList().at(1) == u"half size"_s);
    dialog.accept({{u"param1value"_s, u"/media/Logo 1.png"_s}, {u"param2value"_s, u"half size"_s}});
    CHECK(dialog.parameters().value(u"param1value"_s) == u"/media/Logo 1.png"_s);
    CHECK(dialog.parameters().value(u"param2value"_s) == u"half size"_s);

    auto frame = job;
    frame.insert(u"param1type"_s, u"frame"_s);
    frame.insert(u"parameters"_s, u"{param1}"_s);
    CustomJobDialog current(frame);
    current.accept({});
    CHECK(current.parameters().size() == 1);
    CHECK(current.parameters().value(u"param1value"_s) == u"%tmpfile"_s);
}

TEST_CASE("Clip jobs preserve old settings and only save confirmed changes", "[project][clipjobs]")
{
    QTemporaryDir dir;
    REQUIRE(dir.isValid());
    const auto path = dir.filePath(u"clipjobsettings.rc"_s);
    const QString key = u"sample"_s;
    {
        KConfig config(path, KConfig::SimpleConfig);
        config.group("Ids").writeEntry(key, u"Preview"_s);
        config.group("Param2List").writeEntry(key, u"Small  Large"_s);
        config.group("Parameters").writeEntry(key, u"-i {source} {param2} {output}"_s);
        config.group("FolderUse").writeEntry(u"scenesplit"_s, u"nooutput"_s);
    }
    ClipJobSettings editor(key, path);
    const auto initial = editor.property("initial").toMap();
    auto rows = initial.value(u"jobs"_s).toList();
    const int index = initial.value(u"current"_s).toInt();
    REQUIRE(index >= 2);
    auto item = rows.at(index).toMap();
    REQUIRE(item.value(u"Ids"_s).toString() == u"Preview"_s);
    CHECK(item.value(u"Param2List"_s).toString() == u"Small  Large"_s);
    CHECK_FALSE(editor.warning({}, u"unbalanced\""_s).isEmpty());
    CHECK_FALSE(editor.warning(dir.path(), {}).isEmpty());
    item.insert(u"Ids"_s, u"Final"_s);
    rows[index] = item;
    CHECK(KConfig(path).group("Ids").readEntry(key, QString()) == u"Preview"_s);
    REQUIRE(editor.save(rows));
    ClipJobSettings reopened(key, path);
    const auto saved = reopened.property("initial").toMap().value(u"jobs"_s).toList();
    CHECK(saved.at(index).toMap().value(u"Ids"_s).toString() == u"Final"_s);
    CHECK(saved.at(index).toMap().value(u"Param2List"_s).toString() == u"Small  Large"_s);
    rows.removeAt(index);
    REQUIRE(reopened.save(rows));
    KConfig config(path, KConfig::SimpleConfig);
    CHECK_FALSE(config.group("Ids").hasKey(key));
    CHECK_FALSE(config.group("Param2List").hasKey(key));
    CHECK(config.group("FolderUse").readEntry(u"scenesplit"_s, QString()) == u"nooutput"_s);
}

TEST_CASE("Transcoding protects input files and asks before overwriting", "[project][clipjobs]")
{
    QTemporaryDir dir;
    REQUIRE(dir.isValid());
    const auto path = dir.filePath(u"source file.mp4"_s);
    const auto output = dir.filePath(u"destination.mov"_s);
    REQUIRE(QFile(path).open(QIODevice::WriteOnly));
    REQUIRE(QFile(output).open(QIODevice::WriteOnly));
    TranscodeSession session({path}, u"-codec copy %1.mov"_s);
    QString prompt;
    QObject::connect(&session, &TranscodeSession::confirmOverwrite, &session, [&](const QString &file) { prompt = file; });
    session.start(path, path, u"-codec copy %1.mp4"_s);
    CHECK(session.property("failed").toBool());
    CHECK(prompt.isEmpty());
    session.start(path, output, u"-codec copy %1.mov"_s);
    CHECK(prompt == output);
    session.overwrite(false);
    CHECK_FALSE(session.property("busy").toBool());
    CHECK(session.suggestedPath(path, u"-codec copy %1.mov"_s) == path + u".mov"_s);
}

TEST_CASE("Clip job output only replaces files after successful encoding", "[project][clipjobs]")
{
    QTemporaryDir dir;
    REQUIRE(dir.isValid());
    const auto path = dir.filePath(u"source file.mp4"_s);
    QFile original(path);
    REQUIRE(original.open(QIODevice::WriteOnly));
    REQUIRE(original.write("original") == 8);
    original.close();

    CutClipDialog cut(dir.filePath(u"cut.mp4"_s), {}, u"h264"_s, {}, true, true, path);
    CHECK_FALSE(cut.outputError(path).isEmpty());
    CHECK_FALSE(cut.outputError(dir.path()).isEmpty());
    CHECK(cut.outputError(dir.filePath(u"cut.mp4"_s)).isEmpty());
    CHECK(cut.exists(path));

    for (const bool overwrite : {false, true}) {
        ClipJobOutput output(path, overwrite);
        CHECK_FALSE(output.commit());
        QFile staged(output.path());
        REQUIRE(staged.open(QIODevice::WriteOnly));
        REQUIRE(staged.write("encoded") == 7);
        staged.close();
        REQUIRE(original.open(QIODevice::ReadOnly));
        CHECK(original.readAll() == "original");
        original.close();
        CHECK(output.commit() == overwrite);
    }
    REQUIRE(original.open(QIODevice::ReadOnly));
    CHECK(original.readAll() == "encoded");
}

TEST_CASE("Seekable profiles keep input options and use the right streams", "[project][clipjobs]")
{
    TranscodeSeek::TranscodeInfo info;
    CHECK(info.type == ClipType::Unknown);
    info.type = ClipType::Video;
    info.fps_info = {30000, 1001};
    auto encoding = TranscodeSeek::encoding(u"-init_hw_device vaapi=vaapi0: -i -vf format=nv12,hwupload -c:v h264_vaapi -c:a aac -ab 256k %1.mp4;av"_s, info);
    CHECK(encoding.beforeInput == u"-init_hw_device vaapi=vaapi0: -noautorotate"_s);
    CHECK(encoding.parameters == u"-an -vf format=nv12,hwupload,fps=fps=30000/1001 -c:v h264_vaapi %1.mp4"_s);
    info.type = ClipType::AV;
    info.vCodec = u"yuv420p10le"_s;
    encoding = TranscodeSeek::encoding(u"-c:v h264_nvenc -c:a aac %1.mp4;av"_s, info);
    CHECK(encoding.beforeInput == u"-noautorotate"_s);
    CHECK(encoding.parameters == u"-c:v h264_nvenc -pix_fmt yuv420p -c:a aac -filter:v fps=fps=30000/1001 %1.mp4"_s);
    info.type = ClipType::Audio;
    CHECK(TranscodeSeek::encoding(u"-vn -codec:a aac %1.m4a;audio"_s, info).parameters == u"-vn -codec:a aac %1.m4a"_s);

    TranscodeChoice choice(false, true, false);
    info.url = u"voice.wav"_s;
    choice.addClip(u"1"_s, info, {}, u"File <b>voice.wav</b>"_s);
    choice.addClip(u"1"_s, info, {});
    CHECK(choice.clips().size() == 1);
    CHECK(choice.property("message").toString() == u"File voice.wav"_s);
    CHECK(choice.property("sources").toStringList().size() == 1);
    CHECK_FALSE(choice.result().has_value());
}
