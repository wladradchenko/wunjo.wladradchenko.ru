/*
    SPDX-FileCopyrightText: 2022 Gary Wang <wzc782970009@gmail.com>

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "exportguidesdialog.h"

#include "bin/model/markerlistmodel.hpp"
#include "core.h"
#include "doc/wunjodoc.h"
#include "profiles/profilemodel.hpp"
#include "project/projectmanager.h"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <QClipboard>
#include <QFileInfo>
#include <QGuiApplication>
#include <QRegularExpression>
#include <QSaveFile>

namespace {
const QString defaultFormat = QStringLiteral("{{timecode}} {{comment}}");

QString chapterTimeStringFromMs(double timeMs)
{
    int totalSec = qAbs(timeMs / 1000);
    bool negative = timeMs < 0 && totalSec > 0; // since our minimal unit is second.
    int hour = totalSec / 3600;
    int min = totalSec % 3600 / 60;
    int sec = totalSec % 3600 % 60;
    if (hour == 0) {
        return QString::asprintf("%s%d:%02d", negative ? "-" : "", min, sec);
    } else {
        return QString::asprintf("%s%d:%02d:%02d", negative ? "-" : "", hour, min, sec);
    }
}

QString renderChapter(const QString &format, const QHash<QString, QString> &values)
{
    static const QRegularExpression placeholder(QStringLiteral(R"(\{\{([a-z]+)\}\})"));
    QString line;
    qsizetype offset = 0;
    auto matches = placeholder.globalMatch(format);
    while (matches.hasNext()) {
        const auto match = matches.next();
        const auto value = values.constFind(match.captured(1));
        if (value != values.cend()) {
            line += QStringView(format).sliced(offset, match.capturedStart() - offset);
            line += *value;
            offset = match.capturedEnd();
        }
    }
    return line + QStringView(format).sliced(offset);
}

QString escapeChapterTitle(const QString &title)
{
    QString escaped;
    escaped.reserve(title.size());
    for (const QChar character : title) {
        if (character == QLatin1Char('\r')) {
            continue;
        }
        if (character == QLatin1Char('\\') || character == QLatin1Char('=') || character == QLatin1Char(';')
            || character == QLatin1Char('#') || character == QLatin1Char('\n')) {
            escaped += QLatin1Char('\\');
        }
        escaped += character;
    }
    return escaped;
}

} // namespace

ExportGuidesDialog::ExportGuidesDialog(const MarkerListModel *model, GenTime duration, QWidget *parent)
    : MarkerDialogBase(parent)
    , m_model(model)
    , m_projectDuration(duration)
{
}

void ExportGuidesDialog::exec()
{
    QMap<QString, QString> infoMenu;
    infoMenu.insert(QStringLiteral("{{category}}"), i18n("Category name"));
    infoMenu.insert(QStringLiteral("{{index}}"), i18n("Marker number"));
    infoMenu.insert(QStringLiteral("{{realtimecode}}"), i18n("Marker position in HH:MM:SS:FF"));
    infoMenu.insert(QStringLiteral("{{timecode}}"), i18n("Marker position in (HH:)MM.SS"));
    infoMenu.insert(QStringLiteral("{{nexttimecode}}"), i18n("Next marker position in (HH:)MM.SS"));
    infoMenu.insert(QStringLiteral("{{frame}}"), i18n("Marker position in frames"));
    infoMenu.insert(QStringLiteral("{{nextframe}}"), i18n("Next marker position in frames"));
    infoMenu.insert(QStringLiteral("{{comment}}"), i18n("Marker comment"));
    infoMenu.insert(QStringLiteral("{{duration}}"), i18n("Marker duration in frames"));
    infoMenu.insert(QStringLiteral("{{durationtimecode}}"), i18n("Marker duration in timecode"));
    infoMenu.insert(QStringLiteral("{{endtimecode}}"), i18n("Marker end position in timecode"));
    infoMenu.insert(QStringLiteral("{{endframe}}"), i18n("Marker end position in frames"));
    infoMenu.insert(QStringLiteral("{{hasrange}}"), i18n("Whether marker has range (true/false)"));
    QVariantList placeholders;
    for (auto it = infoMenu.cbegin(); it != infoMenu.cend(); ++it) {
        placeholders.append(QVariantMap{{QStringLiteral("token"), it.key()}, {QStringLiteral("description"), it.value()}});
    }
    const QString value = WunjoSettings::exportGuidesFormat();
    openWindow(QStringLiteral("MarkerExport"), {
        {QStringLiteral("categories"), categories(m_model)},
        {QStringLiteral("format"), value.isEmpty() ? defaultFormat : value},
        {QStringLiteral("defaultFormat"), defaultFormat},
        {QStringLiteral("placeholders"), placeholders},
        {QStringLiteral("startFolder"), QUrl::fromLocalFile(pCore->projectManager()->current()->projectDataFolder())},
    });
}

void ExportGuidesDialog::rememberFormat(const QString &format) const
{
    WunjoSettings::setExportGuidesFormat(format);
}

void ExportGuidesDialog::copy(const QString &text) const
{
    QGuiApplication::clipboard()->setText(text);
}

QVariantMap ExportGuidesDialog::save(const QUrl &url, int type, const QString &text) const
{
    static const QStringList extensions{QStringLiteral(".txt"), QStringLiteral(".ffmetadata"), QStringLiteral(".json")};
    QString path = url.toLocalFile();
    if (path.isEmpty()) {
        return {};
    }
    if (QFileInfo(path).suffix().isEmpty()) {
        path.append(extensions.value(type, QStringLiteral(".txt")));
    }
    const QByteArray bytes = text.toUtf8();
    QSaveFile file(path);
    const bool saved = file.open(QIODevice::WriteOnly | QIODevice::Text) && file.write(bytes) == bytes.size() && file.commit();
    return {{QStringLiteral("saved"), saved},
            {QStringLiteral("message"), saved ? i18n("Markers saved to %1", QFileInfo(path).fileName())
                                              : i18n("Cannot write to file %1", QFileInfo(path).fileName())}};
}

QVariantMap ExportGuidesDialog::generate(int category, int type, const QString &format, int offsetFrames) const
{
    if (type == 2) {
        return {{QStringLiteral("text"), m_model->toJson({category})}, {QStringLiteral("help"), false}};
    }
    const GenTime offset(offsetFrames, pCore->getCurrentFps());
    if (type == 1) {
        return {{QStringLiteral("text"), ffmpegChapters(category, offset)}, {QStringLiteral("help"), false}};
    }

    QStringList chapterTexts;
    QList<CommentedTime> markers(m_model->getAllMarkers(category));
    const bool usesChapterFormat = format == defaultFormat;
    bool showChapterHelp = false;

    const int markerCount = markers.length();
    const double currentFps = pCore->getCurrentFps();
    const auto timecode = pCore->timecode();
    chapterTexts.reserve(markerCount);
    for (int i = 0; i < markerCount; ++i) {
        const CommentedTime &currentMarker = markers.at(i);
        const GenTime currentTime = currentMarker.time() + offset;
        const GenTime nextTime = (i + 1 < markerCount ? markers.at(i + 1).time() : m_projectDuration) + offset;
        const GenTime endTime = currentMarker.endTime() + offset;
        const GenTime duration = currentMarker.duration();
        if (usesChapterFormat && ((i == 0 && !qFuzzyIsNull(currentTime.seconds())) || nextTime.seconds() - currentTime.seconds() < 10)) {
            showChapterHelp = true;
        }

        chapterTexts.append(renderChapter(format, {
            {QStringLiteral("index"), QString::number(i + 1)},
            {QStringLiteral("realtimecode"), timecode.getDisplayTimecode(currentTime, false)},
            {QStringLiteral("timecode"), chapterTimeStringFromMs(currentTime.ms())},
            {QStringLiteral("nexttimecode"), chapterTimeStringFromMs(nextTime.ms())},
            {QStringLiteral("frame"), QString::number(currentTime.frames(currentFps))},
            {QStringLiteral("nextframe"), QString::number(nextTime.frames(currentFps))},
            {QStringLiteral("comment"), currentMarker.comment()},
            {QStringLiteral("category"), pCore->markerTypes.value(currentMarker.markerType()).displayName},
            {QStringLiteral("duration"), QString::number(duration.frames(currentFps))},
            {QStringLiteral("durationtimecode"), timecode.getDisplayTimecode(duration, false)},
            {QStringLiteral("endtimecode"), timecode.getDisplayTimecode(endTime, false)},
            {QStringLiteral("endframe"), QString::number(endTime.frames(currentFps))},
            {QStringLiteral("hasrange"), currentMarker.hasRange() ? QStringLiteral("true") : QStringLiteral("false")},
        }));
    }

    return {{QStringLiteral("text"), chapterTexts.join(QLatin1Char('\n'))},
            {QStringLiteral("help"), usesChapterFormat && (showChapterHelp || markerCount < 3)}};
}

QString ExportGuidesDialog::ffmpegChapters(int category, const GenTime &offset) const
{
    QString result = QStringLiteral(";FFMETADATA1\n\n");
    int frame_rate_num = pCore->getCurrentProfile()->frame_rate_num();
    int frame_rate_den = pCore->getCurrentProfile()->frame_rate_den();
    const double currentFps = pCore->getCurrentFps();
    const QString frameRate = QStringLiteral("[CHAPTER]\nTIMEBASE=%1/%2\n").arg(frame_rate_den).arg(frame_rate_num);
    QList<CommentedTime> markers(m_model->getAllMarkers(category));
    const int markerCount = markers.length();
    for (int i = 0; i < markers.length(); i++) {
        const CommentedTime &currentMarker = markers.at(i);
        GenTime currentTime = currentMarker.time() + offset;
        GenTime endTime;

        if (currentMarker.hasRange()) {
            endTime = currentMarker.endTime() + offset;
        } else {
            const GenTime &nextGenTime = markerCount - 1 == i ? m_projectDuration : markers.at(i + 1).time();
            endTime = nextGenTime + offset;
        }

        const qint64 firstFrame = qRound64(currentTime.seconds() * currentFps);
        // An empty or trimmed timeline can end before its last marker.
        const qint64 endFrame = qMax(firstFrame + 1, qRound64(endTime.seconds() * currentFps));
        result.append(frameRate);
        result.append(QStringLiteral("START=%1\n").arg(firstFrame));
        result.append(QStringLiteral("END=%1\n").arg(endFrame));
        result.append(QStringLiteral("title=%1\n\n").arg(escapeChapterTitle(currentMarker.comment())));
    }
    return result;
}
