// SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "transcodesession.h"
#include "jobs/clipjoboutput.h"
#include "wunjosettings.h"

#include <KConfigGroup>
#include <KLocalizedString>
#include <QDir>
#include <QRegularExpression>
#include <QStandardPaths>

using namespace Qt::StringLiterals;

namespace {
QStringList meltArguments(const QString &source, const QString &output, const QStringList &options)
{
    QStringList args{u"-loglevel"_s, u"error"_s, source, u"-consumer"_s, u"avformat:"_s + output};
    for (qsizetype i = 0; i < options.size(); ++i) {
        QString key = options.at(i);
        if (!key.startsWith(u'-') || key == u"-i") {
            continue;
        }
        key.remove(0, 1);
        QString value = u"1"_s;
        const QString next = options.value(i + 1);
        if (!next.isEmpty() && (!next.startsWith(u'-') || (next.size() > 1 && next.at(1).isDigit()))) {
            value = next;
            ++i;
        }
        if (key == u"aspect") {
            value.replace(u':', u'/');
            value.prepend(u'@');
        }
        args << key + u'=' + value;
    }
    return args;
}

double seconds(const QString &time)
{
    const auto fields = time.split(u':');
    double result = 0;
    for (const QString &field : fields) {
        result = result * 60 + field.toDouble();
    }
    return result;
}
}

TranscodeSession::TranscodeSession(const QStringList &files, const QString &params, const QString &description, bool automatic, const QStringList &postParams)
    : m_files(files)
    , m_postParams(postParams)
{
    m_addToProject = WunjoSettings::add_new_clip();
    connect(this, &TranscodeSession::addToProjectChanged, this, [this]() { WunjoSettings::setAdd_new_clip(m_addToProject); });
    QVariantList profiles;
    if (params.isEmpty()) {
        KConfig config(u"transcodingrc"_s, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
        const auto entries = config.group("Transcoding").entryMap();
        for (auto it = entries.cbegin(); it != entries.cend(); ++it) {
            profiles.append(QVariantMap{{u"name"_s, it.key()}, {u"params"_s, it.value().section(u';', 0, 0).simplified()},
                                        {u"description"_s, it.value().section(u';', 1, 1)}});
        }
    }
    m_initial = {{u"files"_s, files}, {u"profiles"_s, profiles}, {u"params"_s, params.simplified()}, {u"description"_s, description},
                 {u"automatic"_s, automatic}, {u"folder"_s, QFileInfo(files.value(0)).absolutePath()}};
    m_process.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_process, &QProcess::readyReadStandardOutput, this, &TranscodeSession::readProgress);
    connect(&m_process, &QProcess::finished, this, &TranscodeSession::finished);
    connect(&m_process, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) {
            fail(m_process.errorString());
        }
    });
}

TranscodeSession::~TranscodeSession()
{
    abort();
}

QString TranscodeSession::suggestedPath(const QString &input, const QString &params) const
{
    return params.section(u' ', -1).replace(u"%1"_s, input);
}

void TranscodeSession::start(const QString &source, const QString &destination, const QString &params)
{
    if (m_busy || m_files.isEmpty()) {
        return;
    }
    if (m_files.size() == 1) {
        m_files[0] = source;
    }
    m_arguments = QProcess::splitCommand(params);
    if (m_arguments.isEmpty() || !m_arguments.last().startsWith(u"%1")) {
        fail(i18n("Missing output filename in the transcoding profile."));
        return;
    }
    m_destination = destination;
    m_current = -1;
    m_busy = true;
    next();
}

void TranscodeSession::next()
{
    ++m_current;
    m_failed = false;
    m_message.clear();
    m_log.clear();
    m_progress = 0;
    m_duration = 0;
    const auto &source = m_files.at(m_current);
    m_output = m_files.size() == 1 ? m_destination : QDir(m_destination).filePath(suggestedPath(QFileInfo(source).fileName(), m_arguments.constLast()));
    const QFileInfo output(m_output);
    if (!QFileInfo(source).isFile() || m_output.isEmpty() || !output.dir().exists() || output.isDir()) {
        fail(i18n("Check the source file and destination folder."));
        return;
    }
    if (output.exists()) {
        for (const auto &file : std::as_const(m_files)) {
            if (QFileInfo(file).canonicalFilePath() == output.canonicalFilePath()) {
                fail(i18n("Source and destination file can't be the same"));
                return;
            }
        }
        m_waiting = true;
        Q_EMIT changed();
        Q_EMIT confirmOverwrite(m_output);
        return;
    }
    launch(false);
}

void TranscodeSession::overwrite(bool confirmed)
{
    if (!m_waiting) {
        return;
    }
    m_waiting = false;
    if (confirmed) {
        launch(true);
    } else {
        m_busy = false;
        Q_EMIT changed();
        if (m_initial.value(u"automatic"_s).toBool()) {
            Q_EMIT converted(QUrl::fromLocalFile(m_files.at(m_current)), {});
            Q_EMIT completed();
        }
    }
}

void TranscodeSession::launch(bool overwrite)
{
    const QString source = m_files.at(m_current);
    auto options = m_arguments;
    options.removeLast();
    const bool project = source.endsWith(u".mlt") || source.endsWith(u".wmproj");
    const QString program = project ? WunjoSettings::meltpath() : WunjoSettings::ffmpegpath();
    if (program.isEmpty()) {
        fail(project ? i18n("MLT renderer not found.") : i18n("FFmpeg not found, please set path in Wunjo's settings Environment"));
        return;
    }
    m_pendingOutput = std::make_unique<ClipJobOutput>(m_output, overwrite);
    const QString path = m_pendingOutput->path();
    if (path.isEmpty()) {
        fail(i18n("Cannot write to file %1.", m_output));
        return;
    }
    if (project) {
        options = meltArguments(source, path, options);
    } else {
        const auto input = options.indexOf(u"-i"_s);
        if (input < 0) {
            options.prepend(u"-i"_s);
        }
        options.insert(input < 0 ? 1 : input + 1, source);
        const auto filter = options.indexOf(u"-vf"_s);
        if (filter >= 0 && filter + 1 < options.size() && m_postParams.size() >= 2) {
            options[filter + 1] = m_postParams.at(1);
        }
        options.prepend(u"-n"_s);
        options << path;
    }
    Q_EMIT changed();
    m_process.start(program, options);
}

void TranscodeSession::readProgress()
{
    static const QRegularExpression duration(uR"(Duration:\s*([\d:.]+))"_s);
    static const QRegularExpression position(uR"(time=\s*([\d:.]+))"_s);
    const QString chunk = QString::fromLocal8Bit(m_process.readAll());
    m_log.append(chunk);
    if (m_duration == 0) {
        m_duration = seconds(duration.match(m_log).captured(1));
    }
    if (m_duration > 0) {
        auto matches = position.globalMatch(chunk);
        while (matches.hasNext()) {
            m_progress = qBound(0, int(100 * seconds(matches.next().captured(1)) / m_duration), 99);
        }
    }
    if (m_log.size() > 65536) {
        m_log.remove(0, m_log.size() - 65536);
    }
    Q_EMIT changed();
}

void TranscodeSession::fail(const QString &message)
{
    m_pendingOutput.reset();
    m_failed = true;
    m_busy = false;
    m_message = message;
    Q_EMIT changed();
}

void TranscodeSession::finished(int code, QProcess::ExitStatus status)
{
    if (!m_busy) {
        return;
    }
    if (code || status != QProcess::NormalExit) {
        fail(i18n("Transcoding failed"));
        return;
    }
    if (!m_pendingOutput->commit()) {
        fail(i18n("Cannot write to file %1.", m_output));
        return;
    }
    m_pendingOutput.reset();
    if (m_addToProject || m_initial.value(u"automatic"_s).toBool()) {
        Q_EMIT converted(QUrl::fromLocalFile(m_files.at(m_current)), QUrl::fromLocalFile(m_output));
    }
    if (m_current + 1 < m_files.size()) {
        next();
        return;
    }
    m_progress = 100;
    m_busy = false;
    m_message = i18n("Transcoding finished.");
    Q_EMIT changed();
    Q_EMIT completed();
}

void TranscodeSession::abort()
{
    m_busy = false;
    m_waiting = false;
    if (m_process.state() != QProcess::NotRunning) {
        m_process.kill();
        m_process.waitForFinished();
    }
    m_pendingOutput.reset();
}
