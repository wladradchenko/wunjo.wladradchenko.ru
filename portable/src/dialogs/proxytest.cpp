// SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "proxytest.h"

#include "encodingprofilesmanager.h"
#include "wunjosettings.h"

#include <KIO/Global>
#include <KLocalizedString>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <utility>

using namespace Qt::StringLiterals;

namespace
{
QStringList profileArguments(const QString &params, const QString &source, const QString &output)
{
    QStringList arguments{u"-hide_banner"_s, u"-nostdin"_s, u"-y"_s, u"-v"_s, u"error"_s};
    auto options = QProcess::splitCommand(params);
    if (options.removeAll(u"-noautorotate"_s)) {
        arguments << u"-noautorotate"_s;
    }
    if (!options.contains(u"-i"_s)) {
        arguments << u"-i"_s << source;
    }
    for (const auto &option : std::as_const(options)) {
        arguments << option;
        if (option == u"-i") {
            arguments << source;
        }
    }
    arguments << output;
    return arguments;
}

QString durationText(qint64 milliseconds)
{
    return u"%1:%2:%3"_s.arg(milliseconds / 60000, 2, 10, u'0').arg(milliseconds / 1000 % 60, 2, 10, u'0').arg(milliseconds % 1000, 3, 10, u'0');
}
}

ProxyTest::ProxyTest(int width, QObject *parent)
    : QObject(parent)
    , m_width(width)
{
    m_process.setStandardOutputFile(QProcess::nullDevice());
    connect(&m_process, &QProcess::started, this, [this] {
        m_timer.start();
        if (m_stage == Stage::Stopping) {
            m_process.kill();
        }
    });
    connect(&m_process, &QProcess::finished, this, &ProxyTest::processFinished);
    connect(&m_process, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
        // FailedToStart is the only startup failure without a finished signal.
        if (error == QProcess::FailedToStart) {
            finish(i18n("Cannot start FFmpeg. Check the path in Settings.") + u' ' + m_process.errorString(), true);
        }
    });
}

ProxyTest::~ProxyTest()
{
    m_process.disconnect(this);
    if (m_process.state() != QProcess::NotRunning) {
        m_process.kill();
        m_process.waitForFinished();
    }
}

bool ProxyTest::running() const
{
    return m_stage != Stage::Idle;
}

void ProxyTest::start()
{
    if (running()) {
        return;
    }
    m_results.clear();
    m_failed = 0;
    m_pending = EncodingProfilesManager::profiles(EncodingProfilesManager::ProxyClips);
    m_pending.remove(QString());
    m_total = m_pending.size();
    if (m_pending.isEmpty()) {
        finish(i18n("No proxy profiles found."), true);
        return;
    }
    m_directory = std::make_unique<QTemporaryDir>();
    if (!m_directory->isValid()) {
        finish(i18n("Cannot create temporary files"), true);
        return;
    }
    m_stage = Stage::Source;
    m_warning = false;
    m_message = i18n("Generating a 60-second test video…");
    Q_EMIT changed();
    m_process.start(WunjoSettings::ffmpegpath(),
                    {u"-nostdin"_s, u"-v"_s, u"error"_s, u"-f"_s, u"lavfi"_s, u"-i"_s, u"testsrc=duration=60:size=1920x1080:rate=25"_s,
                     u"-c:v"_s, u"libx264"_s, u"-pix_fmt"_s, u"yuv420p"_s, m_directory->filePath(u"source.mov"_s)});
}

void ProxyTest::startNextProfile()
{
    if (m_stage == Stage::Stopping) {
        finish(i18n("Test canceled."));
        return;
    }
    if (m_pending.isEmpty()) {
        if (m_failed) {
            finish(i18n("Test completed. Successful profiles: %1. Failed: %2.", m_total - m_failed, m_failed), true);
        } else {
            finish(i18n("Test completed."));
        }
        return;
    }
    m_stage = Stage::Profile;
    const auto entry = m_pending.cbegin();
    m_name = entry.key();
    m_params = entry.value().section(u';', 0, 0);
    const QString extension = entry.value().section(u';', 1, 1).trimmed();
    m_pending.erase(entry);

    m_params.replace(u"%width"_s, QString::number(m_width));
    m_params.replace(u"%frameSize"_s, u"%1x%2"_s.arg(m_width).arg(m_width * 1080LL / 1920));
    m_params.replace(u"%nvcodec"_s, u"h264_cuvid"_s);
    static const QRegularExpression validSuffix(u"^[a-zA-Z0-9_-]+$"_s);
    if (m_params.trimmed().isEmpty() || !validSuffix.match(extension).hasMatch()) {
        recordResult(0, i18n("Invalid encoding parameters or file extension."));
        return;
    }
    m_output = m_directory->filePath(u"proxy-%1.%2"_s.arg(m_results.size()).arg(extension));
    m_message = i18n("Processing %1", m_name);
    Q_EMIT changed();
    m_process.start(WunjoSettings::ffmpegpath(), profileArguments(m_params, m_directory->filePath(u"source.mov"_s), m_output));
}

void ProxyTest::processFinished(int code, QProcess::ExitStatus status)
{
    const auto details = QString::fromLocal8Bit(m_process.readAllStandardError().right(4096)).trimmed();
    if (m_stage == Stage::Stopping) {
        finish(i18n("Test canceled."));
        return;
    }
    const bool success = status == QProcess::NormalExit && code == 0;
    if (m_stage == Stage::Source) {
        if (!success || QFileInfo(m_directory->filePath(u"source.mov"_s)).size() == 0) {
            finish(i18n("Could not generate the test video.") + u' ' + details.left(240), true);
            return;
        }
        startNextProfile();
        return;
    }
    const auto size = QFileInfo(m_output).size();
    if (success && size > 0) {
        recordResult(size, {});
    } else {
        recordResult(0, details.isEmpty() ? i18n("FFmpeg did not produce a valid proxy file.") : details);
    }
    QFile::remove(m_output);
}

void ProxyTest::recordResult(qint64 bytes, const QString &error)
{
    if (!error.isEmpty()) {
        ++m_failed;
    }
    const qint64 elapsed = error.isEmpty() ? m_timer.elapsed() : 0;
    m_results.append(QVariantMap{{u"name"_s, m_name}, {u"params"_s, m_params}, {u"error"_s, error},
                                 {u"milliseconds"_s, elapsed}, {u"duration"_s, durationText(elapsed)},
                                 {u"bytes"_s, bytes}, {u"size"_s, KIO::convertSize(bytes)}});
    QMetaObject::invokeMethod(this, &ProxyTest::startNextProfile, Qt::QueuedConnection);
}

void ProxyTest::cancel()
{
    if (!running()) {
        return;
    }
    m_stage = Stage::Stopping;
    m_process.kill();
}

void ProxyTest::finish(const QString &message, bool warning)
{
    m_stage = Stage::Idle;
    m_directory.reset();
    m_message = message;
    m_warning = warning;
    Q_EMIT changed();
}
