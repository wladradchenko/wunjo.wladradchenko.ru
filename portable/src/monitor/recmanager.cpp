/*
    SPDX-FileCopyrightText: 2015 Jean-Baptiste Mardelle <jb@kdenlive.org>
    This file is part of Wunjo. See www.wunjo.online.

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "recmanager.h"
#include "dialogs/userprompt.h"
#include "core.h"
#include "wunjosettings.h"
#include "monitor.h"

#include "klocalizedstring.h"

#include <QGuiApplication>
#include "widgets/quickpanel.h"
#include <QQuickItem>
#include <QDir>
#include <QFile>
#include <QScreen>
#include <QStandardPaths>

RecManager::RecManager(Monitor *parent, QQuickItem *surface)
    : QObject(parent)
    , m_monitor(parent)
    , m_recToolbar(new QuickPanel(Core::sharedQmlEngine(), surface))
{
    m_playAction = new QAction(i18n("Preview"), this);
    m_playAction->setCheckable(true);

    m_recAction = new QAction(QIcon::fromTheme(QStringLiteral("media-record")), i18n("Screen Grab"), this);
    m_recAction->setCheckable(true);
    connect(m_recAction, &QAction::toggled, this, &RecManager::slotRecord);

    m_showLogAction = new QAction(i18n("Show log"), this);
    connect(m_showLogAction, &QAction::triggered, this, &RecManager::slotShowLog);

    m_switchRec = new QAction(i18n("Show Record Control"), this);
    m_switchRec->setCheckable(true);
    connect(m_switchRec, &QAction::toggled, m_monitor, &Monitor::slotSwitchRec);
    const QStringList devices = pCore->getAudioCaptureDevices();
    const int device = WunjoSettings::defaultcapture() == ScreenGrab ? ScreenGrab : Video4Linux;
    m_recToolbar->setInitialProperties({{"preview", QVariant::fromValue(m_playAction)}, {"switchAction", QVariant::fromValue(m_switchRec)},
                                       {"devices", devices}, {"audioIndex", qMax(0, int(devices.indexOf(WunjoSettings::defaultaudiocapture())))},
                                       {"device", device}, {"volume", WunjoSettings::audiocapturevolume()}});
    m_recToolbar->loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("MonitorRecording"));
    auto *root = m_recToolbar->rootObject();
    connect(root, SIGNAL(videoEdited(int)), this, SLOT(slotVideoDeviceChanged(int)));
    connect(root, SIGNAL(audioEdited(QString)), this, SLOT(slotAudioDeviceChanged(QString)));
    connect(root, SIGNAL(volumeEdited(int)), this, SLOT(slotSetVolume(int)));
    connect(root, SIGNAL(configure()), this, SLOT(showRecConfig()));
    root->setVisible(false);
    slotVideoDeviceChanged(device);
    connect(m_monitor, &Monitor::screenChanged, this, &RecManager::slotSetScreen);
}

RecManager::~RecManager() = default;

void RecManager::showRecConfig()
{
    Q_EMIT pCore->showConfigDialog(Wunjo::PageCapture, WunjoSettings::defaultcapture());
}

QQuickItem *RecManager::toolbar() const
{
    return m_recToolbar->rootObject();
}

QAction *RecManager::recAction() const
{
    return m_recAction;
}

void RecManager::stopCapture()
{
    if (m_captureProcess) {
        slotRecord(false);
    } else if (pCore->getMediaCaptureState() == 1 && (m_checkAudio || m_checkVideo)) {
        // QMediaRecorder::RecordingState value is 1
        pCore->stopMediaCapture(-1, m_checkAudio, m_checkVideo);
        m_monitor->slotOpenClip(nullptr);
    }
}

void RecManager::stop()
{
    if (m_captureProcess) {
        // Don't stop screen rec when hiding rec toolbar
    } else {
        stopCapture();
        m_switchRec->setChecked(false);
    }
    toolbar()->setVisible(false);
}

void RecManager::slotRecord(bool record)
{
    if (!record) {
        if (!m_captureProcess) {
            return;
        }
        m_captureProcess->write("q");
        if (!m_captureProcess->waitForFinished()) {
            m_captureProcess->terminate();
            QTimer::singleShot(1500, m_captureProcess, &QProcess::kill);
        }
        return;
    }
    if (m_captureProcess) {
        return;
    }
    m_recError.clear();

    QString extension = WunjoSettings::grab_extension();
    QDir captureFolder = QDir(pCore->getProjectCaptureFolderName());
    if (!extension.startsWith(QLatin1Char('.'))) {
        extension.prepend(QLatin1Char('.'));
    }

    if (!captureFolder.exists()) {
        // This returns false if it fails, but we'll just let the whole recording fail instead
        captureFolder.mkpath(".");
    }

    QFileInfo checkCaptureFolder(captureFolder.absolutePath());
    if (!checkCaptureFolder.isWritable()) {
        Q_EMIT warningMessage(i18n("The directory %1, could not be created.\nPlease "
                                   "make sure you have the required permissions.",
                                   captureFolder.absolutePath()));
        m_recAction->setChecked(false);
        return;
    }

#ifndef Q_OS_WIN
    const auto screens = QGuiApplication::screens();
    const auto display = qEnvironmentVariable("DISPLAY");
    if (display.isEmpty() || screens.isEmpty()) {
        m_recAction->setChecked(false);
        Q_EMIT warningMessage(i18n("No X11 display available for screen capture."));
        return;
    }
#endif
    m_captureProcess = new QProcess(this);
    connect(m_captureProcess, QOverload<int, QProcess::ExitStatus>::of(&QProcess::finished), this, &RecManager::slotProcessStatus);
    connect(m_captureProcess, &QProcess::readyReadStandardError, this, &RecManager::slotReadProcessInfo);

    const QString baseName = i18nc("capture as a prefix to the filename of a recorded audio/video file", "capture");
    QString path = captureFolder.absoluteFilePath(baseName + QStringLiteral("-0000") + extension);
    int i = 1;
    while (QFile::exists(path)) {
        QString num = QString::number(i).rightJustified(4, '0', false);
        path = captureFolder.absoluteFilePath(QString("%1-%2%3").arg(baseName).arg(num).arg(extension));
        ++i;
    }
    m_captureFile = QUrl::fromLocalFile(path);
    QStringList captureArgs;
#ifdef Q_OS_WIN
    captureArgs << QStringLiteral("-f") << QStringLiteral("gdigrab") << QStringLiteral("-framerate") << QString::number(WunjoSettings::grab_fps())
                << QStringLiteral("-i") << QStringLiteral("desktop");
    if (WunjoSettings::grab_parameters().contains(QLatin1String("alsa"))) {
        // Add audio device
        QString params = captureArgs.join(QLatin1Char(' '));
        params.append(QStringLiteral(" ") + WunjoSettings::grab_parameters().simplified());
        // Use Windows dshow for audio capture
        params.replace(QLatin1String("alsa"), QStringLiteral("dshow"));
        // Remove vorbis codec
        params.replace(QLatin1String("-acodec libvorbis"), QString());

        // Find first audio device
        QProcess tst;
        tst.setProcessChannelMode(QProcess::MergedChannels);
        tst.start(WunjoSettings::ffmpegpath(), {"-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"});
        tst.waitForStarted();
        tst.waitForFinished();
        QString dshowOutput = QString::fromUtf8(tst.readAllStandardOutput());
        if (dshowOutput.contains(QLatin1String("DirectShow audio devices"))) {
            dshowOutput = dshowOutput.section(QLatin1String("DirectShow audio devices"), 1);
            qDebug() << "GOT FILTERED DSOW1: " << dshowOutput;
            // dshowOutput = dshowOutput.section(QLatin1Char('"'), 3, 3);
            if (dshowOutput.contains(QLatin1Char('"'))) {
                dshowOutput = QStringLiteral("audio=\"%1\"").arg(dshowOutput.section(QLatin1Char('"'), 1, 1));
                qDebug().noquote() << "GOT FILTERED DSOW2: " << dshowOutput;
                // captureArgs << params.split(QLatin1Char(' '));
                // captureArgs.replace(captureArgs.indexOf(QLatin1String("default")), dshowOutput);
                params.replace(QLatin1String("default"), dshowOutput);
            }
        } else {
            qDebug() << WunjoSettings::ffmpegpath() << "=== GOT DSHOW DEVICES: " << dshowOutput;
            captureArgs << params.split(QLatin1Char(' '));
        }
        params.replace(QStringLiteral("\\\\"), QStringLiteral("\\"));
        params.replace(QStringLiteral("\\\""), QStringLiteral("\""));
        qDebug().noquote() << "== STARTING WIN CAPTURE: " << params << "\n___________";
        params.append(QStringLiteral(" ") + path);
        qDebug().noquote() << "== STARTING WIN CAPTURE: " << params << "\n___________";
        m_captureProcess->setNativeArguments(params);
        m_captureProcess->start(WunjoSettings::ffmpegpath(), {});
    } else {
        captureArgs << WunjoSettings::grab_parameters().simplified().split(QLatin1Char(' '), Qt::SkipEmptyParts);
        captureArgs << path;
        m_captureProcess->start(WunjoSettings::ffmpegpath(), captureArgs);
    }
#else
    captureArgs << QStringLiteral("-f") << QStringLiteral("x11grab");
    if (WunjoSettings::grab_follow_mouse()) {
        captureArgs << QStringLiteral("-follow_mouse") << QStringLiteral("centered");
    }
    if (!WunjoSettings::grab_hide_frame()) {
        captureArgs << QStringLiteral("-show_region") << QStringLiteral("1");
    }
    const QRect region = WunjoSettings::grab_capture_type() == 0
        ? screens.value(m_screenIndex, screens.first())->geometry()
        : QRect(WunjoSettings::grab_offsetx(), WunjoSettings::grab_offsety(), WunjoSettings::grab_width(), WunjoSettings::grab_height());
    captureArgs << QStringLiteral("-video_size") << QStringLiteral("%1x%2").arg(region.width()).arg(region.height());
    captureArgs << QStringLiteral("-draw_mouse") << QString::number(!WunjoSettings::grab_hide_mouse());
    captureArgs << QStringLiteral("-framerate") << QString::number(WunjoSettings::grab_fps());
    captureArgs << QStringLiteral("-i") << QStringLiteral("%1+%2,%3").arg(display).arg(region.x()).arg(region.y());
    if (!WunjoSettings::grab_parameters().simplified().isEmpty()) {
        captureArgs << WunjoSettings::grab_parameters().simplified().split(QLatin1Char(' '));
    }
    qDebug() << "== STARTING X11 CAPTURE: " << captureArgs << "\n___________";
    captureArgs << path;
    m_captureProcess->start(WunjoSettings::ffmpegpath(), captureArgs);
#endif

    if (!m_captureProcess->waitForStarted()) {
        m_captureProcess->deleteLater();
        m_captureProcess = nullptr;
        m_recAction->setChecked(false);
        Q_EMIT warningMessage(i18n("Failed to start the capture application:\n%1", WunjoSettings::ffmpegpath()));
    }
}

void RecManager::slotProcessStatus(int exitCode, QProcess::ExitStatus exitStatus)
{
    // finished() can run inside waitForFinished(). Release the process after that call returns.
    m_captureProcess->deleteLater();
    m_captureProcess = nullptr;
    m_recAction->setEnabled(true);
    m_recAction->setChecked(false);
    if (exitStatus == QProcess::CrashExit || (exitCode != 0 && exitCode != 255) || !QFileInfo(m_captureFile.toLocalFile()).size()) {
        Q_EMIT warningMessage(i18n("Capture crashed, please check your parameters"), -1, QList<QAction *>() << m_showLogAction);
    } else {
        Q_EMIT addClipToProject(m_captureFile);
    }
}

void RecManager::slotReadProcessInfo()
{
    QString data = m_captureProcess->readAllStandardError().simplified();
    m_recError.append(data + QLatin1Char('\n'));
}

void RecManager::slotAudioDeviceChanged(const QString &device)
{
    WunjoSettings::setDefaultaudiocapture(device);
}

void RecManager::slotSetVolume(int volume)
{
    WunjoSettings::setAudiocapturevolume(volume);
}

void RecManager::slotVideoDeviceChanged(int index)
{
    WunjoSettings::setDefaultcapture(index);
    m_playAction->setEnabled(index == Video4Linux);
}

void RecManager::slotSetScreen(int screenIndex)
{
    m_screenIndex = screenIndex;
}

void RecManager::slotShowLog()
{
    Prompt::information(nullptr, m_recError);
}
