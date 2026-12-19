/*
    SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "wizard.h"
#include "effects/effectsrepository.hpp"
#include "wunjosettings.h"
#include "monitor/monitor.h"
#include "monitor/videowidget.h"
#include "encodingprofilesmanager.h"

#include "core.h"
#include <config-wunjo.h>

#include <framework/mlt_version.h>
#include <mlt++/Mlt.h>

#include <KLocalizedString>
#include <KProcess>

#include "wunjo_debug.h"
#include <QFile>
#include <QMimeDatabase>
#include <QMimeType>
#include <QStandardPaths>
#include <QTemporaryFile>
#include <QXmlStreamWriter>

#include "project/dialogs/projectdialog.h"
#include <QCoreApplication>
#include <QDesktopServices>
#include <QDir>

using namespace Qt::StringLiterals;

Wizard::Wizard(bool firstRun)
    : m_firstRun(firstRun)
{
    if (WunjoSettings::meltpath().isEmpty()) {
        m_errors = i18n("Your MLT installation cannot be found. Install MLT and restart Wunjo.");
    } else {
        checkMltComponents();
    }
    slotCheckPrograms(m_infos, m_warnings, m_errors);
    if (firstRun) {
        testHwEncoders();
    } else {
        const auto converted = EffectsRepository::get()->fixDeprecatedEffects();
        m_initial.insert(u"converted"_s, converted.first);
        m_initial.insert(u"failed"_s, converted.second);
    }
    m_initial.insert(u"title"_s, i18n("Welcome to Wunjo %1", QString(WUNJO_VERSION)));
    m_initial.insert(u"version"_s, i18n("Using MLT %1", mlt_version_get_string()));
    m_initial.insert(u"firstRun"_s, firstRun);
    m_initial.insert(u"warnings"_s, m_warnings);
    m_initial.insert(u"errors"_s, m_errors);
    m_initial.insert(u"info"_s, m_infos);
    m_initial.insert(u"hardware"_s, hardware());
    if (m_errors.isEmpty() && (!firstRun || !m_warnings.isEmpty())) {
        const QStringList gpu = pCore->getMonitor(Wunjo::ClipMonitor)->getGPUInfo();
        m_initial.insert(u"gpu"_s, gpu.value(1));
    }
}

bool Wizard::run(QWindow *owner)
{
    if (!m_firstRun || !m_errors.isEmpty() || !m_warnings.isEmpty()) {
        ProjectDialog::exec(Core::sharedQmlEngine(), owner, u"SetupWizardWindow"_s, this);
        if (!result() || !m_errors.isEmpty()) {
            return false;
        }
    }
    adjustSettings();
    return true;
}

QVariantMap Wizard::hardware()
{
    const QString codecs = WunjoSettings::supportedHWCodecs().join(QLatin1Char(' '));
    QVariantList options;
    auto add = [&](const QString &key, const QString &name, const QString &decoder) {
        options.append(QVariantMap{{u"title"_s, name}, {u"decoder"_s, decoder}, {u"detected"_s, codecs.contains(key)}});
    };
#ifndef Q_OS_MAC
    add(u"_vaapi"_s, i18n("VAAPI hardware acceleration"), u"vaapi"_s);
    add(u"_nvenc"_s, i18n("NVIDIA hardware acceleration"), u"nvdec"_s);
#else
    add(u"_videotoolbox"_s, i18n("Video Toolbox hardware acceleration"), u"videotoolbox"_s);
#endif
#ifdef Q_OS_WIN
    add(u"_amf"_s, i18n("AMF hardware acceleration"), u"d3d11va"_s);
    add(u"_qsv"_s, i18n("QSV hardware acceleration"), u"d3d11va"_s);
#endif
    return {{u"options"_s, options}, {u"decoder"_s, WunjoSettings::hwDecoding()}, {u"codec"_s, getHWCodecFriendlyName()}};
}

QString Wizard::setDecoding(bool enabled, const QStringList &selected)
{
    QString decoder;
    if (enabled) {
        const QStringList priority{u"nvdec"_s, u"vaapi"_s, u"videotoolbox"_s, u"d3d11va"_s};
        for (const auto &candidate : priority) {
            if (selected.contains(candidate)) {
                decoder = candidate;
                break;
            }
        }
    }
    if (decoder != WunjoSettings::hwDecoding()) {
        WunjoSettings::setHwDecoding(decoder);
        Q_EMIT pCore->updateHwDecoding();
    }
    return decoder;
}

QVariantMap Wizard::checkHardware(bool decoding)
{
    testHwEncoders();
    if (decoding) {
        QStringList selected;
        const auto options = hardware().value(u"options"_s).toList();
        for (const auto &option : options) {
            const auto item = option.toMap();
            if (item.value(u"detected"_s).toBool()) {
                selected << item.value(u"decoder"_s).toString();
            }
        }
        setDecoding(true, selected);
    }
    return hardware();
}

void Wizard::openManual()
{
    QDesktopServices::openUrl(QUrl(u"https://docs.wunjo.online/make/troubleshooting/installation_troubleshooting.html"_s));
}

void Wizard::checkMltComponents()
{
    if (!pCore->getMltRepository()) {
        m_errors.append(i18n("<li>Cannot start MLT backend, check your installation</li>"));
    } else {
        int mltVersion = QT_VERSION_CHECK(MLT_MIN_MAJOR_VERSION, MLT_MIN_MINOR_VERSION, MLT_MIN_PATCH_VERSION);
        int runningVersion = mlt_version_get_int();
        if (runningVersion < mltVersion) {
            m_errors.append(i18n("<li>Unsupported MLT version<br/>Please <b>upgrade</b> to %1.%2.%3</li>", MLT_MIN_MAJOR_VERSION, MLT_MIN_MINOR_VERSION,
                                 MLT_MIN_PATCH_VERSION));
        }
        // Retrieve the list of available transitions.
        Mlt::Properties *producers = pCore->getMltRepository()->producers();
        QStringList producersItemList;
        producersItemList.reserve(producers->count());
        for (int i = 0; i < producers->count(); ++i) {
            producersItemList << producers->get_name(i);
        }
        delete producers;

        // Check that we have the frei0r effects installed
        Mlt::Properties *filters = pCore->getMltRepository()->filters();
        bool hasFrei0r = false;
        for (int i = 0; i < filters->count(); ++i) {
            QString filterName = filters->get_name(i);
            if (filterName.startsWith(QStringLiteral("frei0r."))) {
                hasFrei0r = true;
                break;
            }
        }
        if (!hasFrei0r) {
            // Frei0r effects not found
            qDebug() << "Missing Frei0r module";
            m_warnings.append(
                i18n("<li>Missing package: <b>Frei0r</b> effects (frei0r-plugins)<br/>provides many effects and transitions. Install recommended</li>"));
        }

        // Check that we have the avfilter effects installed
        bool hasAvfilter = false;
        for (int i = 0; i < filters->count(); ++i) {
            QString filterName = filters->get_name(i);
            if (filterName.startsWith(QStringLiteral("avfilter."))) {
                hasAvfilter = true;
                break;
            }
        }
        if (!hasAvfilter) {
            // AVFilter effects not found
            qDebug() << "Missing AVFilter module";
            m_warnings.append(i18n("<li>Missing package: <b>AVFilter</b><br/>provides many effects. Install recommended</li>"));
        } else {
            // Check that we have the avfilter.subtitles effects installed
            bool hasSubtitle = false;
            for (int i = 0; i < filters->count(); ++i) {
                QString filterName = filters->get_name(i);
                if (filterName == QStringLiteral("avfilter.subtitles")) {
                    hasSubtitle = true;
                    break;
                }
            }
            if (!hasSubtitle) {
                // avfilter.subtitles effect not found
                qDebug() << "Missing avfilter.subtitles module";
                m_warnings.append(i18n("<li>Missing filter: <b>avfilter.subtitles</b><br/>required for subtitle feature. Install recommended</li>"));
            }
        }
        delete filters;

#if (!(defined(Q_OS_WIN) || defined(Q_OS_MAC)))
        // Check that we have the breeze icon theme installed
        const QStringList iconPaths = QIcon::themeSearchPaths();
        bool hasBreeze = false;
        for (const QString &path : iconPaths) {
            QDir dir(path);
            if (dir.exists(QStringLiteral("breeze"))) {
                hasBreeze = true;
                break;
            }
        }
        if (!hasBreeze) {
            // Breeze icons not found
            qDebug() << "Missing Breeze icons";
            m_warnings.append(
                i18n("<li>Missing package: <b>Breeze</b> icons (breeze-icon-theme)<br/>provides many icons used in Wunjo. Install recommended</li>"));
        }
#endif

        Mlt::Properties *consumers = pCore->getMltRepository()->consumers();
        QStringList consumersItemList;
        consumersItemList.reserve(consumers->count());
        for (int i = 0; i < consumers->count(); ++i) {
            consumersItemList << consumers->get_name(i);
        }
        delete consumers;
        WunjoSettings::setConsumerslist(consumersItemList);
        if (consumersItemList.contains(QStringLiteral("sdl2_audio"))) {
            // MLT >= 6.6.0 and SDL2 module
            WunjoSettings::setSdlAudioBackend(QStringLiteral("sdl2_audio"));
            WunjoSettings::setAudiobackend(QStringLiteral("sdl2_audio"));
#if defined(Q_OS_WIN)
            // Use wasapi by default on Windows
            WunjoSettings::setAudiodrivername(QStringLiteral("wasapi"));
#endif
        } else if (consumersItemList.contains(QStringLiteral("sdl_audio"))) {
            // MLT < 6.6.0
            WunjoSettings::setSdlAudioBackend(QStringLiteral("sdl_audio"));
            WunjoSettings::setAudiobackend(QStringLiteral("sdl_audio"));
        } else if (consumersItemList.contains(QStringLiteral("rtaudio"))) {
            WunjoSettings::setSdlAudioBackend(QStringLiteral("sdl2_audio"));
            WunjoSettings::setAudiobackend(QStringLiteral("rtaudio"));
        } else {
            // SDL module
            m_errors.append(i18n("<li>Missing MLT module: <b>sdl</b> or <b>rtaudio</b><br/>required for audio output</li>"));
        }

        Mlt::Consumer *consumer = nullptr;
        Mlt::Profile p;
        // XML module
        if (consumersItemList.contains(QStringLiteral("xml"))) {
            consumer = new Mlt::Consumer(p, "xml");
        }
        if (consumer == nullptr || !consumer->is_valid()) {
            qDebug() << "Missing XML MLT module";
            m_errors.append(i18n("<li>Missing MLT module: <b>xml</b> <br/>required for audio/video</li>"));
        } else {
            delete consumer;
        }
        // AVformat module
        consumer = nullptr;
        if (consumersItemList.contains(QStringLiteral("avformat"))) {
            consumer = new Mlt::Consumer(p, "avformat");
        }
        if (consumer == nullptr || !consumer->is_valid()) {
            qDebug() << "Missing AVFORMAT MLT module";
            m_warnings.append(i18n("<li>Missing MLT module: <b>avformat</b> (FFmpeg)<br/>required for audio/video</li>"));
        } else {
            delete consumer;
        }

        // Image module
        if (!producersItemList.contains(QStringLiteral("qimage")) && !producersItemList.contains(QStringLiteral("pixbuf"))) {
            qDebug() << "Missing image MLT module";
            m_warnings.append(i18n("<li>Missing MLT module: <b>qimage</b> or <b>pixbuf</b><br/>required for images and titles</li>"));
        }

        // Titler module
        if (!producersItemList.contains(QStringLiteral("kdenlivetitle"))) {
            qDebug() << "Missing TITLER MLT module";
            m_warnings.append(i18n("<li>Missing MLT module: <b>kdenlivetitle</b><br/>required to create titles</li>"));
        }
        // Animation module
        if (!producersItemList.contains(QStringLiteral("glaxnimate"))) {
            qDebug() << "Missing Glaxnimate MLT module";
            m_warnings.append(i18n("<li>Missing MLT module: <b>glaxnimate</b><br/>required to load Lottie animations</li>"));
        }
    }
}

// Static
const QString Wizard::fixWunjoRenderPath()
{
    QString wunjorenderpath;
    QString errorMessage;
    // Find path for Wunjo renderer
#ifdef Q_OS_WIN
    wunjorenderpath = QCoreApplication::applicationDirPath() + QStringLiteral("/wunjo_render.exe");
#else
    wunjorenderpath = QCoreApplication::applicationDirPath() + QStringLiteral("/wunjo_render");
#endif
    if (!QFile::exists(wunjorenderpath)) {
        const QStringList mltpath({QFileInfo(WunjoSettings::meltpath()).canonicalPath(), qApp->applicationDirPath()});
        wunjorenderpath = QStandardPaths::findExecutable(QStringLiteral("wunjo_render"), mltpath);
        if (wunjorenderpath.isEmpty()) {
            wunjorenderpath = QStandardPaths::findExecutable(QStringLiteral("wunjo_render"));
        }
        if (wunjorenderpath.isEmpty()) {
            errorMessage = i18n("<li>Missing app: <b>wunjo_render</b><br/>needed for rendering.</li>");
        }
    }

    if (!wunjorenderpath.isEmpty()) {
        WunjoSettings::setWunjorendererpath(wunjorenderpath);
    }
    return errorMessage;
}

void Wizard::slotCheckPrograms(QString &infos, QString &warnings, QString &errors)
{
    // Check first in same folder as melt exec
    const QStringList mltpath({QFileInfo(WunjoSettings::meltpath()).canonicalPath(), qApp->applicationDirPath()});
    QString exepath;
    if (WunjoSettings::ffmpegpath().isEmpty() || !QFileInfo::exists(WunjoSettings::ffmpegpath())) {
        exepath = QStandardPaths::findExecutable(QStringLiteral("ffmpeg%1").arg(FFMPEG_SUFFIX), mltpath);
        if (exepath.isEmpty()) {
            exepath = QStandardPaths::findExecutable(QStringLiteral("ffmpeg%1").arg(FFMPEG_SUFFIX));
        }
        qDebug() << "Found FFMpeg binary: " << exepath;
        if (exepath.isEmpty()) {
            // Check for libav version
            exepath = QStandardPaths::findExecutable(QStringLiteral("avconv"));
            if (exepath.isEmpty()) {
                warnings.append(i18n("<li>Missing app: <b>ffmpeg</b><br/>required for proxy clips and transcoding</li>"));
            }
        }
    }
    QString playpath;
    if (WunjoSettings::ffplaypath().isEmpty() || !QFileInfo::exists(WunjoSettings::ffplaypath())) {
        playpath = QStandardPaths::findExecutable(QStringLiteral("ffplay%1").arg(FFMPEG_SUFFIX), mltpath);
        if (playpath.isEmpty()) {
            playpath = QStandardPaths::findExecutable(QStringLiteral("ffplay%1").arg(FFMPEG_SUFFIX));
        }
        if (playpath.isEmpty()) {
            // Check for libav version
            playpath = QStandardPaths::findExecutable(QStringLiteral("avplay"));
            if (playpath.isEmpty()) {
                infos.append(i18n("<li>Missing app: <b>ffplay</b><br/>recommended for some preview jobs</li>"));
            }
        }
    }
    QString probepath;
    if (WunjoSettings::ffprobepath().isEmpty() || !QFileInfo::exists(WunjoSettings::ffprobepath())) {
        probepath = QStandardPaths::findExecutable(QStringLiteral("ffprobe%1").arg(FFMPEG_SUFFIX), mltpath);
        if (probepath.isEmpty()) {
            probepath = QStandardPaths::findExecutable(QStringLiteral("ffprobe%1").arg(FFMPEG_SUFFIX));
        }
        if (probepath.isEmpty()) {
            // Check for libav version
            probepath = QStandardPaths::findExecutable(QStringLiteral("avprobe"));
            if (probepath.isEmpty()) {
                infos.append(i18n("<li>Missing app: <b>ffprobe</b><br/>recommended for extra clip analysis</li>"));
            }
        }
    }
    if (WunjoSettings::wunjorendererpath().isEmpty() || !QFileInfo::exists(WunjoSettings::wunjorendererpath())) {
        const QString renderError = fixWunjoRenderPath();
        if (!renderError.isEmpty()) {
            errors.append(renderError);
        }
    }

    if (!exepath.isEmpty()) {
        WunjoSettings::setFfmpegpath(exepath);
    }
    if (!playpath.isEmpty()) {
        WunjoSettings::setFfplaypath(playpath);
    }
    if (!probepath.isEmpty()) {
        WunjoSettings::setFfprobepath(probepath);
    }

    // set up some default applications
    QString program;
    if (WunjoSettings::defaultimageapp().isEmpty()) {
        QString imageBinary = QStandardPaths::findExecutable(QStringLiteral("gimp"));
#ifdef Q_OS_WIN
        if (imageBinary.isEmpty()) {
            imageBinary = QStandardPaths::findExecutable(QStringLiteral("gimp"), {"C:/Program Files/Gimp", "C:/Program Files (x86)/Gimp"});
        }
#endif
        if (imageBinary.isEmpty()) {
            imageBinary = QStandardPaths::findExecutable(QStringLiteral("krita"));
        }
#ifdef Q_OS_WIN
        if (imageBinary.isEmpty()) {
            imageBinary = QStandardPaths::findExecutable(QStringLiteral("krita"), {"C:/Program Files/Krita", "C:/Program Files (x86)/Krita"});
        }
#endif
        if (!imageBinary.isEmpty()) {
            WunjoSettings::setDefaultimageapp(imageBinary);
        }
    }
    if (WunjoSettings::defaultaudioapp().isEmpty()) {
        QString audioBinary = QStandardPaths::findExecutable(QStringLiteral("audacity"));
#ifdef Q_OS_WIN
        if (audioBinary.isEmpty()) {
            audioBinary = QStandardPaths::findExecutable(QStringLiteral("audacity"), {"C:/Program Files/Audacity", "C:/Program Files (x86)/Audacity"});
        }
#endif
        if (audioBinary.isEmpty()) {
            audioBinary = QStandardPaths::findExecutable(QStringLiteral("traverso"));
        }
        if (!audioBinary.isEmpty()) {
            WunjoSettings::setDefaultaudioapp(audioBinary);
        }
    }
    if (WunjoSettings::glaxnimatePath().isEmpty()) {
        QString animBinary = QStandardPaths::findExecutable(QStringLiteral("glaxnimate"));
#ifdef Q_OS_WIN
        if (animBinary.isEmpty()) {
            animBinary = QStandardPaths::findExecutable(QStringLiteral("glaxnimate"), {"C:/Program Files/Glaxnimate", "C:/Program Files (x86)/Glaxnimate"});
        }
#endif
        if (!animBinary.isEmpty()) {
            WunjoSettings::setGlaxnimatePath(animBinary);
        }
    }
}

void Wizard::installExtraMimes(const QString &baseName, const QStringList &globs)
{
    QMimeDatabase db;
    QString mimefile = baseName;
    mimefile.replace('/', '-');
    QMimeType mime = db.mimeTypeForName(baseName);
    QStringList missingGlobs;

    for (const QString &glob : globs) {
        QMimeType type = db.mimeTypeForFile(glob, QMimeDatabase::MatchExtension);
        QString mimeName = type.name();
        if (!mimeName.contains(QStringLiteral("audio")) && !mimeName.contains(QStringLiteral("video"))) {
            missingGlobs << glob;
        }
    }
    if (missingGlobs.isEmpty()) {
        return;
    }
    if (!mime.isValid() || mime.isDefault()) {
        qCDebug(WUNJO_LOG) << "MIME type " << baseName << " not found";
    } else {
        QStringList extensions = mime.globPatterns();
        QString comment = mime.comment();
        for (const QString &glob : std::as_const(missingGlobs)) {
            if (!extensions.contains(glob)) {
                extensions << glob;
            }
        }
        QDir mimeDir(QStandardPaths::writableLocation(QStandardPaths::GenericDataLocation) + QStringLiteral("/mime/packages/"));
        if (!mimeDir.exists()) {
            mimeDir.mkpath(QStringLiteral("."));
        }
        QString packageFileName = mimeDir.absoluteFilePath(mimefile + QStringLiteral(".xml"));
        QFile packageFile(packageFileName);
        if (!packageFile.open(QIODevice::WriteOnly)) {
            qCCritical(WUNJO_LOG) << "Couldn't open" << packageFileName << "for writing";
            return;
        }
        QXmlStreamWriter writer(&packageFile);
        writer.setAutoFormatting(true);
        writer.writeStartDocument();

        const QString nsUri = QStringLiteral("http://www.freedesktop.org/standards/shared-mime-info");
        writer.writeDefaultNamespace(nsUri);
        writer.writeStartElement(QStringLiteral("mime-info"));
        writer.writeStartElement(nsUri, QStringLiteral("mime-type"));
        writer.writeAttribute(QStringLiteral("type"), baseName);

        if (!comment.isEmpty()) {
            writer.writeStartElement(nsUri, QStringLiteral("comment"));
            writer.writeCharacters(comment);
            writer.writeEndElement(); // comment
        }

        for (const QString &pattern : std::as_const(extensions)) {
            writer.writeStartElement(nsUri, QStringLiteral("glob"));
            writer.writeAttribute(QStringLiteral("pattern"), pattern);
            writer.writeEndElement(); // glob
        }

        writer.writeEndElement(); // mime-info
        writer.writeEndElement(); // mime-type
        writer.writeEndDocument();
    }
}

void Wizard::runUpdateMimeDatabase()
{
    const QString localPackageDir = QStandardPaths::writableLocation(QStandardPaths::GenericDataLocation) + QStringLiteral("/mime/");
    // Q_ASSERT(!localPackageDir.isEmpty());
    KProcess proc;
    proc << QStringLiteral("update-mime-database");
    proc << localPackageDir;
    const int exitCode = proc.execute();
    if (exitCode != 0) {
        qCWarning(WUNJO_LOG) << proc.program() << "exited with error code" << exitCode;
    }
}

void Wizard::adjustSettings()
{
    QStringList globs;

    globs << QStringLiteral("*.mts") << QStringLiteral("*.m2t") << QStringLiteral("*.mod") << QStringLiteral("*.ts") << QStringLiteral("*.m2ts")
          << QStringLiteral("*.m2v");
    installExtraMimes(QStringLiteral("video/mpeg"), globs);
    globs.clear();
    globs << QStringLiteral("*.dv");
    installExtraMimes(QStringLiteral("video/dv"), globs);
    runUpdateMimeDatabase();
}

bool Wizard::checkHwEncoder(const QString &name, const QStringList &args, const QTemporaryFile &file)
{
    QProcess hwEncoders;
    qDebug() << "Checking" << name << "with FFmpeg args: " << args;
    hwEncoders.start(WunjoSettings::ffmpegpath(), args);
    if (hwEncoders.waitForFinished(5000)) {
        if (hwEncoders.exitStatus() == QProcess::CrashExit) {
            qDebug() << "->" << name << "NOT supported";
            qDebug() << hwEncoders.readAll();
        } else {
            if (file.exists() && file.size() > 0) {
                qDebug() << "->" << name << "SUPPORTED";
                // success
                return true;
            } else {
                qDebug() << "->" << name << "FAILED";
                //  support not enabled
                qDebug() << hwEncoders.errorString();
                qDebug() << hwEncoders.readAll();
            }
        }
    }
    return false;
}

void Wizard::testHwEncoders()
{
    // Quick setup can be opened before the first-run program checks.
    QString ffmpeg = WunjoSettings::ffmpegpath();
    if (!QFileInfo::exists(ffmpeg)) {
        ffmpeg = QStandardPaths::findExecutable(QStringLiteral("ffmpeg%1").arg(FFMPEG_SUFFIX), {qApp->applicationDirPath()});
        if (ffmpeg.isEmpty()) {
            ffmpeg = QStandardPaths::findExecutable(QStringLiteral("ffmpeg%1").arg(FFMPEG_SUFFIX));
        }
        if (ffmpeg.isEmpty()) {
            return;
        }
    }
    QProcess hwEncoders;
    QStringList workingCodecs;
    const auto possibleCodecs = EncodingProfilesManager::hardwareCodecs();
    for (const auto &codec : possibleCodecs) {
        QStringList args;
        args << "-hide_banner"
             << "-f"
             << "lavfi"
             << "-i"
             << "color=s=640x360"
             << "-frames"
             << "1"
             << "-an";
        if (codec.endsWith("_vaapi"))
            args << "-init_hw_device"
                 << "vaapi=vaapi0:"
                 << "-filter_hw_device"
                 << "vaapi0"
                 << "-vf"
                 << "format=nv12,hwupload";
        else if (codec == "hevc_qsv")
            args << "-load_plugin"
                 << "hevc_hw";
        args << "-c:v" << codec << "-f"
             << "rawvideo"
             << "pipe:";
        QProcess proc;
        proc.setStandardOutputFile(QProcess::nullDevice());
        proc.setReadChannel(QProcess::StandardError);
        proc.start(ffmpeg, args, QIODevice::ReadOnly);
        bool started = proc.waitForStarted(2000);
        bool finished = false;
        QCoreApplication::processEvents();
        if (started) {
            finished = proc.waitForFinished(5000);
            QCoreApplication::processEvents();
        }
        if (started && finished && proc.exitStatus() == QProcess::NormalExit && !proc.exitCode()) {
            workingCodecs << codec;
        }
    }
    WunjoSettings::setSupportedHWCodecs(workingCodecs);
    qDebug() << "==========\nFOUND SUPPORTED CODECS: " << WunjoSettings::supportedHWCodecs();

    // Testing NVIDIA SCALER
    QStringList args3{"-hide_banner", "-filters"};
    qDebug() << "// FFMPEG ARGS: " << args3;
    hwEncoders.start(ffmpeg, args3);
    bool nvScalingSupported = false;
    if (hwEncoders.waitForFinished(5000)) {
        QByteArray output = hwEncoders.readAll();
        hwEncoders.close();
        if (output.contains(QByteArray("scale_npp"))) {
            qDebug() << "/// ++ SCALE_NPP YES SUPPORTED ::::::";
            nvScalingSupported = true;
        } else {
            qDebug() << "/// ++ SCALE_NPP NOT SUPPORTED";
        }
    }
    WunjoSettings::setNvScalingEnabled(nvScalingSupported);
}

const QString Wizard::getHWCodecFriendlyName()
{
    const QString hwCodecs = WunjoSettings::supportedHWCodecs().join(QLatin1Char(' '));
    if (hwCodecs.contains(QLatin1String("_nvenc"))) {
        return QStringLiteral("NVIDIA");
    } else if (hwCodecs.contains(QLatin1String("_vaapi"))) {
        return QStringLiteral("VAAPI");
    } else if (hwCodecs.contains(QLatin1String("_amf"))) {
        return QStringLiteral("AMD AMF");
    } else if (hwCodecs.contains(QLatin1String("_qsv"))) {
        return QStringLiteral("Intel QuickSync");
    } else if (hwCodecs.contains(QLatin1String("_videotoolbox"))) {
        return QStringLiteral("VideoToolBox");
    }
    return QString();
}
