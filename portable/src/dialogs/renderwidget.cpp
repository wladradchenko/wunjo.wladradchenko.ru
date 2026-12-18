/*
    SPDX-FileCopyrightText: 2008 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-FileCopyrightText: 2022 Julius Künzel <julius.kuenzel@kde.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "renderwidget.h"
#include "bin/bin.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "dialogs/localresources.h"
#include "dialogs/wizard.h"
#include "mainwindow.h"
#include "monitor/monitor.h"
#include "profiles/profilemodel.hpp"
#include "renderpresets/renderpresetrepository.hpp"
#include "wunjosettings.h"
#include "xml/xml.hpp"

#include <KConfigGroup>
#include <KIO/Global>
#include <KLocalizedString>
#include <KMemoryInfo>
#include <KNotification>
#include <KSharedConfig>
#include <KWindowConfig>
#include <QQmlComponent>
#include <QQmlEngine>
#include <QQuickWindow>
#include <QProcess>
#include <QScreen>
#include <QStorageInfo>
#include <QThread>
#include <cmath>

namespace {
const QStringList interpolation = {"nearest", "bilinear", "bicubic", "hyper"};
const QStringList deinterlacing = {"onefield", "linearblend", "yadif-nospatial", "yadif", "bwdif"};
const QStringList overlays = {"", "#timecode#", "#smtpe_ndf#", "#frame#"};
const QStringList aspectRatios = {"", "horizontal", "vertical", "square"};

int dimension(int n)
{
    return qBound(2, n + n % 2, 10000);
}

int bitrate(const QStringList &choices, int fallback, double fraction)
{
    QSet<int> rates{fallback};
    for (const auto &choice : choices) {
        rates.insert(choice.toInt());
    }
    auto sorted = rates.values();
    std::sort(sorted.begin(), sorted.end());
    return sorted.at(qRound((sorted.size() - 1) * fraction));
}

int quality(const QStringList &choices, double fraction)
{
    const int low = choices.constLast().toInt();
    return low + int((choices.constFirst().toInt() - low) * fraction);
}

void applyQuality(RenderPresetParams &params, const RenderPresetModel &preset, bool custom, double fraction)
{
    int videoRate = preset.defaultVBitrate().toInt();
    int audioRate = preset.defaultABitrate().toInt();
    QString videoQuality = preset.defaultVQuality();
    QString audioQuality = preset.defaultAQuality();
    if (custom) {
        videoRate = bitrate(preset.videoBitrates(), videoRate, fraction);
        audioRate = bitrate(preset.audioBitrates(), audioRate, fraction);
        videoQuality = QString::number(quality(preset.videoQualities(), fraction));
        audioQuality = QString::number(quality(preset.audioQualities(), fraction));
    }
    params.replacePlaceholder("%quality", videoQuality);
    params.replacePlaceholder("%audioquality", audioQuality);
    params.replacePlaceholder("%bitrate+'k'", QString::number(videoRate) + 'k');
    params.replacePlaceholder("%bitrate", QString::number(videoRate));
    params.replacePlaceholder("%audiobitrate+'k'", QString::number(audioRate) + 'k');
    params.replacePlaceholder("%audiobitrate", QString::number(audioRate));
    params.replacePlaceholder("%cvbr", QString::number(qRound64(preset.defaultVBitrate().toDouble() * 1000 * (custom ? fraction : 1))));
}

bool safeOutput(const QFileInfo &target)
{
    if (target.isSymLink() || target.isDir()) {
        return false;
    }
    if (!target.exists()) {
        return true;
    }
    return target != QFileInfo(pCore->currentDoc()->url().toLocalFile()) && pCore->projectItemModel()->getClipByUrl(target).isEmpty();
}

QString scriptTarget(const QString &path)
{
    QDomDocument doc;
    if (!Xml::docContentFromFile(doc, path, false)) {
        return {};
    }
    const QString target = doc.documentElement().firstChildElement("consumer").attribute("target");
    return target.startsWith("file:") ? QUrl(target).toLocalFile() : target;
}

void setStream(RenderPresetParams &params, const QString &flag, const QString &off, bool enabled)
{
    if (params.contains(off)) {
        return;
    }
    if (enabled) {
        params.remove(flag);
    } else {
        params.insert(flag, "1");
        params.insert(off, "1");
    }
}
}

RenderWidget::RenderWidget(bool enableProxy, QObject *parent)
    : QObject(parent)
    , m_queue(this)
    , m_editor(this)
    , m_filter(this)
{
    const KConfigGroup config(KSharedConfig::openConfig(), "RenderWidget");
    const bool parallelAllowed = QT_POINTER_SIZE > 4 && !WunjoSettings::gpu_accel();
    m_values = {{"options", config.readEntry("showoptions", false)}, {"addToBin", config.readEntry("addtobin", false)},
                {"profile", QString()}, {"output", QString()}, {"mode", 0}, {"multi", false}, {"category", -1}, {"start", 0}, {"end", 0},
                {"video", true}, {"audio", true}, {"fullColor", false}, {"preview", false}, {"proxyAvailable", enableProxy}, {"proxy", false},
                {"interpolation", qMax(0, int(interpolation.indexOf(WunjoSettings::renderInterp())))},
                {"deinterlacer", qMax(0, int(deinterlacing.indexOf(WunjoSettings::renderDeinterlacer())))},
                {"overlay", 0}, {"aspect", 0}, {"rescale", false}, {"stems", false}, {"customQuality", false}, {"quality", 75},
                {"qualityMax", 100}, {"speed", 0}, {"maxThreads", qMax(1, QThread::idealThreadCount())},
                {"threads", WunjoSettings::encodethreads()}, {"processingThreads", WunjoSettings::processingthreads()},
                {"parallelAllowed", parallelAllowed}, {"parallel", parallelAllowed && WunjoSettings::parallelrender()},
                {"twoPass", false}, {"metadata", false}, {"subtitles", false}, {"openFolder", false}, {"play", false},
                {"keepLogs", WunjoSettings::keepRenderLogFiles()}, {"shutdown", false}};
    m_spaceTimer.setSingleShot(true);
    m_spaceTimer.setInterval(400);
    connect(&m_spaceTimer, &QTimer::timeout, this, &RenderWidget::checkDriveSpace);
    connect(&m_memoryTimer, &QTimer::timeout, this, &RenderWidget::checkMemory);
    connect(&m_editor, &RenderPresetEditor::saved, this, &RenderWidget::parseProfiles);
    connect(&m_queue, &RenderQueue::abortProcess, this, &RenderWidget::abortProcess);
    connect(&m_queue, &RenderQueue::select, this, [this](int row) {
        m_selectedJob = row;
        Q_EMIT showTab(1, row);
    });
    connect(&m_queue, &RenderQueue::statusChanged, this, [this]() {
        const bool busy = isRendering();
        pCore->window()->mPowerInterface.setPreventSleep(busy);
        if (busy && !m_memoryTimer.isActive()) {
            m_memoryTimer.start(10000);
        } else if (!busy) {
            checkMemory();
        }
    });
    connect(&m_queue, &RenderQueue::drained, this, [this]() {
        if (m_values.value("shutdown").toBool()) {
            Q_EMIT shutdown();
        }
    });
    const QFileInfo renderer(WunjoSettings::wunjorendererpath());
    if (!renderer.isExecutable() || renderer.absolutePath() != QCoreApplication::applicationDirPath()) {
        WunjoSettings::setWunjorendererpath({});
        Wizard::fixWunjoRenderPath();
    }
    updateMetadataToolTip();
    parseProfiles(WunjoSettings::renderProfile());
}

RenderWidget::~RenderWidget()
{
    saveConfig();
    delete m_window;
}

void RenderWidget::show(QWindow *owner)
{
    if (!m_window) {
        QQmlComponent component(Core::sharedQmlEngine());
        component.loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("RenderWindow"));
        auto *object = component.createWithInitialProperties({{"backend", QVariant::fromValue(this)}});
        m_window = qobject_cast<QQuickWindow *>(object);
        if (!m_window) {
            qWarning().noquote() << component.errorString();
            delete object;
            return;
        }
        m_window->setTransientParent(owner);
        m_window->setScreen(owner->screen());
        const auto area = owner->screen()->availableGeometry();
        KWindowConfig::restoreWindowSize(m_window, KSharedConfig::openConfig()->group("RenderDialogSize"));
        m_window->resize(m_window->size().boundedTo(area.size()));
        const auto center = owner->frameGeometry().center();
        m_window->setPosition(qBound(area.left(), center.x() - m_window->width() / 2, qMax(area.left(), area.right() + 1 - m_window->width())),
                              qBound(area.top(), center.y() - m_window->height() / 2, qMax(area.top(), area.bottom() + 1 - m_window->height())));
    }
    m_window->showNormal();
    m_window->raise();
    m_window->requestActivate();
    checkDriveSpace();
    Q_EMIT focusPreset();
}

void RenderWidget::saveConfig()
{
    if (!m_window) {
        return;
    }
    auto config = KSharedConfig::openConfig();
    KConfigGroup settings(config, "RenderWidget");
    settings.writeEntry("showoptions", m_values.value("options").toBool());
    settings.writeEntry("addtobin", m_values.value("addToBin").toBool());
    auto size = config->group("RenderDialogSize");
    KWindowConfig::saveWindowSize(m_window, size);
    config->sync();
}

void RenderWidget::slotAbortCurrentJob()
{
    m_queue.abort(m_selectedJob);
}

void RenderWidget::parseProfiles(const QString &preferred)
{
    m_filter.setSourceModel(nullptr);
    m_tree = RenderPresetTreeModel::construct(this);
    m_filter.setSourceModel(m_tree.get());
    const auto &repo = RenderPresetRepository::get();
    selectPreset(repo->presetExists(preferred) ? preferred : QStringLiteral("MP4-H264/AAC"));
    Q_EMIT focusPreset();
}

void RenderWidget::managePresets()
{
    LocalResources::open(ResourceKind::RenderPresets, this, [this] {
        RenderPresetRepository::get()->refresh(true);
        parseProfiles(m_values.value("profile").toString());
    });
}

void RenderWidget::deletePreset()
{
    QString error;
    if (RenderPresetRepository::get()->deletePreset(m_values.value("profile").toString(), error)) {
        parseProfiles(WunjoSettings::renderProfile());
    } else {
        Q_EMIT warning(error);
    }
}

void RenderWidget::filterPresets(const QString &text)
{
    m_filter.slotSetSearchString(text);
}

QModelIndex RenderWidget::currentPreset() const
{
    return m_filter.mapFromSource(m_tree->findPreset(m_values.value("profile").toString()));
}

void RenderWidget::selectPreset(const QString &name)
{
    auto &v = m_values;
    const auto &repo = RenderPresetRepository::get();
    if (!repo->presetExists(name)) {
        v["profile"] = QString();
        v["parameters"] = QString();
        v["canRender"] = false;
        v["editable"] = false;
        v["presetWarning"] = i18n("No matching preset");
        m_params.clear();
        updateInfo();
        return;
    }
    v["profile"] = name;
    WunjoSettings::setRenderProfile(name);
    const auto &preset = repo->getPreset(name);
    v["editable"] = preset->editable();
    v["extension"] = preset->extension();
    v["presetWarning"] = preset->error().isEmpty() ? preset->warning() : preset->error();
    if (preset->extension().isEmpty()) {
        v["presetWarning"] = i18n("Invalid preset");
    }
    v["speedMax"] = preset->speeds().size() - 1;
    v["speed"] = qBound(0, preset->defaultSpeedIndex(), qMax(0, v["speedMax"].toInt()));
    const bool passes = preset->hasParam("passes");
    const QString codec = preset->hasParam("vcodec") ? preset->getParam("vcodec") : preset->getParam("c:v");
    v["twoPassAllowed"] = !preset->hasParam("crf") && (passes || codec.contains("x26") || codec.contains("vpx"));
    v["twoPass"] = v["twoPassAllowed"].toBool() && preset->getParam("passes") == "2";
    v["threadsAllowed"] = !preset->hasParam("threads");
    v["canEmbed"] = preset->extension() == "mkv" || preset->extension() == "matroska";
    v["videoAvailable"] = !preset->hasParam("video_off");
    v["audioAvailable"] = !preset->hasParam("audio_off");
    v["video"] = v["videoAvailable"].toBool() && preset->getParam("vn") != "1";
    bool audio = v["audioAvailable"].toBool() && preset->getParam("an") != "1";
    if (audio && !preset->getParam("properties").isEmpty()) {
        Mlt::Properties props;
        props.set("mlt_type", "consumer");
        props.set("mlt_service", "avformat");
        props.preset(preset->getParam("properties").toUtf8().constData());
        audio = props.get_int("an") != 1;
    }
    v["audio"] = audio;
    const auto range = [](const QStringList &choices) { return qAbs(choices.first().toInt() - choices.last().toInt()); };
    const int qualityMax = qBound(1, qMax(range(preset->videoQualities()), range(preset->audioQualities())), 100);
    v["quality"] = qRound(double(v["quality"].toInt()) * qualityMax / v["qualityMax"].toInt());
    v["qualityMax"] = qualityMax;
    setOutputFile(v["output"].toString());
    refreshParams();
}

void RenderWidget::refreshParams()
{
    auto &v = m_values;
    const auto &repo = RenderPresetRepository::get();
    if (!repo->presetExists(v["profile"].toString())) {
        updateInfo();
        return;
    }
    const auto &preset = repo->getPreset(v["profile"].toString());
    const bool audio = v["audio"].toBool();
    const bool video = v["video"].toBool();
    v["canRescale"] = video && !preset->hasFixedSize();
    m_params = preset->params();
    if (!m_params.contains("channels")) {
        m_params.insert("channels", QString::number(pCore->audioChannels()));
    }
    if (WunjoSettings::gpu_accel()) {
        m_params.insert("glsl.", "1");
    }
    m_params.refreshX265Params();
    const QSize size = pCore->getCurrentFrameSize();
    if (v["canRescale"].toBool() && v["rescale"].toBool()) {
        const double scale = size.width() > size.height() ? v["width"].toDouble() / size.width() : v["height"].toDouble() / size.height();
        m_params.insert("scale", QString::number(scale));
        m_params.remove("width");
        m_params.remove("height");
        m_params.remove("s");
    } else if (v["preview"].toBool() && pCore->getMonitorProfile().height() != size.height()) {
        m_params.insert("scale", QString::number(double(pCore->getMonitorProfile().height()) / size.height()));
    }
    if (v["fullColor"].toBool()) {
        m_params.insert("color_range", "pc");
    }
    setStream(m_params, "an", "audio_off", audio);
    setStream(m_params, "vn", "video_off", video);
    m_params.insert("real_time", QString::number(v["parallel"].toBool() ? -v["processingThreads"].toInt() : -1));
    const QString speed = preset->speeds().value(v["speed"].toInt());
    v["speedTip"] = speed;
    if (!speed.isEmpty()) {
        m_params.insertFromString(speed, false);
    }
    if (!m_params.contains("threads")) {
        const int threads = v["threads"].toInt();
        m_params.insert("threads", QString::number(m_params.isX265() ? qMin(16, threads) : threads));
    }
    if (v["metadata"].toBool()) {
        m_params.insert(pCore->currentDoc()->metadata());
    }
    if (pCore->currentTimelineOffset() > 0) {
        m_params.insert("meta.attr.TIMECODE.markup", pCore->timecode().getDisplayTimecodeFromFrames(pCore->currentTimelineOffset(), false));
    }
    const auto raw = m_params.toString();
    v["qualityAllowed"] = raw.contains("%quality") || raw.contains("%audioquality") || raw.contains("%bitrate") || raw.contains("%audiobitrate");
    applyQuality(m_params, *preset, v["customQuality"].toBool(), v["quality"].toDouble() / v["qualityMax"].toInt());
    const auto &project = pCore->getCurrentProfile();
    QString standard = std::fmod(project->fps(), 30.01) > 27 ? "ntsc" : "pal";
    if (double(project->display_aspect_num()) / project->display_aspect_den() > 1.5) {
        standard += "_wide";
    }
    m_params.replacePlaceholder("%dv_standard", standard);
    m_params.replacePlaceholder("%dar", QStringLiteral("@%1/%2").arg(project->display_aspect_num()).arg(project->display_aspect_den()));
    if (v["twoPassAllowed"].toBool()) {
        if (video && v["twoPass"].toBool()) {
            m_params.insert("pass", "2");
        } else {
            m_params.remove("pass");
        }
    }
    v["parameters"] = m_params.toString();
    v["canRender"] = (audio || video) && preset->error().isEmpty() && !preset->extension().isEmpty() && !v["output"].toString().isEmpty();
    updateInfo();
}

void RenderWidget::setValue(const QString &key, const QVariant &value)
{
    auto &v = m_values;
    if (key == "output") {
        setOutputFile(value.toString());
    } else if (key == "width" || key == "height") {
        const auto size = pCore->getCurrentFrameSize();
        const int n = dimension(value.toInt());
        v["width"] = key == "width" ? n : dimension(qRound(double(n) * size.width() / size.height()));
        v["height"] = key == "height" ? n : dimension(qRound(double(n) * size.height() / size.width()));
        WunjoSettings::setDefaultrescalewidth(v["width"].toInt());
        WunjoSettings::setDefaultrescaleheight(v["height"].toInt());
    } else {
        if (!v.contains(key) || v.value(key) == value) {
            return;
        }
        v[key] = value;
    }
    if (key == "mode" || key == "start" || key == "end") {
        if (key == "end") {
            v["start"] = qMin(v["start"].toInt(), value.toInt());
        } else {
            v["end"] = qMax(v["start"].toInt(), v["end"].toInt());
        }
        showRenderDuration();
        return;
    }
    if (key == "interpolation") {
        WunjoSettings::setRenderInterp(interpolation.value(value.toInt()));
    } else if (key == "deinterlacer") {
        WunjoSettings::setRenderDeinterlacer(deinterlacing.value(value.toInt()));
    } else if (key == "threads") {
        WunjoSettings::setEncodethreads(value.toInt());
    } else if (key == "processingThreads") {
        WunjoSettings::setProcessingthreads(value.toInt());
    } else if (key == "parallel") {
        WunjoSettings::setParallelrender(value.toBool());
    } else if (key == "keepLogs") {
        WunjoSettings::setKeepRenderLogFiles(value.toBool());
    }
    refreshParams();
}

void RenderWidget::setOutputFile(const QString &path)
{
    QString local = path.trimmed();
    if (local.startsWith(QStringLiteral("file:"))) {
        local = QUrl(local).toLocalFile();
    }
    const QDir folder(pCore->currentDoc()->projectRenderFolder());
    if (local.isEmpty() || local.endsWith(QLatin1Char('/'))) {
        QString name = pCore->currentDoc()->url().fileName();
        local += name.isEmpty() ? i18n("untitled") : name;
    }
    const QFileInfo file(folder, local);
    QString name = file.fileName();
    const auto extension = m_values.value("extension").toString();
    if (!extension.isEmpty()) {
        const int dot = name.lastIndexOf(QLatin1Char('.'));
        if (dot > 0) {
            name.truncate(dot);
        }
        name += QLatin1Char('.') + extension;
    }
    const auto output = file.absoluteDir().filePath(name);
    m_values["output"] = output;
    m_values["outputUrl"] = QUrl::fromLocalFile(output);
    m_spaceTimer.start();
}

void RenderWidget::setRenderProfile(const QMap<QString, QString> &props)
{
    auto &v = m_values;
    const auto profile = props.value("renderprofile", WunjoSettings::renderProfile());
    if (RenderPresetRepository::get()->presetExists(profile)) {
        selectPreset(profile);
    }
    const auto file = props.value("renderurl");
    setOutputFile(!file.isEmpty() && QDir::isRelativePath(file) ? QDir(pCore->currentDoc()->documentRoot()).filePath(file) : file);
    const auto size = pCore->getCurrentFrameSize();
    v["width"] = dimension(props.contains("renderrescalewidth") ? props.value("renderrescalewidth").toInt() : size.width() / 2);
    v["height"] = dimension(props.contains("renderrescaleheight") ? props.value("renderrescaleheight").toInt() : size.height() / 2);
    v["mode"] = qBound(0, props.value("rendermode").toInt(), m_markers.isEmpty() ? 1 : 2);
    if (m_markers.isEmpty() && props.value("rendermode") == "2") {
        v["mode"] = 0;
    }
    v["start"] = qBound(0, props.value("renderstartguide").toInt(), int(m_markers.size()));
    v["end"] = qBound(v["start"].toInt(), props.value("renderendguide").toInt(), int(m_markers.size()));
    v["rescale"] = props.value("renderrescale").toInt() != 0;
    v["overlay"] = props.value("rendertcoverlay", "1") == "0" ? 0 : qBound(0, props.value("rendertctype", "-1").toInt() + 1, 3);
    v["aspect"] = qBound(0, props.value("renderaspect").toInt(), 3);
    v["play"] = props.value("renderplay").toInt() != 0;
    v["preview"] = props.value("renderpreview").toInt() != 0;
    v["fullColor"] = props.value("renderfullcolorrange").toInt() != 0;
    v["stems"] = props.value("renderstemaudio").toInt() != 0;
    if (props.contains("rendertwopass")) {
        v["twoPass"] = v["twoPassAllowed"].toBool() && props.value("rendertwopass").toInt() != 0;
    }
    if (props.value("renderexportaudio") == "1") {
        v["audio"] = false;
    }
    if (props.value("renderexportvideo") == "0") {
        v["video"] = false;
    }
    const int level = props.value("rendercustomquality", "-1").toInt();
    v["customQuality"] = level >= 0;
    if (level >= 0) {
        v["quality"] = qMin(level, v["qualityMax"].toInt());
    }
    if (props.contains("renderspeed")) {
        v["speed"] = qBound(0, props.value("renderspeed").toInt(), qMax(0, v["speedMax"].toInt()));
    }
    refreshParams();
    showRenderDuration();
    Q_EMIT focusPreset();
}

void RenderWidget::saveRenderProfile()
{
    const auto &v = m_values;
    const auto &preset = RenderPresetRepository::get()->getPreset(v.value("profile").toString());
    const auto number = [&v](const QString &key) { return QString::number(v.value(key).toInt()); };
    QMap<QString, QString> props{{"rendercategory", preset->groupId()}, {"renderprofile", preset->name()}, {"renderurl", v.value("output").toString()},
                                 {"rendermode", number("mode")}, {"renderstemaudio", number("stems")}, {"renderstartguide", number("start")},
                                 {"renderendguide", number("end")}, {"renderexportaudio", v.value("audio").toBool() ? "0" : "1"},
                                 {"renderexportvideo", number("video")}, {"renderrescale", number("rescale")}, {"renderrescalewidth", number("width")},
                                 {"renderrescaleheight", number("height")}, {"rendertcoverlay", v.value("overlay").toInt() > 0 ? "1" : "0"},
                                 {"rendertctype", QString::number(v.value("overlay").toInt() - 1)}, {"renderplay", number("play")},
                                 {"rendertwopass", number("twoPass")}, {"rendercustomquality", v.value("customQuality").toBool() ? number("quality") : "-1"},
                                 {"renderspeed", number("speed")}, {"renderpreview", number("preview")}, {"renderaspect", number("aspect")},
                                 {"renderfullcolorrange", number("fullColor")}};
    Q_EMIT selectedRenderProfile(props);
}

void RenderWidget::adjustViewToProfile()
{
    m_values["width"] = dimension(WunjoSettings::defaultrescalewidth());
    m_values["height"] = dimension(WunjoSettings::defaultrescaleheight());
    refreshParams();
}

void RenderWidget::updateDocumentPath()
{
    setOutputFile(QFileInfo(m_values.value("output").toString()).fileName());
    loadScripts();
    updateInfo();
}

void RenderWidget::resetRenderPath(const QString &path)
{
    const QFileInfo file(path);
    setOutputFile(QDir(pCore->currentDoc()->projectRenderFolder(file.absolutePath())).filePath(file.fileName()));
    Q_EMIT selectedRenderProfile({{"renderurl", m_values.value("output").toString()}});
    updateInfo();
}

void RenderWidget::setGuides(std::weak_ptr<MarkerListModel> guidesModel)
{
    if (auto previous = m_guidesModel.lock()) {
        disconnect(previous.get(), &MarkerListModel::modelChanged, this, &RenderWidget::reloadGuides);
    }
    m_guidesModel = std::move(guidesModel);
    if (auto model = m_guidesModel.lock()) {
        connect(model.get(), &MarkerListModel::modelChanged, this, &RenderWidget::reloadGuides);
    }
    reloadGuides();
}

void RenderWidget::reloadGuides()
{
    auto &v = m_values;
    const int previousStart = v["start"].toInt() - 1;
    const int previousEnd = v["end"].toInt();
    const auto model = m_guidesModel.lock();
    const auto markers = model ? model->getAllMarkers() : QList<CommentedTime>();
    const double fps = pCore->getCurrentFps();
    const int offset = pCore->currentTimelineOffset();
    QStringList labels;
    QSet<int> used;
    int start = 0;
    int end = markers.size();
    for (int i = 0; i < markers.size(); ++i) {
        const auto &marker = markers.at(i);
        used.insert(marker.markerType());
        QString label = marker.comment() + QLatin1Char('/') + Timecode::getStringTimecode(marker.time().frames(fps) + offset, fps);
        if (marker.hasRange()) {
            label += QStringLiteral(" (%1)").arg(Timecode::formatMarkerDuration(marker.duration().frames(fps), fps));
        }
        labels << label;
        if (previousStart >= 0 && previousStart < m_markers.size() && marker.time() == m_markers.at(previousStart).time()) {
            start = i + 1;
        }
        if (previousEnd >= 0 && previousEnd < m_markers.size() && marker.time() == m_markers.at(previousEnd).time()) {
            end = i;
        }
    }
    m_markers = markers;
    v["start"] = start;
    v["end"] = qMax(start, end);
    v["starts"] = QStringList{i18n("Beginning")} + labels;
    v["ends"] = labels + QStringList{i18n("End")};
    v["hasMarkers"] = !markers.isEmpty();
    if (markers.isEmpty()) {
        v["multi"] = false;
        if (v["mode"].toInt() == 2) {
            v["mode"] = 0;
        }
    }
    QVariantList categories{QVariantMap{{"name", i18n("All Categories")}, {"value", -1}}};
    for (auto it = pCore->markerTypes.cbegin(); it != pCore->markerTypes.cend(); ++it) {
        if (used.contains(it.key())) {
            categories << QVariantMap{{"name", it->displayName}, {"value", it.key()}, {"color", it->color}};
        }
    }
    v["categories"] = categories;
    if (!used.contains(v["category"].toInt())) {
        v["category"] = -1;
    }
    showRenderDuration();
}

// Use one half-open interval for both the duration display and the export request.
QPair<int, int> RenderWidget::bounds(int length) const
{
    const int mode = m_values.value("mode").toInt();
    if (mode == 1) {
        const auto monitor = pCore->getMonitor(Wunjo::ProjectMonitor);
        return {monitor->getZoneStart(), qMin(length, monitor->getZoneEnd())};
    }
    if (mode != 2 || m_markers.isEmpty()) {
        return {0, length};
    }
    const double fps = pCore->getCurrentFps();
    const int start = m_values.value("start").toInt() - 1;
    const int end = m_values.value("end").toInt();
    int in = 0;
    int out = length;
    if (end >= 0 && end < m_markers.size()) {
        out = m_markers.at(end).time().frames(fps);
    }
    if (start >= 0 && start < m_markers.size()) {
        const auto &marker = m_markers.at(start);
        in = marker.time().frames(fps);
        if (marker.hasRange()) {
            out = marker.endTime().frames(fps);
        }
    }
    return {in, qMin(length, out)};
}

void RenderWidget::showRenderDuration(int length)
{
    const int start = m_values["start"].toInt() - 1;
    const bool range = start >= 0 && start < m_markers.size() && m_markers.at(start).hasRange();
    m_values["rangeEnd"] = range ? pCore->timecode().getDisplayTimecodeFromFrames(
        m_markers.at(start).endTime().frames(pCore->getCurrentFps()) + pCore->currentTimelineOffset(), false) : QString();
    const auto zone = bounds(length < 0 ? pCore->projectDuration() : length);
    m_duration = qMax(0, zone.second - zone.first);
    m_spaceTimer.start();
    updateInfo();
}

void RenderWidget::projectDurationChanged(int duration)
{
    showRenderDuration(duration + 1);
}

void RenderWidget::zoneDurationChanged()
{
    showRenderDuration();
}

void RenderWidget::updateRenderOffset()
{
    reloadGuides();
    refreshParams();
}

void RenderWidget::updateProxyConfig(bool enabled)
{
    m_values["proxyAvailable"] = enabled;
    if (!enabled) {
        m_values["proxy"] = false;
    }
    updateInfo();
}

void RenderWidget::updateMetadataToolTip()
{
    QStringList lines;
    const auto metadata = pCore->currentDoc()->metadata();
    for (auto i = metadata.cbegin(); i != metadata.cend(); ++i) {
        auto key = i.key().section(QLatin1Char('.'), 2, 2);
        if (!key.isEmpty()) {
            key[0] = key[0].toUpper();
            lines << key + QStringLiteral(": ") + i.value();
        }
    }
    m_values["metadataTip"] = lines.join(QLatin1Char('\n'));
    if (m_values.value("metadata").toBool()) {
        refreshParams();
    } else {
        Q_EMIT valuesChanged();
    }
}

void RenderWidget::updateMissingClipsCount(int total, int used)
{
    m_missingClips = total;
    m_missingUsedClips = used;
    updateInfo();
}

void RenderWidget::checkDriveSpace()
{
    const QStorageInfo info(QFileInfo(m_values.value("output").toString()).absoluteDir());
    m_driveWarning.clear();
    if (!info.device().isEmpty()) {
        const auto size = pCore->getCurrentFrameSize();
        const int pixels = size.width() * size.height();
        const qint64 bytesPerFrame = pixels > 28000000 ? 490000 : pixels > 7900000 ? 39000 : pixels > 2000000 ? 26000 : 20000;
        const auto minimum = qMax<qint64>(10000000, bytesPerFrame * m_duration);
        bool writable = info.isValid() && info.isReady();
#ifndef Q_OS_MAC
        writable = writable && !info.isReadOnly();
#endif
        if (!writable) {
            m_driveWarning = i18n("Output location is not writable, please select another one");
            if (!info.isReady()) {
                m_spaceTimer.start(3000);
            }
        } else if (info.bytesAvailable() < minimum) {
            m_driveWarning = i18n("Your disk is almost full, rendering might fail");
        } else if (info.bytesAvailable() < 5 * minimum) {
            m_driveWarning = i18n("Your disk space is limited (%1)", KIO::convertSize(info.bytesAvailable()));
        }
    }
    updateInfo();
}

void RenderWidget::updateInfo()
{
    QStringList warnings;
    if (m_duration <= 0) {
        warnings << i18n("Add clips in timeline before rendering");
    }
    if (!m_values.value("video").toBool() && !m_values.value("audio").toBool()) {
        warnings << i18n("Rendering without audio and video does not work. Please enable at least one of both.");
    }
    if (m_values.value("proxy").toBool()) {
        warnings << i18n("Rendering using low quality proxy");
    }
    if (m_missingClips > 0) {
        warnings << i18n("%1 missing clips (%2 used in the project).", m_missingClips, m_missingUsedClips);
    }
    warnings << m_values.value("presetWarning").toString() << m_driveWarning << RenderPresetRepository::get()->loadError();
    warnings.removeAll(QString());
    m_values["warning"] = !warnings.isEmpty();
    if (m_duration > 0) {
        auto duration = i18n("Rendered File Length: %1", pCore->timecode().getDisplayTimecodeFromFrames(m_duration, false));
        if (pCore->currentTimelineOffset() > 0) {
            duration += QStringLiteral("  ") + i18n("Timecode Offset: %1", pCore->timecode().getDisplayTimecodeFromFrames(pCore->currentTimelineOffset(), false));
        }
        warnings.prepend(duration);
    }
    m_values["info"] = warnings.join(QLatin1Char('\n'));
    Q_EMIT valuesChanged();
}

void RenderWidget::checkMemory()
{
    KMemoryInfo memory;
    const auto total = memory.totalPhysical() / 1024 / 1024;
    const auto available = memory.availablePhysical() / 1024 / 1024;
    const bool low = isRendering() && !memory.isNull() && available < qMax<quint64>(1000, total / 10);
    const int level = !low ? 0 : available < qMax<quint64>(500, total / 20) ? 2 : 1;
    m_memoryWarning = low ? i18n("Less than %1MB of available memory remaining.", available) : QString();
    if (low && m_memoryLevel != level) {
        auto *notify = new KNotification(QStringLiteral("ErrorMessage"));
        notify->setText(m_memoryWarning);
        notify->sendEvent();
    }
    m_memoryLevel = level;
    if (!isRendering()) {
        m_memoryTimer.stop();
    } else {
        m_memoryTimer.setInterval(low ? 5000 : 10000);
    }
    Q_EMIT memoryChanged();
}

void RenderWidget::editMetadata()
{
    pCore->window()->slotEditProjectSettings(3);
}

void RenderWidget::transcode()
{
    pCore->bin()->transcodeUsedClips();
}

QStringList RenderWidget::queueScriptRender(const QString &outputFile, QString *error)
{
    QString path = outputFile.isEmpty() ? m_values.value("output").toString() : outputFile;
    if (!QDir::isAbsolutePath(path) && path.contains(QStringLiteral("://"))) {
        path = QUrl(path).toLocalFile();
        if (path.isEmpty()) {
            *error = i18n("Choose a local path for the render output.");
            return {};
        }
    }
    if (QDir::isRelativePath(path)) {
        path = QDir(pCore->currentDoc()->projectRenderFolder()).absoluteFilePath(path);
    }
    return prepareExport(path, {}, false, false, error);
}

void RenderWidget::requestExport(const QString &script, bool allowVariableFps, bool overwrite)
{
    prepareExport(m_values.value("output").toString(), script, allowVariableFps, overwrite, nullptr);
}

QStringList RenderWidget::prepareExport(const QString &output, const QString &script, bool allowVariableFps, bool overwrite, QString *error)
{
    const auto fail = [this, error](const QString &message) {
        if (error) {
            *error = message;
        } else {
            Q_EMIT warning(message);
        }
        return QStringList();
    };
    if (pCore->projectDuration() < 2 || m_duration <= 0) {
        return fail(i18n("Add a clip to timeline before rendering"));
    }
    if (!m_values.value("canRender").toBool()) {
        return fail(m_values.value("info").toString());
    }
    if (!QFileInfo(WunjoSettings::meltpath()).isExecutable()) {
        return fail(i18n("Cannot find the melt program required for rendering (part of Mlt)"));
    }
    if (script.isEmpty() && !QFileInfo(WunjoSettings::wunjorendererpath()).isExecutable()) {
        return fail(i18n("Could not start the wunjo_render application."));
    }
    if (!allowVariableFps && pCore->bin()->usesVariableFpsClip()) {
        if (error) {
            return fail(i18n("The project contains variable frame rate clips. Open the render dialog to review the warning."));
        }
        Q_EMIT confirmExport(script, {});
        return {};
    }
    const QFileInfo file(output);
    if (output.isEmpty() || file.fileName().isEmpty() || file.isDir()) {
        return fail(i18n("Choose a file for the render output."));
    }
    QString scriptPath;
    if (!script.isEmpty()) {
        QString name = script.trimmed();
        if (name.isEmpty() || name == "." || name == ".." || QFileInfo(name).fileName() != name) {
            return fail(i18n("Choose a file name without a folder."));
        }
        if (!name.endsWith(QStringLiteral(".mlt"))) {
            name.append(QStringLiteral(".mlt"));
        }
        scriptPath = QDir(scriptFolder()).filePath(name);
    }
    if (!scriptPath.isEmpty()) {
        QStringList paths{scriptPath};
        if (m_params.value("pass") == "2") {
            const QString base = scriptPath.chopped(4);
            paths = {base + "-pass1.mlt", base + "-pass2.mlt"};
        }
        QStringList existing;
        for (const auto &path : std::as_const(paths)) {
            const QFileInfo playlist(path);
            if (playlist.absoluteFilePath() == file.absoluteFilePath() || !safeOutput(playlist)) {
                return fail(i18n("Choose a different file name for the script."));
            }
            if (playlist.exists()) {
                existing << path;
            }
        }
        if (!overwrite && !existing.isEmpty()) {
            Q_EMIT confirmExport(script, existing);
            return {};
        }
    }
    const auto dir = file.absoluteDir();
    if (!dir.mkpath(".")) {
        return fail(i18n("The directory %1, could not be created.\nPlease make sure you have the required permissions.", dir.absolutePath()));
    }
    if (!QFileInfo(dir.absolutePath()).isWritable()) {
        return fail(i18n("Cannot write to directory %1.", dir.absolutePath()));
    }
    return processRequest(file.absoluteFilePath(), scriptPath, overwrite, error);
}

QStringList RenderWidget::processRequest(const QString &output, const QString &scriptPath, bool overwrite, QString *error)
{
    const auto &v = m_values;
    RenderRequest request;
    request.setOutputFile(output);
    request.setPresetParams(m_params);
    request.setScriptPath(scriptPath);
    request.setProxyRendering(v.value("proxy").toBool());
    request.setEmbedSubtitles(v.value("canEmbed").toBool() && v.value("subtitles").toBool());
    request.setTwoPass(v.value("video").toBool() && v.value("twoPassAllowed").toBool() && v.value("twoPass").toBool());
    request.setAudioFilePerTrack(v.value("audio").toBool() && v.value("stems").toBool());
    request.setGuideParams(m_guidesModel, v.value("multi").toBool(), v.value("category").toInt());
    request.setOverlayData(overlays.value(v.value("overlay").toInt()));
    request.setAspectRatio(aspectRatios.value(v.value("aspect").toInt()));
    if (v.value("mode").toInt() != 0) {
        const auto zone = bounds(pCore->projectDuration());
        request.setBounds(zone.first, zone.second - 1);
    }
    const auto jobs = request.process();
    QString message = request.errorMessages().join(QLatin1Char('\n'));
    if (jobs.empty() && message.isEmpty()) {
        message = i18n("The editor could not prepare the render job.");
    }
    if (!scriptPath.isEmpty()) {
        if (!jobs.empty()) {
            saveRenderProfile();
            loadScripts(QFileInfo(jobs.front().playlistPath).fileName());
        }
        if (!message.isEmpty()) {
            Q_EMIT warning(message);
        }
        return {};
    }
    QStringList existing;
    if (message.isEmpty()) {
        for (const auto &job : jobs) {
            const QFileInfo target(job.outputFile);
            if (m_queue.pending(job.outputFile) || (error && (target.exists() || target.isSymLink()))) {
                message = i18n("The render output file already exists or is queued: %1", job.outputFile);
                break;
            }
            if (target.exists() || target.isSymLink()) {
                if (!safeOutput(target)) {
                    message = i18n("Choose another output file. %1 is a project source or a link.", job.outputFile);
                    break;
                }
                if (!overwrite && !existing.contains(job.outputFile)) {
                    existing << job.outputFile;
                }
            }
        }
    }
    if (!message.isEmpty() || !existing.isEmpty()) {
        for (const auto &job : jobs) {
            QFile::remove(job.playlistPath);
            if (!job.subtitlePath.isEmpty()) {
                QFile::remove(job.subtitlePath);
            }
        }
        if (error) {
            *error = message;
        } else if (!message.isEmpty()) {
            Q_EMIT warning(message);
        } else {
            Q_EMIT confirmExport({}, existing);
        }
        return {};
    }
    RenderQueue::Options options{v.value("openFolder").toBool(), v.value("play").toBool(), v.value("addToBin").toBool(), {}};
    if (!v.value("audio").toBool()) {
        options.description = i18n("Video without audio track");
    } else if (!v.value("video").toBool()) {
        options.description = i18n("Audio without video track");
    }
    const auto outputs = m_queue.enqueue(jobs, options, message);
    if (!error && message.isEmpty()) {
        saveRenderProfile();
    }
    if (error) {
        *error = message;
    } else if (!message.isEmpty()) {
        Q_EMIT warning(message);
    }
    return outputs;
}

QString RenderWidget::scriptFolder() const
{
    return QDir(pCore->currentDoc()->projectRenderFolder()).filePath(QStringLiteral("wunjo-renderqueue"));
}

QString RenderWidget::suggestedScript() const
{
    const QDir folder(scriptFolder());
    const auto project = QFileInfo(pCore->currentDoc()->url().toLocalFile()).completeBaseName();
    const auto base = project.isEmpty() ? i18n("export") : project;
    QString name = base;
    for (int i = 1; folder.exists(name + QStringLiteral(".mlt")) || folder.exists(name + QStringLiteral("-pass1.mlt")); ++i) {
        name = QStringLiteral("%1-%2").arg(base).arg(i);
    }
    return name;
}

void RenderWidget::loadScripts(const QString &selected)
{
    const QDir folder(scriptFolder());
    m_scripts.clear();
    int current = 0;
    const auto files = folder.entryList({QStringLiteral("*.mlt")}, QDir::Files);
    for (const auto &file : files) {
        const QString path = folder.filePath(file);
        QString target = scriptTarget(path);
        QString second;
        if (file.endsWith("-pass1.mlt") && target == QProcess::nullDevice()) {
            second = path.chopped(10) + "-pass2.mlt";
            target = scriptTarget(second);
        } else if (file.endsWith("-pass2.mlt") && QFileInfo::exists(path.chopped(10) + "-pass1.mlt")) {
            continue;
        }
        if (target.isEmpty() || target == QProcess::nullDevice()) {
            continue;
        }
        if (file == selected) {
            current = m_scripts.size();
        }
        m_scripts << QVariantMap{{"name", file}, {"path", path}, {"second", second}, {"target", target}};
    }
    Q_EMIT scriptsChanged();
    if (!selected.isEmpty()) {
        Q_EMIT showTab(2, current);
    }
}

void RenderWidget::startScript(int row, bool overwrite)
{
    if (row < 0 || row >= m_scripts.size()) {
        return;
    }
    const auto script = m_scripts.at(row).toMap();
    const auto path = script.value("path").toString();
    const auto target = script.value("target").toString();
    const auto second = script.value("second").toString();
    if (scriptTarget(second.isEmpty() ? path : second) != target || (!second.isEmpty() && scriptTarget(path) != QProcess::nullDevice())) {
        Q_EMIT warning(i18n("The render script has changed. Please select it again."));
        loadScripts();
        return;
    }
    if (!safeOutput(QFileInfo(target))) {
        Q_EMIT warning(i18n("Choose another output file. %1 is a project source or a link.", target));
        return;
    }
    if (QFileInfo::exists(target) && !overwrite) {
        Q_EMIT confirmScript(row);
        return;
    }
    QString error;
    std::vector<RenderRequest::RenderJob> requests;
    if (!second.isEmpty()) {
        requests.push_back({path, QProcess::nullDevice(), target, {}});
    }
    requests.push_back({second.isEmpty() ? path : second, target, target, {}});
    m_queue.enqueue(requests, {}, error);
    if (!error.isEmpty()) {
        Q_EMIT warning(error);
    }
}

void RenderWidget::removeScript(int row)
{
    if (row < 0 || row >= m_scripts.size()) {
        return;
    }
    const auto script = m_scripts.at(row).toMap();
    if (m_queue.pending(script.value("target").toString())) {
        Q_EMIT warning(i18n("This script is still in the render queue."));
        return;
    }
    const QString path = script.value("path").toString();
    const QString second = script.value("second").toString();
    if (!QFile::remove(path)) {
        Q_EMIT warning(i18n("Cannot remove file %1", path));
    } else if (!second.isEmpty() && !QFile::remove(second)) {
        Q_EMIT warning(i18n("Cannot remove file %1", second));
    }
    loadScripts();
}
