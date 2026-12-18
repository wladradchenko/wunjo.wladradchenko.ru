/*
    SPDX-FileCopyrightText: 2024 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "maskmanager.hpp"
#include "assets/assetpanel.hpp"
#include "assets/keyframes/model/automask/automaskhelper.hpp"
#include "bin/clipcreator.hpp"
#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "effects/effectstack/model/effectstackmodel.hpp"
#include "jobs/melttask.h"
#include "wunjosettings.h"
#include "mainwindow.h"
#include "monitor/monitor.h"
#include "monitor/monitorproxy.h"
#include "timeline2/model/timelinemodel.hpp"
#include "xml/xml.hpp"

#include "assets/stackitem.hpp"
#include <QDir>
#include <QPointer>
#include <QTemporaryFile>
#include "stackdialog.hpp"

MaskManager::MaskManager(QObject *parent)
    : StackItem(parent)
    , m_maskHelper(new AutomaskHelper(this))
{
    load(QStringLiteral("MaskPanel"), {
        {QStringLiteral("fillColor"), WunjoSettings::maskColor()},
        {QStringLiteral("strokeColor"), WunjoSettings::maskBorderColor()},
        {QStringLiteral("strokeWidth"), WunjoSettings::maskBorderWidth()},
    });
    connect(this, &StackItem::command, this, &MaskManager::handleCommand);
    m_paramsTimer.setSingleShot(true);
    m_paramsTimer.setInterval(500);
    connect(&m_paramsTimer, &QTimer::timeout, m_maskHelper, &AutomaskHelper::updateMaskParams);
    checkModelAvailability();
    connect(m_maskHelper, &AutomaskHelper::showMessage, this, [this](const QString &message, bool failed) {
        if (message.isEmpty()) {
            setField("progress", 100);
            Q_EMIT progressUpdate(100, false);
        }
        if (failed && message.length() > 60) {
            m_log = message;
            setStatus(i18n("Job failed"), true, QStringLiteral("log"));
        } else {
            setStatus(message, failed);
        }
    });
    connect(m_maskHelper, &AutomaskHelper::updateProgress, this, [this](int progress) {
        if (m_owner == m_filterOwner) {
            setField("progress", progress);
            Q_EMIT progressUpdate(progress, false);
        }
    });
    connect(m_maskHelper, &AutomaskHelper::samJobFinished, this, &MaskManager::resetMode);
    connect(m_maskHelper, &AutomaskHelper::processCrashed, this, [this](const QString &errorMessage) {
        pCore->getMonitor(Wunjo::ClipMonitor)->abortPreviewMask();
        resetMode();
        Q_EMIT pCore->processInvalidFilter(QString(), i18n("Mask plugin crashed"), errorMessage);
    });
    connect(pCore.get(), &Core::samConfigUpdated, this, &MaskManager::checkModelAvailability);
}

MaskManager::~MaskManager()
{
    m_maskHelper->terminate();
}

void MaskManager::resetMode()
{
    m_previewing = false;
    m_editing = false;
    setField("preview", false);
    setField("creating", false);
    setField("busy", false);
    disconnectMonitor();
}

const MaskInfo *MaskManager::selection() const
{
    return m_selected >= 0 && m_selected < m_masks.size() ? &m_masks.at(m_selected) : nullptr;
}

void MaskManager::setStatus(const QString &message, bool warning, const QString &action)
{
    setField("warning", warning);
    setField("message", message);
    setField("action", action);
}

void MaskManager::handleCommand(const QString &action, const QVariant &value)
{
    if (action == QLatin1String("select")) {
        if (m_previewing && value.toInt() != m_selected) {
            previewMask(false);
        }
        m_selected = value.toInt();
    } else if (action == QLatin1String("configure")) {
        pCore->window()->slotShowPreferencePage(Wunjo::PageSpeech, 1);
    } else if (action == QLatin1String("log")) {
        StackDialog::notify(ownerWindow(), m_log, i18n("Detailed log"));
    } else if (action == QLatin1String("add")) {
        m_zone = QPoint();
        initMaskMode();
    } else if (action == QLatin1String("delete")) {
        deleteMask();
    } else if (action == QLatin1String("import")) {
        importMask();
    } else if (action == QLatin1String("apply")) {
        applyMask();
    } else if (action == QLatin1String("edit")) {
        editMask(true);
    } else if (action == QLatin1String("preview")) {
        previewMask(value.toBool());
    } else if (action == QLatin1String("folder")) {
        slotOpenFolder();
    } else if (action == QLatin1String("abort")) {
        abortPreviewByMonitor();
    } else if (action == QLatin1String("style")) {
        WunjoSettings::setMaskColor(field("fillColor").value<QColor>());
        WunjoSettings::setMaskBorderColor(field("strokeColor").value<QColor>());
        WunjoSettings::setMaskBorderWidth(field("strokeWidth").toInt());
        m_paramsTimer.start();
    }
}

bool MaskManager::launchSimpleSam()
{
    m_zone = QPoint();
    return initMaskMode(true, false);
}

bool MaskManager::initMaskMode(bool autoAdd, bool editMode)
{
    if (!m_maskHelper->pythonReady()) {
        // Check our python env is working
        StackDialog::notify(ownerWindow(), i18n("Please configure the SAM2 plugin"));
        return false;
    }
    // Define operating zone
    Monitor *clipMon = pCore->getMonitor(Wunjo::ClipMonitor);
    bool ok;
    if (m_zone.isNull()) {
        if (m_owner.type == WunjoObjectType::TimelineClip) {
            int in = pCore->getItemIn(m_owner);
            m_zone = QPoint(in, in + pCore->getItemDuration(m_owner) - 1);
        } else {
            m_zone = QPoint(clipMon->getZoneStart(), clipMon->getZoneEnd());
        }
    }
    if (m_zone.y() - m_zone.x() > 300) {
        // TODO (SAM): Adjust this warning or remove it now that high memory consumption is fixed. Maybe we should still keep it for much longer clips (more
        //  than a few minutes) just because it will take a long time to process.
        if (!StackDialog::confirm(ownerWindow(),
                i18n("Creating masks for clips more than a few seconds long can fail due to memory shortage. You can try to enable the Offload video to "
                     "CPU option in the settings, or create several masks for shorter durations."),
                i18n("Continue"), QStringLiteral("sam2limit"))) {
            return false;
        }
    }
    // Focus clip monitor with current clip
    m_filterOwner = m_owner;
    if (!m_connected) {
        Q_ASSERT(clipMon != nullptr);
        connect(clipMon, &Monitor::generateMask, this, &MaskManager::generateMask, Qt::QueuedConnection);
        connect(clipMon, &Monitor::moveMonitorControlPoint, this, &MaskManager::moveControlPoint, Qt::UniqueConnection);
        connect(clipMon, &Monitor::addMonitorControlPoint, this, &MaskManager::addControlPoint, Qt::UniqueConnection);
        connect(clipMon, &Monitor::addMonitorControlRect, this, &MaskManager::addControlRect, Qt::UniqueConnection);
        connect(clipMon, &Monitor::disablePreviewMask, this, &MaskManager::abortPreviewByMonitor, Qt::UniqueConnection);
        connect(pCore->getMonitor(Wunjo::ClipMonitor)->getControllerProxy(), &MonitorProxy::positionChanged, m_maskHelper, &AutomaskHelper::monitorSeek,
                Qt::UniqueConnection);
        m_connected = true;
    }
    clipMon->abortPreviewMask();
    setField("creating", true);
    m_editing = editMode;

    m_maskFolder = pCore->currentDoc()->getCacheDir(CacheMask, &ok);
    exportFrames(autoAdd, editMode);
    return m_connected;
}

void MaskManager::exportFrames(bool autoAdd, bool editMode)
{
    if (pCore->taskManager.hasPendingJob(m_owner, AbstractTask::MELTJOB)) {
        // Export task is running
        setStatus(i18n("Another transcode task is running, try later."), true);
        resetMode();
        return;
    }
    if (m_maskHelper->jobRunning()) {
        setStatus(i18n("Another mask task is running, try later."), true);
        resetMode();
        return;
    }
    m_maskHelper->cleanup();
    setField("busy", true);
    QTemporaryFile src(QDir::temp().absoluteFilePath(QStringLiteral("XXXXXX.mlt")));
    src.setAutoRemove(false);
    if (!src.open()) {
        resetMode();
        pCore->displayMessage(i18n("Cannot open temporary file"), ErrorMessage);
        return;
    }
    src.close();
    std::shared_ptr<ProjectClip> clip = getOwnerClip();
    if (!clip) {
        setStatus(i18n("Missing source clip"), true);
        resetMode();
        return;
    }
    bool ok;
    QDir srcMaskFolder = pCore->currentDoc()->getCacheDir(CacheMaskSource, &ok);
    if (!ok) {
        resetMode();
        pCore->displayMessage(i18n("Cannot access project folder"), ErrorMessage);
        return;
    }
    if (!srcMaskFolder.isEmpty()) {
        if (srcMaskFolder.dirName() == QLatin1String("source-frames")) {
            srcMaskFolder.removeRecursively();
            srcMaskFolder.mkpath(QStringLiteral("."));
        }
    }
    Mlt::Consumer c(pCore->getProjectProfile(), "xml", src.fileName().toUtf8().constData());
    Mlt::Playlist playlist(pCore->getProjectProfile());
    Mlt::Producer prod(clip->originalProducer()->parent());
    playlist.append(prod, m_zone.x(), m_zone.y());
    c.connect(playlist);
    c.run();
    QStringList args = {QStringLiteral("xml:%1").arg(src.fileName()), QStringLiteral("-consumer"),
                        QStringLiteral("avformat:%1").arg(srcMaskFolder.absoluteFilePath(QStringLiteral("%05d.jpg"))), QStringLiteral("start_number=0"),
                        QStringLiteral("progress=1")};
    args << QStringLiteral("-preset") << QStringLiteral("stills/JPEG");
    auto ready = [this, autoAdd, zone = m_zone, editMode, binId = clip->binId(), owner = m_owner]() {
        if (!m_connected || owner != m_owner || (editMode && !selection())) {
            return;
        }
        setStatus({});
        setField("busy", pCore->taskManager.hasPendingJob(m_owner, AbstractTask::MELTJOB));
        Monitor *clipMon = pCore->getMonitor(Wunjo::ClipMonitor);
        clipMon->slotActivateMonitor();
        if (editMode) {
            pCore->bin()->selectClipById(binId, zone.x(), zone, true);
        } else if (m_owner.type == WunjoObjectType::TimelineClip) {
            pCore->window()->slotClipInProjectTree(m_owner, true);
        } else {
            clipMon->slotSeek(zone.x());
        }
        QDir previewFolder = m_maskFolder;
        if (!previewFolder.exists(QStringLiteral("source-frames"))) {
            previewFolder.mkpath(QStringLiteral("source-frames"));
        }
        previewFolder.cd(QStringLiteral("source-frames"));
        if (editMode) {
            const QString maskFile = selection()->maskFile;
            clipMon->previewMask(binId, maskFile, zone.x(), zone.y(), MaskModeType::MaskInput);
        } else {
            clipMon->loadQmlScene(SceneType::MonitorSceneAutoMask);
            clipMon->getControllerProxy()->setMaskMode(MaskModeType::MaskInput);
        }
        m_maskHelper->launchSam(previewFolder, clipMon->getZoneStart(), m_owner, autoAdd, zone.x());
    };
    const QString binId = clip->clipId();
    setStatus(i18n("Exporting video frames for analysis"));
    MeltTask::start(m_owner, binId, src.fileName(), args, i18n("Exporting video frames"), clip.get(),
                    [guard = QPointer<MaskManager>(this), ready]() {
                        if (guard) {
                            QMetaObject::invokeMethod(guard.data(), ready, Qt::QueuedConnection);
                        }
                    });
}

void MaskManager::addControlPoint(int position, QSize frameSize, int xPos, int yPos, bool extend, bool exclude)
{
    if (position < m_zone.x()) {
        qDebug() << "/// POSITION OUTSIDE ZONE!!!";
    }
    position -= m_zone.x();
    if (!QFile::exists(m_maskFolder.absoluteFilePath(QStringLiteral("source-frames/%1.jpg").arg(position, 5, 10, QLatin1Char('0'))))) {
        // Frame has not been extracted
        qDebug() << "/// FILE FOR FRAME: " << position
                 << " DOES NOT EXIST:" << m_maskFolder.absoluteFilePath(QStringLiteral("source-frames/%1.jpg").arg(position, 5, 10, QLatin1Char('0')));
        Q_EMIT m_maskHelper->showMessage(i18n("Missing source frames"));
        return;
    }
    m_maskHelper->addMonitorControlPoint(position, frameSize, xPos, yPos, extend, exclude);
}

void MaskManager::moveControlPoint(int ix, int position, QSize frameSize, int xPos, int yPos)
{
    if (position < m_zone.x()) {
        qDebug() << "/// POSITION OUTSIDE ZONE!!!";
    }
    position -= m_zone.x();
    if (!QFile::exists(m_maskFolder.absoluteFilePath(QStringLiteral("source-frames/%1.jpg").arg(position, 5, 10, QLatin1Char('0'))))) {
        // Frame has not been extracted
        qDebug() << "/// FILE FOR FRAME: " << position
                 << " DOES NOT EXIST:" << m_maskFolder.absoluteFilePath(QStringLiteral("%1.jpg").arg(position, 5, 10, QLatin1Char('0')));
        return;
    }
    m_maskHelper->moveMonitorControlPoint(ix, position, frameSize, xPos, yPos);
}

void MaskManager::addControlRect(int position, QSize frameSize, const QRect rect, bool extend)
{
    if (position < m_zone.x()) {
        qDebug() << "/// POSITION OUTSIDE ZONE!!!";
    }
    position -= m_zone.x();
    if (!QFile::exists(m_maskFolder.absoluteFilePath(QStringLiteral("source-frames/%1.jpg").arg(position, 5, 10, QLatin1Char('0'))))) {
        // Frame has not been extracted
        qDebug() << "/// FILE FOR FRAME: " << position
                 << " DOES NOT EXIST:" << m_maskFolder.absoluteFilePath(QStringLiteral("%1.jpg").arg(position, 5, 10, QLatin1Char('0')));
        return;
    }
    m_maskHelper->addMonitorControlRect(position, frameSize, rect, extend);
}

std::shared_ptr<ProjectClip> MaskManager::getOwnerClip()
{
    QString binId;
    switch (m_owner.type) {
    case WunjoObjectType::TimelineClip: {
        binId = pCore->getTimelineClipBinId(m_owner);
        break;
    }
    case WunjoObjectType::BinClip: {
        binId = QString::number(m_owner.itemId);
        break;
    }
    default:
        break;
    }
    if (binId.isEmpty()) {
        return nullptr;
    }
    return pCore->projectItemModel()->getClipByBinID(binId);
}

bool MaskManager::jobRunning() const
{
    return m_maskHelper->jobRunning();
}

void MaskManager::setOwner(ObjectId owner)
{
    // If a job is running, don't switch
    if (pCore->getMonitor(Wunjo::ClipMonitor)->maskMode() != MaskModeType::MaskNone) {
        return;
    }
    // Disconnect previous clip
    disconnect(pCore->getMonitor(Wunjo::ClipMonitor)->getControllerProxy(), &MonitorProxy::positionChanged, m_maskHelper, &AutomaskHelper::monitorSeek);
    if (m_owner.type != WunjoObjectType::NoItem) {
        std::shared_ptr<ProjectClip> clip = getOwnerClip();
        if (clip) {
            disconnect(clip.get(), &ProjectClip::masksUpdated, this, &MaskManager::loadMasks);
        }
    }
    m_owner = owner;
    m_zone = QPoint();
    // Enable new mask if no job running
    resetMode();
    setField("busy", pCore->taskManager.hasPendingJob(m_owner, AbstractTask::MELTJOB));
    if (!m_maskHelper->jobRunning() && !pCore->taskManager.hasPendingJob(m_filterOwner, AbstractTask::MASKJOB)) {
        m_maskHelper->cleanup();
    }

    loadMasks();
}

void MaskManager::generateMask()
{
    pCore->getMonitor(Wunjo::ClipMonitor)->abortPreviewMask();
    std::shared_ptr<ProjectClip> clip = getOwnerClip();
    if (!clip) {
        return;
    }
    QString maskFile;
    QString maskName;
    if (m_editing && selection()) {
        maskName = selection()->maskName;
        maskFile = selection()->maskFile;
    } else {
        maskName = i18n("mask %1", 1 + m_masks.size());
    }
    if (m_maskHelper->generateMask(clip->clipId(), maskName, maskFile, m_zone)) {
        setStatus(i18n("Generating mask %1", maskName));
    }
    // Exit mask creation mode
    disconnectMonitor();
    setField("creating", false);
}

void MaskManager::loadMasks()
{
    const auto previous = selection() ? selection()->maskFile : QString();
    m_masks.clear();
    m_selected = -1;
    if (!field("warning").toBool()) {
        setStatus({});
    }
    if (m_owner.type != WunjoObjectType::NoItem) {
        if (auto clip = getOwnerClip()) {
            connect(clip.get(), &ProjectClip::masksUpdated, this, &MaskManager::loadMasks, Qt::UniqueConnection);
            m_masks = clip->masks();
        }
    }
    QVariantList entries;
    for (const auto &mask : std::as_const(m_masks)) {
        if (!previous.isEmpty() && previous == mask.maskFile) {
            m_selected = int(entries.size());
        }
        const QString thumbnail = mask.maskFile.section(QLatin1Char('.'), 0, -2) + QStringLiteral(".png");
        entries.append(QVariantMap{{QStringLiteral("name"), mask.maskName},
                                   {QStringLiteral("zone"), QStringLiteral("%1 - %2").arg(mask.in).arg(mask.out)},
                                   {QStringLiteral("valid"), mask.isValid},
                                   {QStringLiteral("image"), QFileInfo::exists(thumbnail) ? QUrl::fromLocalFile(thumbnail) : QUrl()}});
    }
    if (m_selected < 0) {
        m_selected = int(entries.size()) - 1;
    }
    setField("masks", entries);
    setField("selected", m_selected);
}

void MaskManager::previewMask(bool show)
{
    if (!show) {
        pCore->getMonitor(Wunjo::ClipMonitor)->abortPreviewMask();
        resetMode();
        return;
    }
    const auto *mask = selection();
    const auto clip = getOwnerClip();
    if (!mask || !mask->isValid || !clip) {
        return;
    }
    if (!m_connected) {
        Monitor *clipMon = pCore->getMonitor(Wunjo::ClipMonitor);
        Q_ASSERT(clipMon != nullptr);
        connect(clipMon, &Monitor::generateMask, this, &MaskManager::generateMask, Qt::QueuedConnection);
        connect(clipMon, &Monitor::addMonitorControlPoint, this, &MaskManager::addControlPoint, Qt::UniqueConnection);
        connect(clipMon, &Monitor::disablePreviewMask, this, &MaskManager::abortPreviewByMonitor, Qt::UniqueConnection);
        connect(pCore->getMonitor(Wunjo::ClipMonitor)->getControllerProxy(), &MonitorProxy::positionChanged, m_maskHelper, &AutomaskHelper::monitorSeek,
                Qt::UniqueConnection);
        m_connected = true;
    }
    m_previewing = true;
    setField("preview", true);
    pCore->getMonitor(Wunjo::ClipMonitor)->previewMask(clip->binId(), mask->maskFile, mask->in, mask->out, MaskModeType::MaskPreview);
}

void MaskManager::editMask(bool show)
{
    if (show && selection()) {
        const auto mask = *selection();
        m_zone = QPoint(mask.in, mask.out);
        if (initMaskMode(false, true)) {
            m_maskHelper->loadData(mask.includepoints, mask.excludepoints, mask.boxes, m_zone.x(), m_maskFolder);
        }
    }
}

void MaskManager::checkModelAvailability()
{
    const bool ready = QFileInfo::exists(WunjoSettings::samModelFile());
    setField("configured", ready);
    if (ready) {
        setStatus({});
    } else {
        setStatus(i18n("Please configure the SAM2 plugin"), true, QStringLiteral("configure"));
    }
}

void MaskManager::applyMask()
{
    const auto *item = selection();
    if (!item) {
        return;
    }
    const QString maskFile = item->maskFile;
    int in = item->in;
    int out = item->out;
    m_filterOwner = m_owner;

    qDebug() << "//// APPLYING MASK FILE TO: " << maskFile << " / ID: " << m_filterOwner.itemId;
    // Focus asset monitor
    if (m_filterOwner == m_owner) {
        Monitor *clipMon = pCore->getMonitor(m_filterOwner.type == WunjoObjectType::BinClip ? Wunjo::ClipMonitor : Wunjo::ProjectMonitor);
        clipMon->slotActivateMonitor();
    }

    QMap<QString, QString> params;
    params.insert(QStringLiteral("resource"), maskFile);
    params.insert(QStringLiteral("in"), QString::number(in));
    params.insert(QStringLiteral("out"), QString::number(out));
    params.insert(QStringLiteral("softness"), QString::number(0.5));
    params.insert(QStringLiteral("mix"), QString("%1=70").arg(in));
    std::shared_ptr<EffectStackModel> stack = pCore->getItemEffectStack(m_filterOwner.uuid, int(m_filterOwner.type), m_filterOwner.itemId);
    if (stack) {
        stack->appendEffect(QStringLiteral("shape"), true, params);
    } else {
        // Warning, something is not normal..
        qDebug() << "//// ERROR NO EFFECT STACK\n";
    }
    if (m_previewing || m_editing) {
        // Disable preview
        pCore->getMonitor(Wunjo::ClipMonitor)->abortPreviewMask();
    }
    // Switch back to effect stack
    setField("creating", false);
    Q_EMIT pCore->switchMaskPanel(false);
}

void MaskManager::deleteMask()
{
    const auto *item = selection();
    if (!item) {
        return;
    }
    const QString maskFile = item->maskFile;
    const QString maskName = item->maskName;
    QFile file(maskFile);
    if (file.exists()) {
        if (!StackDialog::confirm(ownerWindow(), i18n("This will delete the mask %1.\n%2\nThis operation cannot be undone.", maskName, maskFile), i18n("Delete"))) {
            return;
        }
        if (!file.remove()) {
            setStatus(file.errorString(), true);
            return;
        }
    }
    std::shared_ptr<ProjectClip> clip = getOwnerClip();
    if (clip) {
        clip->removeMask(maskName);
        loadMasks();
    }
}

void MaskManager::importMask()
{
    const auto *item = selection();
    if (!item) {
        return;
    }
    const QString maskFile = item->maskFile;
    const QString maskName = item->maskName;
    QDomDocument xml = ClipCreator::getXmlFromUrl(maskFile);
    if (!xml.isNull()) {
        QString id;
        const QString parentFolder = pCore->bin()->getCurrentFolder();
        Xml::setXmlProperty(xml.documentElement(), QStringLiteral("wunjo:clipname"), maskName);
        Fun undo = []() { return true; };
        Fun redo = []() { return true; };
        bool ok = pCore->projectItemModel()->requestAddBinClip(id, xml.documentElement(), parentFolder, undo, redo);
        if (ok) {
            pCore->pushUndo(undo, redo, i18nc("@action", "Add clip"));
        }
    }
    qDebug() << "/////////// final xml" << xml.toString();
}

void MaskManager::abortPreviewByMonitor()
{
    resetMode();
    m_maskHelper->abortJob();
}

void MaskManager::disconnectMonitor()
{
    if (m_connected) {
        Monitor *clipMon = pCore->getMonitor(Wunjo::ClipMonitor);
        disconnect(clipMon, &Monitor::generateMask, this, &MaskManager::generateMask);
        disconnect(clipMon, &Monitor::moveMonitorControlPoint, this, &MaskManager::moveControlPoint);
        disconnect(clipMon, &Monitor::addMonitorControlPoint, this, &MaskManager::addControlPoint);
        disconnect(clipMon, &Monitor::addMonitorControlRect, this, &MaskManager::addControlRect);
        disconnect(clipMon, &Monitor::disablePreviewMask, this, &MaskManager::abortPreviewByMonitor);
        disconnect(pCore->getMonitor(Wunjo::ClipMonitor)->getControllerProxy(), &MonitorProxy::positionChanged, m_maskHelper, &AutomaskHelper::monitorSeek);
        m_connected = false;
    }
}

bool MaskManager::isLocked() const
{
    return m_connected;
}

void MaskManager::slotOpenFolder()
{
    if (const auto *mask = selection()) {
        pCore->highlightFileInExplorer({QUrl::fromLocalFile(mask->maskFile)});
    }
}
