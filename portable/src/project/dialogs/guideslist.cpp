/*
    SPDX-FileCopyrightText: 2022 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "guideslist.h"
#include "bin/bin.h"
#include "bin/model/markersortmodel.h"
#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "dialogs/exportguidesdialog.h"
#include "dialogs/markerdialog.h"
#include "doc/wunjodoc.h"
#include "jobs/cachetask.h"
#include "wunjosettings.h"
#include "mainwindow.h"
#include "monitor/monitormanager.h"
#include "project/projectmanager.h"
#include "utils/thumbnailcache.hpp"
#include "utils/timecode.h"

#include <KActionCollection>
#include <KLocalizedString>
#include <KMessageBox>
#include <KStandardAction>

#include <QAction>
#include <QConcatenateTablesProxyModel>
#include <QDialog>
#include <QDrag>
#include <QFileDialog>
#include <QItemSelectionModel>
#include <QMimeData>
#include <QQmlEngine>
#include <QQuickImageProvider>
#include <QQuickItem>

namespace {
class MarkerThumbnails final : public QQuickImageProvider
{
public:
    MarkerThumbnails()
        : QQuickImageProvider(QQuickImageProvider::Image)
    {
    }

    QImage requestImage(const QString &key, QSize *size, const QSize &requested) override
    {
        const QString clip = key.section(QLatin1Char('/'), 0, 0);
        const int frame = key.section(QLatin1Char('/'), 1, 1).toInt();
        QImage image = ThumbnailCache::get()->getThumbnail(clip, frame);
        if (image.isNull()) {
            image = QImage(1, 1, QImage::Format_ARGB32_Premultiplied);
            image.fill(Qt::transparent);
        } else if (!requested.isEmpty()) {
            image = image.scaled(requested, Qt::KeepAspectRatio, Qt::SmoothTransformation);
        }
        if (size) {
            *size = image.size();
        }
        return image;
    }
};
} // namespace

QHash<int, QByteArray> GuidesProxyModel::roleNames() const
{
    return {{MarkerListModel::CommentRole, "comment"}, {MarkerListModel::FrameRole, "frame"},
            {MarkerListModel::ColorRole, "markerColor"}, {MarkerListModel::ClipIdRole, "clipId"},
            {MarkerListModel::HasRangeRole, "hasRange"}, {Timecode, "markerTime"}, {RangeDuration, "rangeDuration"}};
}

QVariant GuidesProxyModel::data(const QModelIndex &index, int role) const
{
    if (role == Timecode) {
        const int frame = QIdentityProxyModel::data(index, MarkerListModel::FrameRole).toInt();
        return pCore->timecode().getDisplayTimecodeFromFrames(frame + timecodeOffset, false);
    }
    if (role == RangeDuration) {
        const int duration = QIdentityProxyModel::data(index, MarkerListModel::DurationRole).toInt();
        return Timecode::getStringTimecode(duration, pCore->getCurrentFps());
    }
    return QIdentityProxyModel::data(index, role);
}

QMimeData *GuidesProxyModel::mimeData(const QModelIndexList &indexes) const
{
    QStringList zones;
    for (const auto &index : indexes) {
        const QString clip = data(index, MarkerListModel::ClipIdRole).toString();
        const int in = data(index, MarkerListModel::FrameRole).toInt();
        const int out = data(index, MarkerListModel::EndPosRole).toInt();
        if (!clip.isEmpty() && out > in) {
            zones << QStringLiteral("%1/%2/%3").arg(clip).arg(in).arg(out);
        }
    }
    auto *mime = new QMimeData;
    if (!zones.isEmpty()) {
        mime->setData(QStringLiteral("text/producerslist"), zones.join(QLatin1Char(';')).toUtf8());
    }
    return mime;
}

GuidesList::GuidesList(QWidget *parent)
    : QQuickWidget(Core::sharedQmlEngine(), parent)
    , m_proxy(new GuidesProxyModel(this))
    , m_selection(new QItemSelectionModel(m_proxy, this))
    , m_imageProvider(QStringLiteral("markers-") + QUuid::createUuid().toString(QUuid::WithoutBraces))
{
    setResizeMode(SizeRootObjectToView);
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Expanding);
    setMouseTracking(true);
    setFocusPolicy(Qt::StrongFocus);
    connect(pCore.get(), &Core::updateDefaultMarkerCategory, this, &GuidesList::stateChanged);
    connect(pCore.get(), &Core::profileChanged, this, &GuidesList::refreshDar);
    connect(pCore->bin(), &Bin::updateTabName, this, &GuidesList::renameTimeline);
    connect(m_selection, &QItemSelectionModel::selectionChanged, this, &GuidesList::stateChanged);
    connect(m_selection, &QItemSelectionModel::currentChanged, this, &GuidesList::stateChanged);
    connect(m_proxy, &QAbstractItemModel::modelReset, this, &GuidesList::stateChanged);
    connect(m_proxy, &QAbstractItemModel::layoutChanged, this, &GuidesList::stateChanged);
    connect(m_proxy, &QAbstractItemModel::rowsRemoved, this, &GuidesList::stateChanged);
    connect(m_proxy, &QAbstractItemModel::rowsInserted, this, [this](const QModelIndex &, int first, int) {
        const auto index = m_proxy->index(first, 0);
        m_selection->setCurrentIndex(index, QItemSelectionModel::ClearAndSelect);
        Q_EMIT revealRow(first);
    });

    auto *findAction = KStandardAction::find(this, &GuidesList::focusSearch, this);
    findAction->setShortcutContext(Qt::WidgetWithChildrenShortcut);
    addAction(findAction);

    m_markerRefreshTimer.setSingleShot(true);
    m_markerRefreshTimer.setInterval(500);
    connect(&m_markerRefreshTimer, &QTimer::timeout, this, &GuidesList::fetchMovedThumbs);

    engine()->addImageProvider(m_imageProvider, new MarkerThumbnails);
    setInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(this)}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("MarkersPanel"));
}

GuidesList::~GuidesList()
{
    engine()->removeImageProvider(m_imageProvider);
}

QAbstractItemModel *GuidesList::entries() const
{
    return m_proxy;
}

QString GuidesList::imagePrefix() const
{
    return QStringLiteral("image://") + m_imageProvider + QLatin1Char('/');
}

QVariantMap GuidesList::state() const
{
    QVariantList selected;
    for (const auto &index : m_selection->selectedIndexes()) {
        selected << index.row();
    }
    const auto &filter = m_displayMode == TimelineMarkers ? m_lastSelectedGuideCategories : m_lastSelectedMarkerCategories;
    QVariantList categoryFilter;
    for (const int id : filter) {
        categoryFilter << id;
    }
    const int category = WunjoSettings::default_marker_type();
    return {{QStringLiteral("name"), m_name},
            {QStringLiteral("search"), m_search},
            {QStringLiteral("prompt"), m_displayMode == AllMarkers ? i18n("Search All Markers")
                                              : m_displayMode == TimelineMarkers ? i18n("Search Timeline Markers") : i18n("Search Clip Markers")},
            {QStringLiteral("available"), activeSortModel() != nullptr},
            {QStringLiteral("all"), m_displayMode == AllMarkers},
            {QStringLiteral("timeline"), m_displayMode == TimelineMarkers},
            {QStringLiteral("selected"), selected},
            {QStringLiteral("row"), m_selection->currentIndex().row()},
            {QStringLiteral("filter"), categoryFilter},
            {QStringLiteral("defaultCategory"), category},
            {QStringLiteral("defaultColor"), pCore->markerTypes.value(category).color},
            {QStringLiteral("sort"), m_sortColumn},
            {QStringLiteral("descending"), m_descending},
            {QStringLiteral("thumbs"), WunjoSettings::guidesShowThumbs()},
            {QStringLiteral("selectZone"), WunjoSettings::guidesSelectZone()},
            {QStringLiteral("locked"), m_lockAction && m_lockAction->isChecked()},
            {QStringLiteral("canLock"), m_lockAction && m_lockAction->isEnabled()},
            {QStringLiteral("dar"), pCore->getCurrentDar()},
            {QStringLiteral("revision"), m_thumbnailRevision}};
}

void GuidesList::focusSearch()
{
    setFocus(Qt::ShortcutFocusReason);
    if (auto *root = rootObject()) {
        QMetaObject::invokeMethod(root, "focusSearch");
    }
}

bool GuidesList::hasListFocus() const
{
    return rootObject() && rootObject()->property("listHasFocus").toBool();
}

void GuidesList::refreshDar()
{
    Q_EMIT stateChanged();
}

MarkerSortModel *GuidesList::activeSortModel() const
{
    return m_displayMode == AllMarkers ? m_markerFilterModel.get() : m_sortModel.data();
}

void GuidesList::applyModel(MarkerSortModel *model)
{
    m_anchor = QPersistentModelIndex();
    m_indexesToRefresh.clear();
    m_selection->clear();
    m_proxy->setSourceModel(model);
    if (model) {
        model->slotSetSortColumn(m_sortColumn);
        model->slotSetSortOrder(m_descending);
        model->slotSetFilterString(m_search);
        updateFilter(m_displayMode == TimelineMarkers ? m_lastSelectedGuideCategories : m_lastSelectedMarkerCategories);
    }
    Q_EMIT stateChanged();
}

void GuidesList::showAllMarkers(bool enable)
{
    if (enable == (m_displayMode == AllMarkers)) {
        return;
    }
    if (enable) {
        if (auto previous = m_model.lock()) {
            previous->disconnect(this);
        }
        m_displayMode = AllMarkers;
        m_model.reset();
        m_sortModel = nullptr;
        m_name = i18n("All Project Markers");
        connect(pCore->projectItemModel().get(), &ProjectItemModel::projectClipsModified, this, &GuidesList::rebuildAllMarkers, Qt::UniqueConnection);
        m_containerProxy = new QConcatenateTablesProxyModel(this);
        const auto models = pCore->bin()->getAllClipsMarkers();
        for (const auto &model : models) {
            m_containerProxy->addSourceModel(model.get());
        }
        m_markerFilterModel = std::make_shared<MarkerSortModel>();
        m_markerFilterModel->setSourceModel(m_containerProxy);
        m_markerFilterModel->sort(0, Qt::AscendingOrder);
        applyModel(m_markerFilterModel.get());
        buildMissingThumbs();
    } else {
        disconnect(pCore->projectItemModel().get(), &ProjectItemModel::projectClipsModified, this, &GuidesList::rebuildAllMarkers);
        m_proxy->setSourceModel(nullptr);
        m_markerFilterModel.reset();
        delete m_containerProxy;
        m_containerProxy = nullptr;
        m_displayMode = ClipMarkers;
        if (pCore->monitorManager()->isActive(Wunjo::ClipMonitor)) {
            setClipMarkerModel(pCore->bin()->getFirstSelectedClip());
        } else if (const auto project = pCore->currentDoc()) {
            const auto uuid = project->activeUuid;
            setModel(project->getGuideModel(uuid), project->getFilteredGuideModel(uuid));
        }
    }
}

void GuidesList::clear()
{
    if (m_displayMode == AllMarkers) {
        showAllMarkers(false);
    }
    setClipMarkerModel(nullptr);
    m_lastSelectedGuideCategories.clear();
    m_lastSelectedMarkerCategories.clear();
    m_search.clear();
    Q_EMIT stateChanged();
}

void GuidesList::rebuildAllMarkers()
{
    if (!m_containerProxy) {
        return;
    }
    const auto previous = m_containerProxy->sourceModels();
    for (auto *model : previous) {
        m_containerProxy->removeSourceModel(model);
    }
    const auto models = pCore->bin()->getAllClipsMarkers();
    for (const auto &model : models) {
        m_containerProxy->addSourceModel(model.get());
    }
    buildMissingThumbs();
}

void GuidesList::setTimecodeOffset(int offset)
{
    m_proxy->timecodeOffset = offset;
    if (m_proxy->rowCount() > 0) {
        Q_EMIT m_proxy->dataChanged(m_proxy->index(0, 0), m_proxy->index(m_proxy->rowCount() - 1, 0), {GuidesProxyModel::Timecode});
    }
}

void GuidesList::configureGuides()
{
    pCore->window()->slotEditProjectSettings(2);
}

void GuidesList::importGuides()
{
    if (auto markerModel = m_model.lock()) {
        QScopedPointer<QFileDialog> fd(
            new QFileDialog(this, i18nc("@title:window", "Load Clip Markers"), pCore->projectManager()->current()->projectDataFolder()));
        fd->setMimeTypeFilters({QStringLiteral("application/json"), QStringLiteral("text/plain")});
        fd->setFileMode(QFileDialog::ExistingFile);
        if (fd->exec() != QDialog::Accepted) {
            return;
        }
        QStringList selection = fd->selectedFiles();
        QString url;
        if (!selection.isEmpty()) {
            url = selection.first();
        }
        if (url.isEmpty()) {
            return;
        }
        QFile file(url);
        if (file.size() > 1048576 &&
            KMessageBox::warningContinueCancel(this, i18n("Marker file is larger than 1MB, are you sure you want to import ?")) != KMessageBox::Continue) {
            // If marker file is larger than 1MB, ask for confirmation
            return;
        }
        if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
            KMessageBox::error(this, i18n("Cannot read file %1", QUrl::fromLocalFile(url).fileName()));
            return;
        }
        QString fileContent = QString::fromUtf8(file.readAll());
        file.close();
        markerModel->importFromFile(fileContent, true);
    }
}

void GuidesList::saveGuides()
{
    if (auto markerModel = m_model.lock()) {
        int lastFrame = qMax(0, pCore->projectDuration() - 1);
        if (m_displayMode == ClipMarkers) {
            if (auto clip = pCore->projectItemModel()->getClipByBinID(markerModel->ownerId())) {
                lastFrame = qMax(0, clip->getFramePlaytime() - 1);
            }
        }
        ExportGuidesDialog(markerModel.get(), GenTime(lastFrame, pCore->getCurrentFps()), this).exec();
    }
}

void GuidesList::editGuides()
{
    QModelIndexList selectedIndexes = m_selection->selectedIndexes();
    if (selectedIndexes.isEmpty()) {
        return;
    }
    if (selectedIndexes.size() == 1 || m_displayMode == AllMarkers) {
        editGuide(selectedIndexes.first());
        return;
    }
    QList<GenTime> timeList;
    for (auto &ix : selectedIndexes) {
        int frame = m_proxy->data(ix, MarkerListModel::FrameRole).toInt();
        GenTime pos(frame, pCore->getCurrentFps());
        timeList << pos;
    }
    std::sort(timeList.begin(), timeList.end());
    if (auto markerModel = m_model.lock()) {
        MarkerDialog::changeCategory(*markerModel, timeList, qApp->activeWindow());
    }
}

void GuidesList::editGuide(const QModelIndex &ix)
{
    if (!ix.isValid()) return;
    int frame = m_proxy->data(ix, MarkerListModel::FrameRole).toInt();
    GenTime pos(frame, pCore->getCurrentFps());
    if (m_displayMode == AllMarkers) {
        QModelIndex ix2 = m_proxy->mapToSource(ix);
        QModelIndex ix3 = m_markerFilterModel->mapToSource(ix2);
        QModelIndex ix4 = m_containerProxy->mapToSource(ix3);
        auto sourceModel = ix4.model();
        if (sourceModel) {
            const MarkerListModel *markerModel = static_cast<const MarkerListModel *>(sourceModel);
            if (markerModel) {
                auto clip = pCore->projectItemModel()->getClipByBinID(markerModel->ownerId());
                if (clip) {
                    MarkerDialog::edit(*clip->getMarkerModel(), pos, qApp->activeWindow(), false, clip);
                }
            }
        }
    } else if (auto markerModel = m_model.lock()) {
        std::shared_ptr<ProjectClip> clip;
        const QString binId = markerModel->ownerId();
        if (!binId.isEmpty()) {
            clip = pCore->projectItemModel()->getClipByBinID(binId);
        }
        MarkerDialog::edit(*markerModel, pos, qApp->activeWindow(), false, clip);
    }
}

void GuidesList::selectAll()
{
    if (m_proxy->rowCount() > 0) {
        const auto first = m_proxy->index(0, 0);
        if (m_displayMode == AllMarkers) {
            m_selection->setCurrentIndex(first, QItemSelectionModel::ClearAndSelect);
        } else {
            m_selection->select(QItemSelection(first, m_proxy->index(m_proxy->rowCount() - 1, 0)), QItemSelectionModel::ClearAndSelect);
        }
    }
}

void GuidesList::removeGuide()
{
    QModelIndexList selection = m_selection->selectedIndexes();
    if (selection.isEmpty()) {
        return;
    }
    Fun undo = []() { return true; };
    Fun redo = []() { return true; };
    if (m_displayMode == AllMarkers) {
        for (auto &ix : selection) {
            QModelIndex ix2 = m_proxy->mapToSource(ix);
            QModelIndex ix3 = m_markerFilterModel->mapToSource(ix2);
            QModelIndex ix4 = m_containerProxy->mapToSource(ix3);
            auto sourceModel = ix4.model();
            if (sourceModel) {
                int frame = m_proxy->data(ix, MarkerListModel::FrameRole).toInt();
                GenTime pos(frame, pCore->getCurrentFps());
                const MarkerListModel *markerModel = static_cast<const MarkerListModel *>(sourceModel);
                if (markerModel) {
                    std::shared_ptr<ProjectClip> clip = pCore->projectItemModel()->getClipByBinID(markerModel->ownerId());
                    if (clip) {
                        clip->getMarkerModel()->removeMarker(pos, undo, redo);
                    }
                }
            }
        }
        pCore->pushUndo(undo, redo, i18n("Remove markers"));
    } else if (auto markerModel = m_model.lock()) {
        QList<int> frames;
        for (auto &ix : selection) {
            frames << m_proxy->data(ix, MarkerListModel::FrameRole).toInt();
        }
        for (auto &frame : frames) {
            GenTime pos(frame, pCore->getCurrentFps());
            markerModel->removeMarker(pos, undo, redo);
        }
        pCore->pushUndo(undo, redo, i18n("Remove markers"));
    }
}

void GuidesList::addGuide()
{
    if (m_displayMode == AllMarkers) {
        pCore->triggerAction(QStringLiteral("add_clip_marker"));
        return;
    }
    int frame = pCore->getMonitorPosition(m_displayMode == TimelineMarkers ? Wunjo::ProjectMonitor : Wunjo::ClipMonitor);
    if (frame >= 0) {
        GenTime pos(frame, pCore->getCurrentFps());
        if (auto markerModel = m_model.lock()) {
            std::shared_ptr<ProjectClip> clip;
            const QString binId = markerModel->ownerId();
            if (!binId.isEmpty()) {
                clip = pCore->projectItemModel()->getClipByBinID(binId);
            }
            MarkerDialog::add(*markerModel, pos, this, clip);
        }
    }
}

void GuidesList::pick(int row, bool extend, bool toggle)
{
    const auto index = m_proxy->index(row, 0);
    if (!index.isValid()) {
        return;
    }
    if (m_displayMode != AllMarkers && extend && m_anchor.isValid()) {
        const auto first = m_proxy->index(qMin(row, m_anchor.row()), 0);
        const auto last = m_proxy->index(qMax(row, m_anchor.row()), 0);
        m_selection->select(QItemSelection(first, last), toggle ? QItemSelectionModel::Select : QItemSelectionModel::ClearAndSelect);
        m_selection->setCurrentIndex(index, QItemSelectionModel::NoUpdate);
    } else {
        m_anchor = index;
        m_selection->setCurrentIndex(index, toggle && m_displayMode != AllMarkers ? QItemSelectionModel::Toggle : QItemSelectionModel::ClearAndSelect);
    }
    const bool restorePanelFocus = m_displayMode == AllMarkers && isVisible();
    const bool searchFocus = restorePanelFocus && rootObject() && rootObject()->property("searchHasFocus").toBool();
    activateMarker(index);
    if (restorePanelFocus) {
        QTimer::singleShot(0, this, [this, searchFocus]() {
            if (auto *root = rootObject(); isVisible() && root) {
                setFocus(Qt::OtherFocusReason);
                QMetaObject::invokeMethod(root, searchFocus ? "focusSearch" : "focusList");
            }
        });
    }
}

void GuidesList::editRow(int row)
{
    editGuide(m_proxy->index(row, 0));
}

void GuidesList::dragRow(int row)
{
    const auto index = m_proxy->index(row, 0);
    if (!index.isValid() || !m_proxy->data(index, MarkerListModel::HasRangeRole).toBool()) {
        return;
    }
    if (!m_selection->isSelected(index)) {
        m_selection->setCurrentIndex(index, QItemSelectionModel::ClearAndSelect);
    }
    auto *mime = m_proxy->mimeData(m_selection->selectedIndexes());
    if (!mime->hasFormat(QStringLiteral("text/producerslist"))) {
        delete mime;
        return;
    }
    auto *drag = new QDrag(this);
    drag->setMimeData(mime);
    drag->exec(Qt::MoveAction);
}

void GuidesList::activateMarker(const QModelIndex &ix)
{
    int pos = m_proxy->data(ix, MarkerListModel::FrameRole).toInt();
    if (m_displayMode == AllMarkers) {
        QModelIndex ix2 = m_proxy->mapToSource(ix);
        QModelIndex ix3 = m_markerFilterModel->mapToSource(ix2);
        QModelIndex ix4 = m_containerProxy->mapToSource(ix3);
        auto sourceModel = ix4.model();
        if (sourceModel) {
            const MarkerListModel *markerModel = static_cast<const MarkerListModel *>(sourceModel);
            if (markerModel) {
                qDebug() << "//// MATCH FOR MODEL: " << markerModel->ownerId();
                QPoint zone;
                if (WunjoSettings::guidesSelectZone()) {
                    int out = m_proxy->data(ix, MarkerListModel::EndPosRole).toInt();
                    if (out > pos) {
                        zone = QPoint(pos, out);
                    }
                }
                pCore->bin()->selectClipById(markerModel->ownerId(), pos, zone, true);
            }
        }
    } else {
        pCore->seekMonitor(m_displayMode == TimelineMarkers ? Wunjo::ProjectMonitor : Wunjo::ClipMonitor, pos);
        if (WunjoSettings::guidesSelectZone()) {
            int out = m_proxy->data(ix, MarkerListModel::EndPosRole).toInt();
            if (out > pos) {
                pCore->setMonitorZone(m_displayMode == TimelineMarkers ? Wunjo::ProjectMonitor : Wunjo::ClipMonitor, QPoint(pos, out));
            }
        }
    }
}

void GuidesList::setClipMarkerModel(std::shared_ptr<ProjectClip> clip)
{
    if (m_displayMode == AllMarkers) {
        return;
    }
    if (auto previous = m_model.lock()) {
        if (m_displayMode == ClipMarkers && clip && previous->ownerId() == clip->clipId()) {
            return;
        }
        previous->disconnect(this);
    }
    m_displayMode = ClipMarkers;
    m_name = clip ? clip->clipName() : QString();
    m_sortModel = clip ? clip->getFilteredMarkerModel().get() : nullptr;
    m_model.reset();
    if (clip) {
        m_model = clip->getMarkerModel();
        if (auto model = m_model.lock()) {
            connect(model.get(), &MarkerListModel::categoriesChanged, this, &GuidesList::rebuildCategories);
        }
    }
    applyModel(m_sortModel);
    rebuildCategories();
    buildMissingThumbs();
}

void GuidesList::setModel(std::weak_ptr<MarkerListModel> model, std::shared_ptr<MarkerSortModel> viewModel)
{
    if (m_displayMode == AllMarkers || (m_displayMode == TimelineMarkers && viewModel.get() == m_sortModel)) {
        return;
    }
    if (auto previous = m_model.lock()) {
        previous->disconnect(this);
    }
    m_displayMode = TimelineMarkers;
    m_name.clear();
    m_uuid = QUuid();
    m_model = std::move(model);
    m_sortModel = viewModel.get();
    if (!m_lockAction) {
        m_lockAction = pCore->window()->actionCollection()->action(QStringLiteral("lock_guides"));
        if (m_lockAction) {
            connect(m_lockAction, &QAction::changed, this, &GuidesList::stateChanged);
        }
    }
    if (auto markerModel = m_model.lock()) {
        const auto clip = pCore->projectItemModel()->getClipByBinID(markerModel->ownerId());
        if (clip) {
            m_name = clip->clipName();
            m_uuid = clip->getSequenceUuid();
        }
        connect(markerModel.get(), &MarkerListModel::categoriesChanged, this, &GuidesList::rebuildCategories);
        connect(markerModel.get(), &MarkerListModel::dataChanged, this, &GuidesList::checkGuideChange);
    }
    applyModel(m_sortModel);
    rebuildCategories();
}

QVariantList GuidesList::categories(bool usedOnly) const
{
    QVariantList items;
    const auto model = m_model.lock();
    for (auto it = pCore->markerTypes.cbegin(); it != pCore->markerTypes.cend(); ++it) {
        if (!usedOnly || !model || !model->getAllMarkers(it.key()).isEmpty()) {
            items << QVariantMap{{QStringLiteral("id"), it.key()}, {QStringLiteral("name"), it->displayName},
                                 {QStringLiteral("color"), it->color}};
        }
    }
    return items;
}

void GuidesList::rebuildCategories()
{
    if (!pCore->markerTypes.isEmpty() && !pCore->markerTypes.contains(WunjoSettings::default_marker_type())) {
        WunjoSettings::setDefault_marker_type(pCore->markerTypes.firstKey());
    }
    Q_EMIT stateChanged();
}

void GuidesList::toggleCategory(int category)
{
    auto selection = m_displayMode == TimelineMarkers ? m_lastSelectedGuideCategories : m_lastSelectedMarkerCategories;
    if (category < 0) {
        selection.clear();
    } else if (!selection.removeOne(category)) {
        selection.append(category);
    }
    updateFilter(selection);
    Q_EMIT stateChanged();
}

void GuidesList::setDefaultCategory(int category)
{
    if (pCore->markerTypes.contains(category)) {
        WunjoSettings::setDefault_marker_type(category);
        Q_EMIT stateChanged();
    }
}

void GuidesList::toggleLock()
{
    if (m_lockAction) {
        m_lockAction->trigger();
    }
}

void GuidesList::setSelectZone(bool enabled)
{
    WunjoSettings::setGuidesSelectZone(enabled);
    Q_EMIT stateChanged();
}

void GuidesList::updateFilter(const QList<int> &categories)
{
    if (auto *model = activeSortModel()) {
        model->slotSetFilters(categories);
        if (m_displayMode == TimelineMarkers) {
            m_lastSelectedGuideCategories = categories;
            Q_EMIT pCore->refreshActiveGuides();
        } else {
            m_lastSelectedMarkerCategories = categories;
        }
    }
}

void GuidesList::filterView(const QString &text)
{
    m_search = text;
    if (auto *model = activeSortModel()) {
        model->slotSetFilterString(text);
        if (!text.isEmpty() && m_proxy->rowCount() > 0) {
            pick(0, false, false);
        }
        const int row = m_selection->currentIndex().row();
        if (row >= 0) {
            Q_EMIT revealRow(row);
        }
    }
    Q_EMIT stateChanged();
}

void GuidesList::sortView(int column)
{
    m_sortColumn = column;
    if (auto *model = activeSortModel()) {
        model->slotSetSortColumn(column);
    }
    Q_EMIT stateChanged();
}

void GuidesList::changeSortOrder(bool descending)
{
    m_descending = descending;
    if (auto *model = activeSortModel()) {
        model->slotSetSortOrder(descending);
    }
    Q_EMIT stateChanged();
}

void GuidesList::renameTimeline(const QUuid &uuid, const QString &name)
{
    if (m_displayMode == TimelineMarkers && m_uuid == uuid) {
        m_name = name;
        Q_EMIT stateChanged();
    }
}

void GuidesList::slotShowThumbs(bool show)
{
    WunjoSettings::setGuidesShowThumbs(show);
    buildMissingThumbs();
    Q_EMIT stateChanged();
}

void GuidesList::buildMissingThumbs()
{
    if (!WunjoSettings::guidesShowThumbs()) {
        return;
    };
    if (m_displayMode == ClipMarkers) {
        if (auto markerModel = m_model.lock()) {
            std::vector<int> positions = markerModel->getSnapPoints();
            const QString binId = markerModel->ownerId();
            std::set<int> missingFrames;
            for (auto &p : positions) {
                if (!ThumbnailCache::get()->hasThumbnail(binId, p)) {
                    missingFrames.insert(p);
                }
            }
            if (missingFrames.size() > 0) {
                // Generate missing thumbs
                CacheTask::start(ObjectId(WunjoObjectType::BinClip, binId.toInt(), QUuid()), missingFrames, this);
            }
            Q_EMIT markerModel->dataChanged(QModelIndex(), QModelIndex(), {Qt::SizeHintRole});
        }
    } else if (m_displayMode == AllMarkers) {
        auto list = pCore->bin()->getAllClipsMarkers();
        for (auto &markerModel : list) {
            std::vector<int> positions = markerModel->getSnapPoints();
            const QString binId = markerModel->ownerId();
            std::set<int> missingFrames;
            for (auto &p : positions) {
                if (!ThumbnailCache::get()->hasThumbnail(binId, p)) {
                    missingFrames.insert(p);
                }
            }
            if (missingFrames.size() > 0) {
                // Generate missing thumbs
                CacheTask::start(ObjectId(WunjoObjectType::BinClip, binId.toInt(), QUuid()), missingFrames, this);
            }
        }
        Q_EMIT m_proxy->dataChanged(QModelIndex(), QModelIndex(), {Qt::SizeHintRole});
    }
}

void GuidesList::updateJobProgress()
{
    ++m_thumbnailRevision;
    Q_EMIT stateChanged();
    if (m_displayMode == AllMarkers && m_containerProxy) {
        const auto previous = m_containerProxy->sourceModels();
        for (auto &p : previous) {
            Q_EMIT p->dataChanged(p->index(0, 0), p->index(p->rowCount() - 1, 0), {Qt::DecorationRole});
        }
    } else {
        if (auto markerModel = m_model.lock()) {
            Q_EMIT markerModel->dataChanged(markerModel->index(0), markerModel->index(markerModel->rowCount() - 1), {Qt::DecorationRole});
        }
    }
}

void GuidesList::checkGuideChange(const QModelIndex &start, const QModelIndex &, const QList<int> &roles)
{
    if (!WunjoSettings::guidesShowThumbs()) {
        return;
    }
    if (roles.contains(MarkerListModel::FrameRole)) {
        if (!m_indexesToRefresh.contains(start)) {
            m_indexesToRefresh << start;
        }
        m_markerRefreshTimer.start();
    }
}

void GuidesList::fetchMovedThumbs()
{
    if (auto markerModel = m_model.lock()) {
        std::set<int> missingFrames;
        while (!m_indexesToRefresh.isEmpty()) {
            const QModelIndex ix = m_indexesToRefresh.takeFirst();
            if (ix.isValid() && ix.model() == markerModel.get()) {
                missingFrames.insert(markerModel->data(ix, MarkerListModel::FrameRole).toInt());
            }
        }
        const QString binId = markerModel->ownerId();
        CacheTask::start(ObjectId(WunjoObjectType::BinClip, binId.toInt(), QUuid()), missingFrames, this);
    }
}

void GuidesList::rebuildThumbs()
{
    if (auto markerModel = m_model.lock()) {
        std::vector<int> framesToClear = markerModel->getSnapPoints();
        std::set<int> frames(framesToClear.begin(), framesToClear.end());
        const QString binId = markerModel->ownerId();
        ThumbnailCache::get()->invalidateThumbsForClip(binId, frames);
        CacheTask::start(ObjectId(WunjoObjectType::BinClip, binId.toInt(), QUuid()), frames, this);
    }
}

void GuidesList::markerActivated(int frame)
{
    QModelIndexList indexes = m_proxy->match(m_proxy->index(0, 0), MarkerListModel::FrameRole, frame);
    if (!indexes.isEmpty()) {
        m_anchor = indexes.first();
        m_selection->setCurrentIndex(indexes.first(), QItemSelectionModel::ClearAndSelect);
        if (m_displayMode == TimelineMarkers) {
            activateMarker(indexes.first());
        }
        Q_EMIT revealRow(indexes.first().row());
    }
}
