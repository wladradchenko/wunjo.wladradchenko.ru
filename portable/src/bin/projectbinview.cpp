/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "projectbinview.h"
#include "projectbincontrols.h"
#include "projectbinpanel.h"
#include <QEvent>

#include "abstractprojectitem.h"
#include "core.h"
#include "projectitemmodel.h"
#include "projectsortproxymodel.h"
#include "wunjosettings.h"

#include <KLocalizedString>
#include <QGuiApplication>
#include <QStyleHints>
#include <QDropEvent>
#include <QItemSelectionModel>
#include <QLocale>
#include <QMimeData>
#include <QMouseEvent>
#include <QQmlEngine>
#include <QQuickImageProvider>
#include <QQuickItem>
#include <QUuid>
#include <algorithm>
#include <utility>

namespace {
class BinThumbnailProvider final : public QQuickImageProvider
{
public:
    explicit BinThumbnailProvider(ProjectBinViewModel *model)
        : QQuickImageProvider(QQuickImageProvider::Pixmap)
        , m_model(model)
    {
    }

    QPixmap requestPixmap(const QString &key, QSize *size, const QSize &requested) override
    {
        const auto itemId = key.section(QLatin1Char('/'), 0, 0);
        const auto pixmap = m_model->iconFor(itemId).pixmap(!requested.isEmpty() ? requested : QSize(160, 90));
        if (size) {
            *size = pixmap.size();
        }
        return pixmap;
    }

private:
    ProjectBinViewModel *const m_model;
};
} // namespace

ProjectBinViewModel::ProjectBinViewModel(QObject *parent)
    : QAbstractListModel(parent)
{
}

void ProjectBinViewModel::setProxy(ProjectSortProxyModel *proxy)
{
    m_proxy = proxy;
    connect(&m_header, &ProjectBinColumns::columnsChanged, this, &ProjectBinViewModel::layoutOptionsChanged);
    connect(&m_header, &ProjectBinColumns::sortChanged, this, [this](int column, Qt::SortOrder order) {
        m_proxy->setFilterKeyColumn(column);
        m_proxy->sort(column, order);
        Q_EMIT layoutOptionsChanged();
    });
    auto *selection = proxy->selectionModel();
    connect(proxy, &ProjectSortProxyModel::filtersChanged, this, [this] {
        if (!m_sources.isEmpty()) {
            rebuild();
        }
    });
    connect(proxy, &QAbstractItemModel::rowsInserted, this, &ProjectBinViewModel::rebuild);
    connect(proxy, &QAbstractItemModel::rowsRemoved, this, &ProjectBinViewModel::rebuild);
    connect(proxy, &QAbstractItemModel::rowsMoved, this, &ProjectBinViewModel::rebuild);
    connect(proxy, &QAbstractItemModel::layoutChanged, this, &ProjectBinViewModel::rebuild);
    connect(proxy, &QAbstractItemModel::modelReset, this, &ProjectBinViewModel::rebuild);
    connect(proxy, &QAbstractItemModel::dataChanged, this, [this](const QModelIndex &first, const QModelIndex &last) {
        for (int row = first.row(); row <= last.row(); ++row) {
            const int visible = rowForIndex(first.sibling(row, Name));
            if (visible >= 0) {
                const auto changed = index(visible, 0);
                Q_EMIT dataChanged(changed, changed);
            }
        }
    });
    connect(selection, &QItemSelectionModel::selectionChanged, this, &ProjectBinViewModel::updateSelection);
    connect(selection, &QItemSelectionModel::currentChanged, this, &ProjectBinViewModel::currentRowChanged);
    rebuild();
}

void ProjectBinViewModel::setRoot(const QModelIndex &index)
{
    if (m_root != index) {
        m_root = index;
        rebuild();
    }
}

void ProjectBinViewModel::setGrid(bool grid)
{
    m_grid = grid;
    Q_EMIT layoutOptionsChanged();
    rebuild();
}

void ProjectBinViewModel::setThumbnailSize(QSize size)
{
    m_thumbnailSize = size;
    Q_EMIT layoutOptionsChanged();
}

QModelIndex ProjectBinViewModel::root() const
{
    return m_root;
}

QModelIndex ProjectBinViewModel::modelIndex(int row, int column) const
{
    return row >= 0 && row < m_rows.size() ? m_rows.at(row).index.sibling(m_rows.at(row).index.row(), column) : QModelIndex();
}

int ProjectBinViewModel::rowForIndex(const QModelIndex &index) const
{
    return index.isValid() ? m_rowNumber.value(index.siblingAtColumn(Name), -1) : -1;
}

void ProjectBinViewModel::revealAncestors(const QModelIndex &index)
{
    if (m_grid) {
        return;
    }
    const auto previousSize = m_expanded.size();
    for (auto folder = index.parent(); folder.isValid() && folder != m_root; folder = folder.parent()) {
        m_expanded.insert(folder.data(AbstractProjectItem::DataId).toString());
    }
    if (m_expanded.size() != previousSize) {
        rebuild();
    }
}

bool ProjectBinViewModel::isExpanded(const QModelIndex &index) const
{
    return m_expanded.contains(index.data(AbstractProjectItem::DataId).toString());
}

void ProjectBinViewModel::setExpanded(const QModelIndex &index, bool expanded)
{
    if (!index.isValid() || expanded == isExpanded(index)) {
        return;
    }
    if (expanded) {
        m_expanded.insert(index.data(AbstractProjectItem::DataId).toString());
    } else {
        m_expanded.remove(index.data(AbstractProjectItem::DataId).toString());
    }
    rebuild();
}

void ProjectBinViewModel::expandAll()
{
    if (!m_proxy) {
        return;
    }
    QList<QModelIndex> parents{m_root};
    while (!parents.isEmpty()) {
        const auto parent = parents.takeLast();
        for (int row = 0; row < m_proxy->rowCount(parent); ++row) {
            const auto child = m_proxy->index(row, Name, parent);
            if (m_proxy->hasChildren(child)) {
                m_expanded.insert(child.data(AbstractProjectItem::DataId).toString());
                parents.append(child);
            }
        }
    }
    rebuild();
}

void ProjectBinViewModel::collapseAll()
{
    m_expanded.clear();
    rebuild();
}

void ProjectBinViewModel::setProviderName(QString name)
{
    m_providerName = std::move(name);
}

QIcon ProjectBinViewModel::iconFor(const QString &itemId) const
{
    const auto item = pCore->projectItemModel()->getItemByBinId(itemId);
    if (item && item->itemType() == AbstractProjectItem::FolderItem) {
        return QIcon::fromTheme(item->getData(AbstractProjectItem::SequenceFolder).toBool() ? QStringLiteral("folder-yellow") : QStringLiteral("folder"));
    }
    return item ? item->icon() : QIcon();
}

int ProjectBinViewModel::rowCount(const QModelIndex &parent) const
{
    return parent.isValid() ? 0 : m_rows.size();
}

QVariant ProjectBinViewModel::data(const QModelIndex &index, int role) const
{
    if (!checkIndex(index, CheckIndexOption::IndexIsValid)) {
        return {};
    }
    using Type = AbstractProjectItem;
    const auto &entry = m_rows.at(index.row());
    if (role == MotionId) {
        return entry.sceneId;
    }
    if (!entry.sceneId.isEmpty()) {
        const auto source = m_sources.value(entry.sceneId);
        switch (role) {
        case Label: return source.value(QStringLiteral("name"));
        case Thumbnail: return source.value(QStringLiteral("thumbnail")).toUrl();
        case Duration: return source.value(QStringLiteral("duration")).toString();
        case Selected: return entry.sceneId == m_currentMotion;
        case Info: return i18n("Double-click to edit or drag to a video track to render.");
        case Details: return QVariantMap{{QStringLiteral("date"), QString()}, {QStringLiteral("description"), QString()}};
        case Usage:
        case Overlay: return QString();
        case TagColors: return QStringList();
        case Progress: return -1;
        case Depth:
        case RatingValue: return 0;
        default: return false;
        }
    }
    const QModelIndex item = entry.index;
    switch (role) {
    case Label:
        return item.data(Type::DataName).toString();
    case Thumbnail: {
        const auto icon = iconFor(item.data(Type::DataId).toString());
        return icon.isNull() ? QUrl() : QUrl(QStringLiteral("image://%1/%2/%3").arg(m_providerName, item.data(Type::DataId).toString()).arg(icon.cacheKey()));
    }
    case Duration: return item.data(Type::DataDuration).toString();
    case Depth: return entry.depth;
    case Folder: return item.data(Type::ItemTypeRole).toInt() == Type::FolderItem;
    case Expanded: return isExpanded(item);
    case HasChildren: return m_proxy->hasChildren(item);
    case Selected: return m_proxy->selectionModel()->isSelected(item);
    case Details: return QVariantMap{{QStringLiteral("date"), QLocale().toString(item.siblingAtColumn(Date).data().toDateTime(), QLocale::ShortFormat)},
                                    {QStringLiteral("description"), item.siblingAtColumn(Description).data()}};
    case TagColors: return item.data(Type::DataTag).toString().split(QLatin1Char(';'), Qt::SkipEmptyParts);
    case Usage: return item.data(Type::UsageCount).toString();
    case Info: return item.data(Type::ClipToolTip).toString();
    case RatingValue: return item.data(Type::DataRating).toInt();
    case AudioVideo: return item.data(Type::ClipHasAudioAndVideo).toBool();
    case AudioUsed: return item.data(Type::AudioUsed).toBool();
    case VideoUsed: return item.data(Type::VideoUsed).toBool();
    case Overlay: return item.data(Type::IconOverlay).toString();
    case Progress: {
        const auto status = item.data(Type::JobStatus).value<TaskManagerStatus>();
        return status == TaskManagerStatus::Pending || status == TaskManagerStatus::Running ? item.data(Type::JobProgress) : -1;
    }
    case ProxyClip: {
        const int status = item.data(Type::ClipStatus).toInt();
        return status == FileStatus::StatusProxy || status == FileStatus::StatusProxyOnly;
    }
    case Missing: return item.data(Type::ClipStatus).toInt() == FileStatus::StatusMissing;
    case Waiting: return item.data(Type::ClipStatus).toInt() == FileStatus::StatusWaiting;
    case Ready: return bool(m_proxy->flags(item) & Qt::ItemIsDragEnabled);
    default: return {};
    }
}

QHash<int, QByteArray> ProjectBinViewModel::roleNames() const
{
    return {{Label, "label"}, {Thumbnail, "thumbnail"}, {Duration, "duration"}, {Depth, "depth"}, {Folder, "folder"},
            {Expanded, "opened"}, {HasChildren, "hasChildren"}, {Selected, "selected"}, {Details, "details"},
            {TagColors, "tagColors"}, {Usage, "usage"}, {Info, "info"}, {RatingValue, "ratingValue"}, {AudioVideo, "audioVideo"},
            {AudioUsed, "audioUsed"}, {VideoUsed, "videoUsed"}, {Overlay, "overlay"}, {Progress, "jobProgress"},
            {ProxyClip, "proxyClip"}, {Missing, "missing"}, {Waiting, "waiting"}, {Ready, "ready"}, {MotionId, "motionId"}};
}

QVariantList ProjectBinViewModel::columns() const
{
    QVariantList result;
    if (!m_proxy) {
        return result;
    }
    for (const int column : {Name, Date, Description, Rating}) {
        if (m_header.isVisible(column)) {
            result.append(QVariantMap{{QStringLiteral("id"), column}, {QStringLiteral("width"), m_header.width(column)},
                                      {QStringLiteral("title"), m_proxy->headerData(column, Qt::Horizontal)},
                                      {QStringLiteral("sorted"), m_header.sortColumn() == column},
                                      {QStringLiteral("descending"), m_header.sortOrder() == Qt::DescendingOrder}});
        }
    }
    return result;
}

void ProjectBinViewModel::setMotionSources(const QVariantList &sources)
{
    QMap<QString, QVariantMap> next;
    for (const auto &value : sources) {
        const auto source = value.toMap();
        next.insert(source.value(QStringLiteral("scene_id")).toString(), source);
    }
    if (next == m_sources) {
        return;
    }
    // A new preview frame should not interrupt selection, scrolling or a drag.
    const bool sameRows = next.size() == m_sources.size() && std::all_of(next.keyBegin(), next.keyEnd(), [&](const QString &id) {
        return m_sources.value(id).value(QStringLiteral("name")) == next.value(id).value(QStringLiteral("name"));
    });
    m_sources.swap(next);
    if (!sameRows) {
        rebuild();
        return;
    }
    for (auto it = m_motionRows.cbegin(); it != m_motionRows.cend(); ++it) {
        if (next.value(it.key()) != m_sources.value(it.key())) {
            const auto changed = index(it.value(), 0);
            Q_EMIT dataChanged(changed, changed, {Thumbnail, Duration});
        }
    }
    Q_EMIT currentRowChanged();
}

QString ProjectBinViewModel::motionId(int row) const
{
    return row >= 0 && row < m_rows.size() ? m_rows.at(row).sceneId : QString();
}

QVariantMap ProjectBinViewModel::currentMotion() const
{
    return m_sources.value(m_currentMotion);
}

int ProjectBinViewModel::currentRow() const
{
    if (!m_currentMotion.isEmpty()) {
        return m_motionRows.value(m_currentMotion, -1);
    }
    return m_proxy ? rowForIndex(m_proxy->selectionModel()->currentIndex()) : -1;
}

int ProjectBinViewModel::parentRow(int row) const
{
    return rowForIndex(modelIndex(row).parent());
}

void ProjectBinViewModel::selectScene(const QString &sceneId, const QString &binId)
{
    if (!m_proxy || sceneId == m_currentMotion) {
        return;
    }
    if (m_motionRows.contains(sceneId)) {
        m_proxy->selectionModel()->clear();
        m_selectionAnchor = QModelIndex();
        m_currentMotion = sceneId;
        updateSelection();
    } else if (!binId.isEmpty()) {
        for (int row = 0; row < m_rows.size(); ++row) {
            if (m_rows.at(row).index.data(AbstractProjectItem::DataId).toString() == binId) {
                if (row != currentRow()) {
                    select(row, Qt::NoModifier);
                }
                break;
            }
        }
    }
}

void ProjectBinViewModel::select(int row, int modifiers)
{
    if (!m_proxy) {
        return;
    }
    auto *selection = m_proxy->selectionModel();
    const auto item = modelIndex(row);
    if (!item.isValid()) {
        const auto sceneId = motionId(row);
        if (sceneId.isEmpty()) {
            selection->clear();
            m_selectionAnchor = QModelIndex();
            m_currentMotion.clear();
            updateSelection();
        } else {
            selectScene(sceneId, {});
            Q_EMIT motionPreviewRequested(sceneId);
        }
        return;
    }
    const int anchor = rowForIndex(m_selectionAnchor);
    if ((modifiers & Qt::ShiftModifier) && anchor >= 0) {
        QItemSelection range;
        for (int i = qMin(anchor, row); i <= qMax(anchor, row); ++i) {
            const auto entry = modelIndex(i);
            if (entry.isValid()) {
                range.select(entry, entry);
            }
        }
        const auto command = modifiers & Qt::ControlModifier ? QItemSelectionModel::Select : QItemSelectionModel::ClearAndSelect;
        selection->setCurrentIndex(item, QItemSelectionModel::NoUpdate);
        selection->select(range, command | QItemSelectionModel::Rows);
    } else {
        m_selectionAnchor = item;
        const auto flag = (modifiers & Qt::ControlModifier) ? QItemSelectionModel::Toggle : QItemSelectionModel::ClearAndSelect;
        selection->setCurrentIndex(item, flag | QItemSelectionModel::Rows);
    }
}

void ProjectBinViewModel::toggleExpanded(int row, bool all)
{
    const auto entry = modelIndex(row);
    const bool open = !isExpanded(entry);
    if (all) {
        open ? expandAll() : collapseAll();
    } else {
        setExpanded(entry, open);
    }
}

void ProjectBinViewModel::trackEditor(const QModelIndex &index)
{
    m_editIndex = index;
}

void ProjectBinViewModel::commitEdit(const QString &name)
{
    const QModelIndex entry = m_editIndex;
    m_editIndex = QModelIndex();
    if (entry.isValid() && (m_proxy->flags(entry) & Qt::ItemIsEditable)) {
        m_proxy->setData(entry, name, Qt::EditRole);
    }
}

void ProjectBinViewModel::setRating(int row, int stars)
{
    const auto entry = modelIndex(row, Rating);
    if (entry.isValid()) {
        Q_EMIT m_proxy->updateRating(entry, 2 * qBound(0, stars, 5));
    }
}

void ProjectBinViewModel::resizeColumn(int column, int width)
{
    m_header.resize(column, width);
}

void ProjectBinViewModel::sortBy(int column)
{
    const bool descend = m_header.sortColumn() == column && m_header.sortOrder() == Qt::AscendingOrder;
    m_header.setSort(column, descend ? Qt::DescendingOrder : Qt::AscendingOrder);
}

void ProjectBinViewModel::rebuild()
{
    beginResetModel();
    m_rows.clear();
    m_rowNumber.clear();
    m_motionRows.clear();
    if (m_proxy) {
        appendRows(m_root, 0);
    }
    if (!m_motionRows.contains(m_currentMotion)) {
        m_currentMotion.clear();
    }
    endResetModel();
    Q_EMIT currentRowChanged();
}

void ProjectBinViewModel::appendRows(const QModelIndex &parent, int depth)
{
    // Merge unrendered compositions into the root without inventing MLT clip IDs.
    QStringList pending;
    const auto name = [this](const QString &id) { return m_sources.value(id).value(QStringLiteral("name")).toString(); };
    if (!parent.isValid()) {
        for (auto it = m_sources.keyBegin(); it != m_sources.keyEnd(); ++it) {
            const auto &id = *it;
            if (m_proxy->acceptsMotionSource(name(id))) {
                pending.append(id);
            }
        }
        std::stable_sort(pending.begin(), pending.end(), [&](const auto &a, const auto &b) { return m_proxy->nameBefore(name(a), name(b)); });
    }
    const auto appendMotion = [&] {
        const auto id = pending.takeFirst();
        m_motionRows.insert(id, m_rows.size());
        m_rows.append({{}, 0, id});
    };
    const int count = m_proxy->rowCount(parent);
    for (int row = 0; row < count; ++row) {
        const auto child = m_proxy->index(row, Name, parent);
        if (!pending.isEmpty() && m_proxy->sortColumn() == Name && child.data(AbstractProjectItem::ItemTypeRole).toInt() != AbstractProjectItem::FolderItem) {
            const auto label = child.data().toString();
            while (!pending.isEmpty() && m_proxy->nameBefore(name(pending.first()), label)) {
                appendMotion();
            }
        }
        m_rowNumber.insert(child, m_rows.size());
        m_rows.append({child, depth, {}});
        if (!m_grid && isExpanded(child)) {
            appendRows(child, depth + 1);
        }
    }
    while (!pending.isEmpty()) {
        appendMotion();
    }
}

void ProjectBinViewModel::updateSelection()
{
    if (m_proxy->selectionModel()->hasSelection()) {
        m_currentMotion.clear();
    }
    if (!m_rows.isEmpty()) {
        Q_EMIT dataChanged(index(0, 0), index(m_rows.size() - 1, 0), {Selected});
    }
    Q_EMIT currentRowChanged();
}

ProjectBinView::ProjectBinView(bool grid, ProjectBinPanel *panel)
    : QuickPanel(Core::sharedQmlEngine(), panel->viewport())
    , m_viewModel(new ProjectBinViewModel(this))
    , m_panel(panel)
    , m_grid(grid)
    , m_providerName(QStringLiteral("project-bin-%1").arg(QUuid::createUuid().toString(QUuid::WithoutBraces)))
{
    setParent(panel);
    m_viewModel->setGrid(m_grid);
    m_viewModel->setProviderName(m_providerName);
    engine()->addImageProvider(m_providerName, new BinThumbnailProvider(m_viewModel));
}

ProjectBinView::~ProjectBinView()
{
    unload();
    engine()->removeImageProvider(m_providerName);
}

void ProjectBinView::setProjectModel(ProjectSortProxyModel *model)
{
    m_model = model;
    m_viewModel->setProxy(model);
    connect(m_panel->controls(), &ProjectBinControls::searchTextChanged, this, &ProjectBinView::applySearch);
    connect(m_panel->controls(), &ProjectBinControls::mediaTypeChanged, this, &ProjectBinView::applyMediaTypeFilter);
    setInitialProperties({{QStringLiteral("entries"), QVariant::fromValue(m_viewModel)}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("ProjectBinViewport"));
    if (auto *view = rootObject()) {
        view->setFlag(QQuickItem::ItemAcceptsDrops);
    }
    m_panel->rootObject()->setProperty("entries", QVariant::fromValue(m_viewModel));
    applySearch();
    applyMediaTypeFilter();
}

void ProjectBinView::applySearch()
{
    const auto search = m_panel->controls()->searchText();
    m_model->slotSetSearchString(search);
    if (search.isEmpty()) {
        const auto current = m_model->selectionModel()->currentIndex();
        if (current.isValid()) {
            scrollTo(current);
        }
    } else if (!m_grid) {
        expandAll();
    }
}

void ProjectBinView::applyMediaTypeFilter()
{
    if (!m_model) {
        return;
    }
    switch (m_panel->controls()->mediaType()) {
    case ProjectBinControls::Video:
        m_model->slotSetTypeFilters({ClipType::AV, ClipType::Video, ClipType::Playlist, ClipType::Timeline, ClipType::SlideShow, ClipType::Animation});
        break;
    case ProjectBinControls::Image:
        m_model->slotSetTypeFilters({ClipType::Image});
        break;
    case ProjectBinControls::Audio:
        m_model->slotSetTypeFilters({ClipType::Audio});
        break;
    case ProjectBinControls::All:
        m_model->slotSetTypeFilters({});
        break;
    }
}

void ProjectBinView::setIconSize(QSize size)
{
    m_iconSize = size;
    m_viewModel->setThumbnailSize(size);
}

QSize ProjectBinView::iconSize() const { return m_iconSize; }
ProjectBinColumns *ProjectBinView::header() const { return m_viewModel->header(); }
QModelIndex ProjectBinView::rootIndex() const { return m_viewModel->root(); }
void ProjectBinView::setRootIndex(const QModelIndex &index) { m_viewModel->setRoot(index); }

QVariant ProjectBinView::invoke(const char *method, const QVariant &argument, const QVariant &second) const
{
    QVariant result;
    if (auto *root = rootObject()) {
        if (second.isValid()) {
            QMetaObject::invokeMethod(root, method, Qt::DirectConnection, Q_RETURN_ARG(QVariant, result), Q_ARG(QVariant, argument), Q_ARG(QVariant, second));
        } else {
            QMetaObject::invokeMethod(root, method, Qt::DirectConnection, Q_RETURN_ARG(QVariant, result), Q_ARG(QVariant, argument));
        }
    }
    return result;
}

QModelIndex ProjectBinView::indexAt(const QPoint &pos) const
{
    const auto hit = invoke("hit", pos).toList();
    return hit.size() == 2 ? m_viewModel->modelIndex(hit.at(0).toInt(), hit.at(1).toInt()) : QModelIndex();
}

QString ProjectBinView::motionAt(const QPoint &pos) const
{
    const auto hit = invoke("hit", pos).toList();
    return hit.isEmpty() ? QString() : m_viewModel->motionId(hit.first().toInt());
}

QRect ProjectBinView::visualRect(const QModelIndex &index) const
{
    return invoke("rowRect", m_viewModel->rowForIndex(index), index.column()).toRect();
}

bool ProjectBinView::inViewport(const QPoint &pos) const
{
    return invoke("inViewport", pos).toBool();
}

bool ProjectBinView::isEditing() const
{
    const auto *root = rootObject();
    return root && root->property("editRow").toInt() >= 0;
}

void ProjectBinView::setHasMedia(bool hasMedia)
{
    m_panel->rootObject()->setProperty("hasMedia", hasMedia);
    if (auto *root = rootObject()) {
        root->setProperty("hasMedia", hasMedia);
    }
}

void ProjectBinView::scrollTo(const QModelIndex &index)
{
    m_viewModel->revealAncestors(index);
    const int row = m_viewModel->rowForIndex(index);
    if (row >= 0) {
        invoke("showRow", row);
    }
}

void ProjectBinView::setCurrentIndex(const QModelIndex &index)
{
    m_model->selectionModel()->setCurrentIndex(index, QItemSelectionModel::ClearAndSelect | QItemSelectionModel::Rows);
}

void ProjectBinView::edit(const QModelIndex &index)
{
    if (index.isValid() && (m_model->flags(index) & Qt::ItemIsEditable)) {
        const int row = m_viewModel->rowForIndex(index);
        if (row >= 0) {
            focusPanel(Qt::OtherFocusReason);
            m_viewModel->trackEditor(index);
            invoke("beginEdit", row, index.column());
        }
    }
}

bool ProjectBinView::isExpanded(const QModelIndex &index) const { return m_viewModel->isExpanded(index); }
void ProjectBinView::setExpanded(const QModelIndex &index, bool expanded) { m_viewModel->setExpanded(index, expanded); }
void ProjectBinView::expand(const QModelIndex &index) { setExpanded(index, true); }
void ProjectBinView::collapse(const QModelIndex &index) { setExpanded(index, false); }
void ProjectBinView::expandAll() { m_viewModel->expandAll(); }
void ProjectBinView::collapseAll() { m_viewModel->collapseAll(); }

void ProjectBinView::focusInEvent(QFocusEvent *event)
{
    if (event->reason() == Qt::MouseFocusReason || event->reason() == Qt::ActiveWindowFocusReason) {
        Q_EMIT focusView();
    }
}

void ProjectBinView::leaveEvent(QEvent *)
{
    endHover();
    pCore->setWidgetKeyBinding();
}

void ProjectBinView::mousePressEvent(QMouseEvent *event)
{
    m_dragCandidate = QModelIndex();
    if (isEditing()) {
        return;
    }
    const auto position = rootObject()->mapFromScene(event->position()).toPoint();
    const auto index = indexAt(position);
    const auto source = index.siblingAtColumn(0);
    const auto row = m_viewModel->rowForIndex(source);
    auto *selection = m_model ? m_model->selectionModel() : nullptr;
    if (selection && event->button() == Qt::RightButton && source.isValid() && !selection->isSelected(source)) {
        m_viewModel->select(row, Qt::NoModifier);
    }
    if (selection && event->button() == Qt::LeftButton && !source.isValid() && event->modifiers() == Qt::NoModifier && inViewport(position)) {
        // A click in unused space clears the source and its properties. Scroll
        // bars and column headers are outside the view's content area.
        if (motionAt(position).isEmpty()) {
            m_viewModel->select(-1, Qt::NoModifier);
        }
        return;
    }
    if (selection && event->button() == Qt::LeftButton && source.isValid()) {
        // Let QML handle the disclosure triangle before starting a clip drag.
        if (!invoke("overDisclosure", position).toBool()) {
            m_dragStart = position;
            m_dragCandidate = source;
        }
    }
}

void ProjectBinView::mouseReleaseEvent(QMouseEvent *event)
{
    const QModelIndex pressed = std::exchange(m_dragCandidate, QPersistentModelIndex());
    if (event->button() == Qt::LeftButton && pressed.isValid()) {
        const auto item = indexAt(rootObject()->mapFromScene(event->position()).toPoint());
        if (item.siblingAtColumn(0) == pressed) {
            Q_EMIT itemClicked(item);
        }
    }
}

void ProjectBinView::mouseMoveEvent(QMouseEvent *event)
{
    if ((event->buttons() & Qt::LeftButton) && m_dragCandidate.isValid() &&
        (rootObject()->mapFromScene(event->position()).toPoint() - m_dragStart).manhattanLength() > QGuiApplication::styleHints()->startDragDistance()) {
        // Ordinary taps belong to the QML delegate. Commit a drag only once
        // the gesture crosses the threshold, preserving an existing selection.
        const QModelIndex source = std::exchange(m_dragCandidate, QPersistentModelIndex());
        auto *selection = m_model->selectionModel();
        if (!selection->isSelected(source)) {
            m_viewModel->select(m_viewModel->rowForIndex(source), event->modifiers());
        }
        QModelIndexList indexes = selection->selectedRows();
        indexes.removeOne(source);
        indexes.prepend(source);
        const auto mode = invoke("mediaDragMode", m_dragStart).toInt();
        pCore->projectItemModel()->setDragType(mode == 1 ? PlaylistState::AudioOnly : mode == 2 ? PlaylistState::VideoOnly : PlaylistState::Disabled);
        Q_EMIT performDrag(indexes);
        event->accept();
        return;
    }
    if (!event->buttons()) {
        updateHover(event);
    }
}

void ProjectBinView::endHover()
{
    if (m_hoveredIndex.isValid()) {
        const QModelIndex previous = m_hoveredIndex;
        m_hoveredIndex = QModelIndex();
        Q_EMIT displayBinFrame(previous, -1);
    }
}

void ProjectBinView::updateHover(QMouseEvent *event)
{
    const auto position = rootObject()->mapFromScene(event->position()).toPoint();
    const auto index = indexAt(position).siblingAtColumn(0);
    if (!index.isValid()) {
        endHover();
        pCore->setWidgetKeyBinding(motionAt(position).isEmpty() ? i18n("<b>Double click</b> to add a file to the project")
                                                               : i18n("Double-click to edit or drag to a video track to render."));
        return;
    }
    if (!WunjoSettings::hoverPreview()) {
        endHover();
        pCore->setWidgetKeyBinding(i18n("<b>F2</b> to rename selected item"));
        return;
    }
    if (m_hoveredIndex != index) {
        endHover();
    }
    const auto frameFraction = invoke("thumbnailPosition", position);
    if (frameFraction.isValid() && frameFraction.toDouble() >= 0.0) {
        m_hoveredIndex = index;
        const auto frame = int(frameFraction.toDouble() * 100);
        Q_EMIT displayBinFrame(index, frame, event->modifiers() & Qt::ShiftModifier);
    } else {
        endHover();
    }
    pCore->setWidgetKeyBinding(i18n("<b>Shift+seek</b> over thumbnail to set default thumbnail, <b>F2</b> to rename selected item"));
}

bool ProjectBinView::acceptDrop(QDropEvent *event) const
{
    const auto *mime = event->mimeData();
    if (!m_model || !mime) {
        return false;
    }
    if (mime->hasUrls()) {
        // Import references to the files. A move would let the file manager delete the originals.
        if (!event->possibleActions().testFlag(Qt::CopyAction)) {
            return false;
        }
        event->setDropAction(Qt::CopyAction);
        event->accept();
    } else {
        const auto types = m_model->mimeTypes();
        if (std::none_of(types.begin(), types.end(), [mime](const QString &type) { return mime->hasFormat(type); })) {
            return false;
        }
        event->acceptProposedAction();
    }
    return event->isAccepted();
}

bool ProjectBinView::handlePanelEvent(QEvent *event)
{
    // Qt Quick delivers drag events directly to the accepting item, in its local coordinates.
    switch (event->type()) {
    case QEvent::DragEnter:
    case QEvent::DragMove: {
        auto *drag = static_cast<QDropEvent *>(event);
        if (acceptDrop(drag)) {
            invoke("dragPosition", drag->position());
        } else {
            rootObject()->setProperty("dropRow", -2);
            drag->ignore();
        }
        return true;
    }
    case QEvent::DragLeave:
        rootObject()->setProperty("dropRow", -2);
        event->accept();
        return true;
    case QEvent::Drop:
        rootObject()->setProperty("dropRow", -2);
        dropEvent(static_cast<QDropEvent *>(event));
        return true;
    default:
        return false;
    }
}

void ProjectBinView::dropEvent(QDropEvent *event)
{
    auto project = pCore->projectItemModel();
    project->dropBinSource.clear();
    if (!acceptDrop(event)) {
        event->ignore();
        return;
    }
    auto target = indexAt(event->position().toPoint());
    const auto *mime = event->mimeData();
    const auto producers = mime->data(QStringLiteral("text/producerslist"));
    if (!producers.isEmpty() && !producers.contains('/')) {
        if (m_grid && !target.isValid() && mime->data(QStringLiteral("text/rootId")) == rootIndex().data(AbstractProjectItem::DataId).toByteArray()) {
            event->ignore();
            return;
        }
        project->dropBinSource = m_panel->dockName();
    }
    if (!target.isValid()) {
        target = rootIndex();
    }
    event->setAccepted(m_model->dropMimeData(mime, event->dropAction(), -1, -1, target.siblingAtColumn(0)));
}

bool ProjectBinView::forwardEvent(QEvent *event)
{
    switch (event->type()) {
    case QEvent::FocusIn:
        focusInEvent(static_cast<QFocusEvent *>(event));
        return false;
    case QEvent::Leave:
        leaveEvent(static_cast<QEvent *>(event));
        return false;
    case QEvent::MouseButtonPress:
        mousePressEvent(static_cast<QMouseEvent *>(event));
        return false;
    case QEvent::MouseButtonRelease:
        mouseReleaseEvent(static_cast<QMouseEvent *>(event));
        return false;
    case QEvent::MouseMove:
        event->ignore();
        mouseMoveEvent(static_cast<QMouseEvent *>(event));
        return event->isAccepted();
    default:
        break;
    }
    return false;
}
