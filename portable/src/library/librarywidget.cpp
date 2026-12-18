/*
    SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>
    This file is part of Wunjo. See www.wunjo.online.

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "librarywidget.h"
#include <QEvent>
#include "bin/mediabrowsermodel.h"
#include "core.h"
#include "project/projectmanager.h"
#include "theme.h"
#include "wunjosettings.h"

#include <KDirLister>
#include <KDirModel>
#include <KDirSortFilterProxyModel>
#include <KIO/CopyJob>
#include <KIO/PreviewJob>
#include <KJobWindows>
#include <KLocalizedString>

#include <QAction>
#include <QDrag>
#include <QDropEvent>
#include <QFile>
#include <QFileInfo>
#include <QIcon>
#include <QMimeData>
#include <QPainter>
#include <QQmlEngine>
#include <QQuickImageProvider>
#include <QQuickItem>
#include <QStandardPaths>
#include <QUuid>

#include <utility>

namespace {
class LibraryImages final : public QQuickImageProvider
{
public:
    explicit LibraryImages(LibraryWidget *library)
        : QQuickImageProvider(QQuickImageProvider::Pixmap)
        , m_library(library)
    {
    }

    QPixmap requestPixmap(const QString &key, QSize *size, const QSize &requestedSize) override
    {
        const auto image = m_library->itemPixmap(key, requestedSize);
        if (size) {
            *size = image.size();
        }
        return image;
    }

private:
    LibraryWidget *const m_library;
};

bool validName(const QString &name)
{
    return !name.trimmed().isEmpty() && name != QLatin1String(".") && name != QLatin1String("..") && QFileInfo(name).fileName() == name;
}

bool isPlaylist(const QFileInfo &file)
{
    const auto suffix = file.suffix().toLower();
    return suffix == QLatin1String("mlt") || suffix == QLatin1String("wmproj");
}

QIcon libraryIcon(const KFileItem &file)
{
    if (file.isDir()) {
        return QIcon::fromTheme(QStringLiteral("folder"));
    }
    if (isPlaylist(QFileInfo(file.localPath()))) {
        return QIcon::fromTheme(QStringLiteral("video-mlt-playlist"));
    }
    const auto mimeType = file.mimetype();
    if (mimeType.startsWith(QLatin1String("audio/"))) {
        return QIcon::fromTheme(QStringLiteral("audio-x-generic"));
    }
    if (mimeType.startsWith(QLatin1String("video/"))) {
        return QIcon::fromTheme(QStringLiteral("video-x-generic"));
    }
    if (mimeType.startsWith(QLatin1String("image/"))) {
        return QIcon::fromTheme(QStringLiteral("image-x-generic"));
    }
    return QIcon::fromTheme(QStringLiteral("file"));
}
} // namespace

LibraryWidget::LibraryWidget(ProjectManager *manager, QObject *parent)
    : QuickPanel(Core::sharedQmlEngine(), parent)
    , m_manager(manager)
    , m_model(new MediaBrowserModel(this))
    , m_imageProvider(QStringLiteral("library-") + QUuid::createUuid().toString(QUuid::WithoutBraces))
{

    m_model->setTreeMode(true);
    m_model->sorting()->setSortFoldersFirst(false);
    m_model->sorting()->sort(KDirModel::Name);
    connect(m_model, &MediaBrowserModel::selectionChanged, this, &LibraryWidget::stateChanged);
    connect(m_model, &MediaBrowserModel::currentRowChanged, this, &LibraryWidget::currentRowChanged);
    connect(WunjoTheme::instance(), &WunjoTheme::themeChanged, m_model, &MediaBrowserModel::refreshIcons);
    auto *lister = m_model->directory()->dirLister();
    lister->setAutoUpdate(true);
    connect(lister, &KCoreDirLister::itemsDeleted, this, [this](const KFileItemList &files) {
        for (const auto &file : files) {
            m_thumbnails.remove(file.url());
            m_requestedThumbnails.remove(file.url());
        }
    });

    m_messageTimer.setSingleShot(true);
    m_messageTimer.setInterval(4000);
    connect(&m_messageTimer, &QTimer::timeout, this, [this] {
        if (m_available) {
            m_message.clear();
            Q_EMIT stateChanged();
        }
    });
    connect(this, &LibraryWidget::enableAddSelection, this, [this](bool enabled) {
        m_timelineSelection = enabled;
        updateSaveAction();
        Q_EMIT stateChanged();
    });

    loadPath(false);
    engine()->addImageProvider(m_imageProvider, new LibraryImages(this));
    setInitialProperties({{QStringLiteral("library"), QVariant::fromValue(this)}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("LibraryPanel"));
    if (rootObject()) {
        rootObject()->setFlag(QQuickItem::ItemAcceptsDrops);
    }
    connect(this, &QuickPanel::panelVisibilityChanged, this, [this](bool visible) {
        if (visible) {
            m_model->refreshIcons();
        }
    });
}

LibraryWidget::~LibraryWidget()
{
    stopThumbnails();
    engine()->removeImageProvider(m_imageProvider);
}

void LibraryWidget::setupActions()
{
    m_saveAction = new QAction(QIcon::fromTheme(QStringLiteral("bookmark-new")), i18n("Add Timeline Selection to Library"), this);
    m_saveAction->setWhatsThis(xi18nc("@info:whatsthis", "Adds the clip(s) currently selected in the timeline to the library. Note that the paths to images, "
                                                       "video and audio files are saved as absolute paths."));
    connect(m_saveAction, &QAction::triggered, this, &LibraryWidget::slotAddToLibrary);
    pCore->addActionToCollection(QStringLiteral("send_library"), m_saveAction);
    updateSaveAction();
}

void LibraryWidget::updateSaveAction()
{
    if (m_saveAction) {
        m_saveAction->setEnabled(m_available && m_timelineSelection);
    }
}

QAbstractItemModel *LibraryWidget::entries() const
{
    return m_model;
}

QString LibraryWidget::imagePrefix() const
{
    return QStringLiteral("image://") + m_imageProvider + QLatin1Char('/');
}

QVariantMap LibraryWidget::state() const
{
    int progress = -1;
    if (!m_transfers.isEmpty()) {
        int sum = 0;
        for (const int percent : m_transfers) {
            sum += percent;
        }
        progress = sum / m_transfers.size();
    }
    const auto current = m_model->currentUrl();
    return {{QStringLiteral("available"), m_available},
            {QStringLiteral("canSave"), m_available && m_timelineSelection},
            {QStringLiteral("hasSelection"), !current.isEmpty()},
            {QStringLiteral("selectionName"), current.fileName()},
            {QStringLiteral("message"), m_message},
            {QStringLiteral("warning"), m_warning},
            {QStringLiteral("progress"), progress}};
}

void LibraryWidget::loadPath(bool announce)
{
    stopThumbnails();
    m_thumbnails.clear();
    m_model->clear();
    m_pendingDelete.clear();

    const QString defaultPath = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + QStringLiteral("/library");
    const bool custom = !WunjoSettings::librarytodefaultfolder() && !WunjoSettings::libraryfolder().isEmpty();
    const QString path = custom ? WunjoSettings::libraryfolder() : defaultPath;
    const auto writable = [](const QString &path) {
        const QFileInfo info(path);
        return info.isDir() && info.isWritable();
    };
    m_directory = QDir(path);
    m_directory.mkpath(QStringLiteral("."));
    m_available = writable(m_directory.absolutePath());
    if (announce && !m_available && custom) {
        m_directory = QDir(defaultPath);
        m_directory.mkpath(QStringLiteral("."));
        m_available = writable(m_directory.absolutePath());
    }

    if (m_available) {
        m_directory.setPath(m_directory.canonicalPath());
        m_model->directory()->openUrl(QUrl::fromLocalFile(m_directory.absolutePath()));
        if (announce) {
            if (custom && !writable(path)) {
                showMessage(i18n("Cannot write to Library path: %1, using default", path));
            } else {
                showMessage(custom ? i18n("Library path set to custom: %1", path) : i18n("Library path set to default: %1", defaultPath), false);
            }
        }
    } else {
        m_model->directory()->dirLister()->stop();
        showMessage(i18n("Check your settings, Library path is invalid: %1", m_directory.absolutePath()));
    }
    updateSaveAction();
    Q_EMIT stateChanged();
}

void LibraryWidget::slotUpdateLibraryPath()
{
    loadPath(true);
}

void LibraryWidget::showMessage(const QString &message, bool warning)
{
    m_message = message;
    m_warning = warning;
    m_messageTimer.start();
    Q_EMIT stateChanged();
}

bool LibraryWidget::isInsideLibrary(const QString &path) const
{
    if (!QDir::isAbsolutePath(path)) {
        return false;
    }
    const auto relative = m_directory.relativeFilePath(QDir::cleanPath(path));
    return relative != QLatin1String("..") && !relative.startsWith(QLatin1String("../")) && !QDir::isAbsolutePath(relative);
}

bool LibraryWidget::isUsableFolder(const QString &path) const
{
    const QFileInfo folder(path);
    return m_available && folder.isDir() && folder.isWritable() && isInsideLibrary(folder.canonicalFilePath());
}

QDir LibraryWidget::destinationFor(const KFileItem &item) const
{
    const QFileInfo info(item.localPath());
    const QString path = item.isNull() ? m_directory.absolutePath() : (item.isDir() ? info.absoluteFilePath() : info.absolutePath());
    return QDir(path);
}

void LibraryWidget::select(int row)
{
    m_model->select(row);
}

void LibraryWidget::selectParent()
{
    const auto path = m_model->currentUrl().toLocalFile();
    if (!path.isEmpty()) {
        m_model->select(QUrl::fromLocalFile(QFileInfo(path).absolutePath()));
    }
}

void LibraryWidget::toggleExpanded(int row)
{
    const auto file = m_model->item(row);
    if (file.isDir() && isInsideLibrary(QFileInfo(file.localPath()).canonicalFilePath())) {
        m_model->toggleExpanded(row);
    }
}

void LibraryWidget::addToProject()
{
    const auto current = m_model->currentUrl();
    if (m_available && !current.isEmpty() && QFileInfo::exists(current.toLocalFile())) {
        Q_EMIT addProjectClips({current});
    }
}

void LibraryWidget::openContainingFolder()
{
    const auto current = m_model->currentUrl();
    if (m_available) {
        const auto url = current.isEmpty() ? QUrl::fromLocalFile(m_directory.absolutePath()) : current;
        pCore->highlightFileInExplorer({url});
    }
}

void LibraryWidget::createFolder(const QString &name)
{
    const auto directory = destinationFor(m_model->item(m_model->currentUrl()));
    if (!validName(name) || !isUsableFolder(directory.absolutePath())) {
        showMessage(i18n("Error creating folder %1", name));
        return;
    }
    if (directory.exists(name)) {
        showMessage(i18n("Folder %1 already exists", name));
    } else if (!directory.mkdir(name)) {
        showMessage(i18n("Error creating folder %1", name));
    } else {
        m_model->reveal(QUrl::fromLocalFile(directory.absoluteFilePath(name)));
    }
}

void LibraryWidget::renameItem(const QString &name)
{
    const auto path = m_model->currentUrl().toLocalFile();
    const QFileInfo info(path);
    if (name == info.fileName()) {
        return;
    }
    if (!validName(name) || !isInsideLibrary(path) || !isUsableFolder(info.absolutePath())) {
        showMessage(i18n("Error renaming %1", info.fileName()));
        return;
    }
    const QString destination = info.dir().absoluteFilePath(name);
    if (!info.dir().rename(path, destination)) {
        showMessage(i18n("Error renaming %1", info.fileName()));
    } else {
        m_model->reveal(QUrl::fromLocalFile(destination));
    }
}

void LibraryWidget::requestDelete()
{
    const auto path = m_model->currentUrl().toLocalFile();
    if (path.isEmpty() || !m_available) {
        return;
    }
    const QFileInfo info(path);
    QString message;
    if (info.isDir() && !info.isSymLink()) {
        if (QDir(path).entryList(QDir::AllEntries | QDir::Hidden | QDir::System | QDir::NoDotAndDotDot).isEmpty()) {
            deleteItem(path, false);
            return;
        }
        message = i18n("This will delete the folder %1, including all playlists in it.\nThis cannot be undone", path);
    } else {
        message = isPlaylist(info) ? i18n("This will delete the MLT playlist:\n%1", path) : i18n("This will delete the file:\n%1", path);
    }
    m_pendingDelete = path;
    Q_EMIT deleteConfirmationRequested(message);
}

void LibraryWidget::confirmDelete(bool confirmed)
{
    const auto path = std::exchange(m_pendingDelete, QString());
    if (confirmed && !path.isEmpty()) {
        deleteItem(path, true);
    }
}

void LibraryWidget::deleteItem(const QString &path, bool recursive)
{
    const QFileInfo info(path);
    if (!isInsideLibrary(path) || path == m_directory.absolutePath() || !isUsableFolder(info.absolutePath())) {
        showMessage(i18n("Error removing %1", path));
        return;
    }
    bool removed;
    if (!info.isDir() || info.isSymLink()) {
        removed = QFile::remove(path);
    } else if (recursive && isInsideLibrary(info.canonicalFilePath())) {
        removed = QDir(path).removeRecursively();
    } else {
        removed = info.dir().rmdir(info.fileName());
    }
    if (!removed) {
        showMessage(i18n("Error removing %1", path));
    }
}

void LibraryWidget::slotAddToLibrary()
{
    if (!m_available || !m_timelineSelection) {
        return;
    }
    const auto destination = destinationFor(m_model->item(m_model->currentUrl()));
    if (!isUsableFolder(destination.absolutePath())) {
        showMessage(i18n("Check your settings, Library path is invalid: %1", destination.absolutePath()));
        return;
    }
    const auto previous = destination.entryList(QDir::Files);
    Q_EMIT saveTimelineSelection(destination);
    selectNewPlaylist(destination, previous);
}

void LibraryWidget::saveZone(const QStringList &info, const QDir &destination)
{
    if (info.size() >= 3 && isUsableFolder(destination.absolutePath())) {
        const auto previous = destination.entryList(QDir::Files);
        m_manager->saveZone(info, destination);
        selectNewPlaylist(destination, previous);
    }
}

void LibraryWidget::selectNewPlaylist(const QDir &destination, const QStringList &previous)
{
    const QDir listing(destination.absolutePath());
    for (const auto &file : listing.entryList({QStringLiteral("*.mlt"), QStringLiteral("*.wmproj")}, QDir::Files, QDir::Time)) {
        if (!previous.contains(file)) {
            m_model->reveal(QUrl::fromLocalFile(destination.absoluteFilePath(file)));
            break;
        }
    }
}

void LibraryWidget::transferFiles(const QList<QUrl> &urls, const QDir &destination, Qt::DropAction action)
{
    QList<QUrl> copies;
    for (const auto &url : urls) {
        const QString path = url.toLocalFile();
        const QString target = destination.absoluteFilePath(url.fileName());
        if (path == target) {
            continue;
        }
        if (action == Qt::CopyAction) {
            copies.append(url);
            continue;
        }

        const QFileInfo source(path);
        if (!isInsideLibrary(path) || !isUsableFolder(source.absolutePath()) || !source.dir().rename(path, target)) {
            showMessage(i18n("Error moving %1", source.fileName()));
        } else {
            m_model->reveal(QUrl::fromLocalFile(target));
        }
    }
    if (copies.isEmpty()) {
        return;
    }

    auto *job = KIO::copy(copies, QUrl::fromLocalFile(destination.absolutePath()));
    KJobWindows::setWindow(job, ownerWindow());
    m_transfers.insert(job, 0);
    connect(job, &KJob::percentChanged, this, [this](KJob *job, unsigned long percent) {
        m_transfers[job] = int(percent);
        Q_EMIT stateChanged();
    });
    connect(job, &KJob::finished, this, [this](KJob *job) {
        m_transfers.remove(job);
        if (job->error() && job->error() != KJob::KilledJobError) {
            showMessage(job->errorText());
        }
        Q_EMIT stateChanged();
    });
    Q_EMIT stateChanged();
}

void LibraryWidget::startDrag(int row)
{
    const auto file = m_model->item(row);
    if (!m_available || file.isNull()) {
        return;
    }
    m_model->select(row);
    auto *mime = new QMimeData;
    mime->setUrls({file.url()});
    auto *drag = new QDrag(dragSource());
    drag->setMimeData(mime);
    drag->setPixmap(libraryIcon(file).pixmap(32, 32));
    drag->exec(Qt::CopyAction | Qt::MoveAction, Qt::CopyAction);
}

bool LibraryWidget::acceptDrop(QDropEvent *event) const
{
    if (!m_available) {
        return false;
    }
    const auto *mime = event->mimeData();
    Qt::DropAction action = Qt::IgnoreAction;
    if (mime->hasUrls()) {
        const bool internalMove = event->source() && event->source() == dragSource() && !(event->modifiers() & Qt::ControlModifier)
            && (event->possibleActions() & Qt::MoveAction);
        if (internalMove) {
            action = Qt::MoveAction;
        } else if (event->possibleActions() & Qt::CopyAction) {
            action = Qt::CopyAction;
        }
    } else if (mime->hasFormat(QStringLiteral("wunjo/clip")) || mime->hasFormat(QStringLiteral("text/producerslist"))) {
        action = event->proposedAction();
    }
    if (action == Qt::IgnoreAction) {
        return false;
    }
    event->setDropAction(action);
    event->accept();
    return true;
}

int LibraryWidget::rowAt(const QPointF &position) const
{
    QVariant row(-2);
    if (auto *root = rootObject()) {
        QMetaObject::invokeMethod(root, "rowAt", Q_RETURN_ARG(QVariant, row), Q_ARG(QVariant, QVariant(position)));
    }
    return row.toInt();
}

void LibraryWidget::setDropRow(int row)
{
    if (auto *root = rootObject()) {
        root->setProperty("dropRow", row);
    }
}

void LibraryWidget::dragEnterEvent(QDragEnterEvent *event)
{
    acceptDrop(event);
}

void LibraryWidget::dragMoveEvent(QDragMoveEvent *event)
{
    const int row = rowAt(event->position());
    if (row >= -1 && acceptDrop(event)) {
        if (auto *root = rootObject()) {
            root->setProperty("dropPosition", event->position());
        }
        setDropRow(row);
    } else {
        setDropRow(-2);
    }
}

void LibraryWidget::dragLeaveEvent(QDragLeaveEvent *event)
{
    setDropRow(-2);
    event->accept();
}

void LibraryWidget::dropEvent(QDropEvent *event)
{
    setDropRow(-2);
    const auto *mime = event->mimeData();
    const int row = rowAt(event->position());
    if (row < -1 || !m_available) {
        return;
    }
    const auto destination = destinationFor(m_model->item(row));
    if (!isUsableFolder(destination.absolutePath())) {
        showMessage(i18n("Check your settings, Library path is invalid: %1", destination.absolutePath()));
        return;
    }
    if (!acceptDrop(event)) {
        return;
    }
    if (mime->hasUrls()) {
        transferFiles(mime->urls(), destination, event->dropAction());
        return;
    }

    const auto zone = QStringLiteral("wunjo/clip");
    if (mime->hasFormat(zone)) {
        saveZone(QString::fromUtf8(mime->data(zone)).split(QLatin1Char(';')), destination);
        return;
    }
    const auto producers = QString::fromUtf8(mime->data(QStringLiteral("text/producerslist"))).split(QLatin1Char(';'), Qt::SkipEmptyParts);
    for (const auto &producer : producers) {
        if (!producer.startsWith(QLatin1Char('#'))) {
            if (producer.contains(QLatin1Char('/'))) {
                saveZone(producer.split(QLatin1Char('/')), destination);
            } else {
                saveZone({producer, QStringLiteral("-1"), QStringLiteral("-1")}, destination);
            }
        }
    }
}

QPixmap LibraryWidget::itemPixmap(const QString &key, const QSize &size)
{
    const auto url = QUrl::fromEncoded(QByteArray::fromBase64(key.section(QLatin1Char('/'), 0, 0).toLatin1(), QByteArray::Base64UrlEncoding));
    const auto item = m_model->item(url);
    const QSize target = size.isValid() ? size : QSize(96, 54);
    if (!item.isNull()) {
        if (const auto *preview = m_thumbnails.object(url)) {
            return preview->scaled(target, Qt::KeepAspectRatio, Qt::SmoothTransformation);
        }
        if (isVisible() && !item.isDir() && !m_requestedThumbnails.contains(url)) {
            m_requestedThumbnails.insert(url);
            m_thumbnailQueue.append(item);
            if (!m_thumbnailScheduled && !m_thumbnailJob) {
                m_thumbnailScheduled = true;
                QTimer::singleShot(0, this, &LibraryWidget::loadThumbnails);
            }
        }
        const auto icon = libraryIcon(item);
        if (!icon.isNull()) {
            const int iconSide = qRound(qMin(target.width(), target.height()) * (2.0 / 3));
            QPixmap thumbnail(target);
            thumbnail.fill(Qt::transparent);
            QRect iconRect(0, 0, iconSide, iconSide);
            iconRect.moveCenter(thumbnail.rect().center());
            QPainter painter(&thumbnail);
            icon.paint(&painter, iconRect);
            painter.end();
            return thumbnail;
        }
    }
    QPixmap blank(1, 1);
    blank.fill(Qt::transparent);
    return blank;
}

void LibraryWidget::loadThumbnails()
{
    m_thumbnailScheduled = false;
    if (m_thumbnailQueue.isEmpty() || m_thumbnailJob) {
        return;
    }
    const auto plugins = KIO::PreviewJob::availablePlugins();
    auto *job = KIO::filePreview(std::exchange(m_thumbnailQueue, {}), QSize(144, 100), &plugins);
    m_thumbnailJob = job;
    job->setIgnoreMaximumSize();
    connect(job, &KIO::PreviewJob::gotPreview, this, [this, job](const KFileItem &item, const QPixmap &pixmap) {
        if (m_thumbnailJob == job && m_requestedThumbnails.contains(item.url())) {
            m_thumbnails.insert(item.url(), new QPixmap(pixmap), qMax(1, pixmap.width() * pixmap.height() * 4 / 1024));
            m_model->updateIcon(item.url());
        }
    });
    connect(job, &KJob::finished, this, [this, job] {
        if (m_thumbnailJob == job) {
            m_thumbnailJob = nullptr;
            loadThumbnails();
        }
    });
}

void LibraryWidget::stopThumbnails()
{
    const auto job = m_thumbnailJob;
    m_thumbnailJob = nullptr;
    m_thumbnailQueue.clear();
    m_requestedThumbnails.clear();
    if (job) {
        job->kill();
    }
}

bool LibraryWidget::handlePanelEvent(QEvent *event)
{
    switch (event->type()) {
    case QEvent::DragEnter:
        dragEnterEvent(static_cast<QDragEnterEvent *>(event));
        return true;
    case QEvent::DragMove:
        dragMoveEvent(static_cast<QDragMoveEvent *>(event));
        return true;
    case QEvent::DragLeave:
        dragLeaveEvent(static_cast<QDragLeaveEvent *>(event));
        return true;
    case QEvent::Drop:
        dropEvent(static_cast<QDropEvent *>(event));
        return true;
    default:
        break;
    }
    return false;
}
