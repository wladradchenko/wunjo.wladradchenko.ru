/*
SPDX-FileCopyrightText: 2023 Jean-Baptiste Mardelle <jb@kdenlive.org>
This file is part of Wunjo. See www.wunjo.online.

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "mediabrowser.h"
#include "bin.h"
#include "clipcreator.hpp"
#include "core.h"
#include "filefilter.h"
#include "mainwindow.h"
#include "mediabrowsermodel.h"
#include "previewpanel.h"
#include "project/dialogs/slideshowclip.h"
#include "wunjosettings.h"

#include <KActionCollection>
#include <KConfigGroup>
#include <KDirLister>
#include <KDirModel>
#include <KDirSortFilterProxyModel>
#include <KFile>
#include <KFilePlacesModel>
#include <KIO/CopyJob>
#include <KIO/FileUndoManager>
#include <KIO/Global>
#include <KIO/PreviewJob>
#include <KIO/RenameFileDialog>
#include <KIO/WidgetsAskUserActionHandler>
#include <KJobWidgets>
#include <KLocalizedString>
#include <KNewFileMenu>
#include <KPropertiesDialog>
#include <KRecentDirs>
#include <KSharedConfig>
#include <KUrlCompletion>
#include <QAction>
#include <QDataStream>
#include <QDesktopServices>
#include <QDir>
#include <QDrag>
#include <QFileInfo>
#include <QMenu>
#include <QMimeData>
#include <QMimeDatabase>
#include <QProcess>
#include <QQuickImageProvider>
#include <QQmlEngine>
#include <QStandardPaths>
#include <QTimer>
#include <QUuid>

#include <algorithm>
#include <utility>

namespace {
KConfigGroup browserConfig()
{
    return KConfigGroup(KSharedConfig::openConfig(), QStringLiteral("Media Browser"));
}

const QList<int> viewModes{KFile::Simple, KFile::Detail, KFile::Tree, KFile::DetailTree};

QStringList viewModeNames()
{
    return {i18n("Short View"), i18n("Detailed View"), i18n("Tree View"), i18n("Detailed Tree View")};
}

QStringList sortNames()
{
    return {i18n("Name"), i18n("Size"), i18n("Date"), i18n("Type")};
}

const QList<int> sortColumns{KDirModel::Name, KDirModel::Size, KDirModel::ModifiedTime, KDirModel::Type};

bool isTreeMode(int mode)
{
    return mode == KFile::Tree || mode == KFile::DetailTree;
}

bool savedPreviewVisibility()
{
    const auto legacyState = QByteArray::fromBase64(WunjoSettings::mediaManagerPanelLayout().toUtf8());
    QDataStream stream(legacyState);
    qint32 marker = 0;
    qint32 version = 0;
    QList<int> sizes;
    stream >> marker >> version >> sizes;
    const bool legacyVisible = marker != 0xff || version > 1 || sizes.size() < 2 || sizes.at(1) > 0;
    return browserConfig().readEntry("PreviewVisible", legacyVisible);
}

class MediaBrowserImages : public QQuickImageProvider
{
public:
    explicit MediaBrowserImages(MediaBrowser *browser)
        : QQuickImageProvider(QQuickImageProvider::Pixmap)
        , m_browser(browser)
    {
    }

    QPixmap requestPixmap(const QString &key, QSize *size, const QSize &requestedSize) override
    {
        const auto pixmap = m_browser->filePixmap(key, requestedSize);
        if (size) {
            *size = pixmap.size();
        }
        return pixmap;
    }

private:
    MediaBrowser *const m_browser;
};
} // namespace

MediaBrowser::MediaBrowser(QWidget *parent)
    : QQuickWidget(Core::sharedQmlEngine(), parent)
    , m_model(new MediaBrowserModel(this))
    , m_preview(new PreviewPanel(this))
    , m_places(new KFilePlacesModel(this))
    , m_newFileMenu(new KNewFileMenu(this))
    , m_folderCompletion(new KUrlCompletion(KUrlCompletion::DirCompletion))
    , m_fileCompletion(new KUrlCompletion(KUrlCompletion::FileCompletion))
    , m_filters(FileFilter::Builder().defaultCategories().toKFilter())
    , m_imageProvider(QStringLiteral("mediabrowser-") + QUuid::createUuid().toString(QUuid::WithoutBraces))
{
    setResizeMode(SizeRootObjectToView);
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Expanding);
    setFocusPolicy(Qt::StrongFocus);

    const auto config = browserConfig();
    const auto legacyView = config.readEntry("View Style", QStringLiteral("DetailTree"));
    const int defaultMode = legacyView.contains(QLatin1String("Tree"), Qt::CaseInsensitive)
        ? (legacyView.contains(QLatin1String("Detail"), Qt::CaseInsensitive) ? KFile::DetailTree : KFile::Tree)
        : (legacyView.contains(QLatin1String("Detail"), Qt::CaseInsensitive) ? KFile::Detail : KFile::Simple);
    m_viewMode = config.readEntry("QuickViewMode", defaultMode);
    if (!viewModes.contains(m_viewMode)) {
        m_viewMode = KFile::DetailTree;
    }
    m_previewVisible = savedPreviewVisibility();

    auto *lister = m_model->directory()->dirLister();
    lister->setAutoUpdate(false);
    lister->setMainWindow(this);
    lister->setShowHiddenFiles(config.readEntry("Show hidden files", false));
    auto *sort = m_model->sorting();
    sort->setSortFoldersFirst(config.readEntry("Sort folders first", true));
    sort->setSortHiddenFilesLast(config.readEntry("Sort hidden files last", false));
    sort->sort(config.readEntry("QuickSortColumn", int(KDirModel::Name)), config.readEntry("Sort reversed", false) ? Qt::DescendingOrder : Qt::AscendingOrder);
    m_model->setTreeMode(isTreeMode(m_viewMode));
    m_newFileMenu->setParentWidget(this);
    m_folderCompletion->setParent(this);
    m_fileCompletion->setParent(this);
    connect(m_folderCompletion, &KCompletion::match, this, [this](const QString &match) {
        if (!match.isEmpty())
            Q_EMIT completionReady(m_folderInput, match, true);
    });
    connect(m_fileCompletion, &KCompletion::match, this, [this](const QString &match) {
        if (!match.isEmpty())
            Q_EMIT completionReady(m_fileInput, match, false);
    });
    connect(m_model, &MediaBrowserModel::selectionChanged, this, &MediaBrowser::updateSelection);
    connect(m_model, &MediaBrowserModel::currentRowChanged, this, &MediaBrowser::currentRowChanged);
    connect(lister, &KCoreDirLister::completed, this, [this] {
        m_loading = false;
        Q_EMIT stateChanged();
    });
    connect(lister, &KCoreDirLister::canceled, this, [this] {
        m_loading = false;
        Q_EMIT stateChanged();
    });
    connect(lister, &KCoreDirLister::redirection, this, [this](const QUrl &from, const QUrl &to) {
        if (m_historyIndex >= 0 && url().matches(from, QUrl::StripTrailingSlash)) {
            m_history[m_historyIndex] = to;
            Q_EMIT locationChanged();
            Q_EMIT stateChanged();
        }
    });
    connect(lister, &KCoreDirLister::jobError, this, [this](KIO::Job *job) {
        m_error = job->errorString();
        m_loading = false;
        Q_EMIT stateChanged();
    });
    connect(m_places, &QAbstractItemModel::rowsInserted, this, &MediaBrowser::placesChanged);
    connect(m_places, &QAbstractItemModel::rowsRemoved, this, &MediaBrowser::placesChanged);
    connect(m_places, &QAbstractItemModel::dataChanged, this, &MediaBrowser::placesChanged);
    connect(m_places, &QAbstractItemModel::modelReset, this, &MediaBrowser::placesChanged);
    connect(m_places, &KFilePlacesModel::setupDone, this, [this](const QModelIndex &index, bool success) {
        if (index.row() == m_pendingPlace) {
            m_pendingPlace = -1;
            if (success) {
                setUrl(m_places->url(index));
            }
        }
    });

    const auto shortcut = [this](const QKeySequence &key, auto callback) {
        auto *action = new QAction(this);
        action->setShortcut(key);
        action->setShortcutContext(Qt::WidgetWithChildrenShortcut);
        connect(action, &QAction::triggered, this, callback);
        addAction(action);
        m_shortcuts.append(action);
    };
    shortcut(QKeySequence(Qt::ALT | Qt::Key_Left), &MediaBrowser::back);
    shortcut(QKeySequence(Qt::ALT | Qt::Key_Right), &MediaBrowser::forward);
    shortcut(QKeySequence(Qt::ALT | Qt::Key_Up), &MediaBrowser::up);
    shortcut(QKeySequence(Qt::CTRL | Qt::Key_L), &MediaBrowser::locationEditRequested);
    shortcut(QKeySequence(Qt::CTRL | Qt::Key_H), [this] { setOption(QStringLiteral("hidden"), !m_model->directory()->dirLister()->showHiddenFiles()); });
    shortcut(QKeySequence(Qt::Key_F2), &MediaBrowser::renamingDialog);
    shortcut(QKeySequence(Qt::Key_F5), &MediaBrowser::reload);
    shortcut(QKeySequence(Qt::ALT | Qt::Key_Return), &MediaBrowser::itemProperties);
    shortcut(QKeySequence::ZoomIn, [this] { zoom(1); });
    shortcut(QKeySequence::ZoomOut, [this] { zoom(-1); });

    const KConfigGroup previews(KSharedConfig::openConfig(), QStringLiteral("PreviewSettings"));
    m_previewPlugins = previews.readEntry("Plugins", KIO::PreviewJob::defaultPlugins());
    m_previewPlugins.append({QStringLiteral("ffmpegthumbs"), QStringLiteral("mltpreview")});
    m_previewPlugins.removeDuplicates();

    setFilter(0);
    const auto initialFolder = KRecentDirs::dir(QStringLiteral(":WunjoClipFolder"));
    setUrl(QUrl::fromLocalFile(initialFolder.isEmpty() ? QDir::homePath() : initialFolder));

    engine()->addImageProvider(m_imageProvider, new MediaBrowserImages(this));
    setInitialProperties({{QStringLiteral("browser"), QVariant::fromValue(this)}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("MediaBrowser"));
}

MediaBrowser::~MediaBrowser()
{
    stopThumbnails();
    engine()->removeImageProvider(m_imageProvider);
}

QAbstractItemModel *MediaBrowser::entries() const
{
    return m_model;
}

QObject *MediaBrowser::preview() const
{
    return m_preview;
}

QString MediaBrowser::imagePrefix() const
{
    return QStringLiteral("image://") + m_imageProvider + QLatin1Char('/');
}

QVariantMap MediaBrowser::state() const
{
    return {
        {QStringLiteral("canBack"), m_historyIndex > 0},
        {QStringLiteral("canForward"), m_historyIndex + 1 < m_history.size()},
        {QStringLiteral("canUp"), url().isValid() && url().path() != QLatin1String("/")},
        {QStringLiteral("viewMode"), viewModes.indexOf(m_viewMode)},
        {QStringLiteral("tree"), isTreeMode(m_viewMode)},
        {QStringLiteral("details"), m_viewMode == KFile::Detail || m_viewMode == KFile::DetailTree},
        {QStringLiteral("sort"), sortColumns.indexOf(m_model->sorting()->sortColumn())},
        {QStringLiteral("descending"), m_model->sorting()->sortOrder() == Qt::DescendingOrder},
        {QStringLiteral("foldersFirst"), m_model->sorting()->sortFoldersFirst()},
        {QStringLiteral("hiddenLast"), m_model->sorting()->sortHiddenFilesLast()},
        {QStringLiteral("hidden"), m_model->directory()->dirLister()->showHiddenFiles()},
        {QStringLiteral("thumbnailSize"), WunjoSettings::mediaIconSize()},
        {QStringLiteral("thumbnails"), WunjoSettings::mediaBrowserInlinePreview()},
        {QStringLiteral("preview"), m_previewVisible},
        {QStringLiteral("autoplay"), WunjoSettings::mediaBrowserAutoPlay()},
        {QStringLiteral("doubleClickImport"), WunjoSettings::mediaDoubleClickImport()},
        {QStringLiteral("imageSequence"), WunjoSettings::autoimagesequence()},
        {QStringLiteral("flatImport"), WunjoSettings::ignoresubdirstructure()},
        {QStringLiteral("loading"), m_loading},
        {QStringLiteral("error"), m_error},
    };
}

QVariantList MediaBrowser::places() const
{
    QVariantList result;
    for (int row = 0; row < m_places->rowCount(); ++row) {
        const auto index = m_places->index(row, 0);
        if (!m_places->isHidden(index)) {
            result.append(QVariantMap{{QStringLiteral("row"), row},
                                      {QStringLiteral("name"), index.data()},
                                      {QStringLiteral("icon"), index.data(KFilePlacesModel::IconNameRole)}});
        }
    }
    return result;
}

QVariantList MediaBrowser::breadcrumbs() const
{
    QVariantList result;
    auto segment = url();
    while (segment.isValid() && !segment.isEmpty()) {
        QString name = segment.adjusted(QUrl::StripTrailingSlash).fileName();
        if (name.isEmpty()) {
            name = segment.isLocalFile() ? QStringLiteral("/") : segment.authority();
            if (name.isEmpty()) {
                name = segment.scheme() + QLatin1Char(':');
            }
        }
        if (segment.isLocalFile() && segment.toLocalFile() == QDir::homePath()) {
            name = i18n("Home");
        }
        result.prepend(QVariantMap{{QStringLiteral("name"), name}, {QStringLiteral("path"), segment.toDisplayString(QUrl::PreferLocalFile)}});
        const auto parent = KIO::upUrl(segment);
        if (!parent.isValid() || parent.matches(segment, QUrl::StripTrailingSlash) || name == i18n("Home")) {
            break;
        }
        segment = parent;
    }
    return result;
}

QStringList MediaBrowser::filters() const
{
    QStringList labels;
    for (const auto &filter : m_filters) {
        labels.append(filter.label());
    }
    return labels;
}

const QUrl MediaBrowser::url() const
{
    return m_history.value(m_historyIndex);
}

QString MediaBrowser::location() const
{
    return url().toDisplayString(QUrl::PreferLocalFile);
}

QUrl MediaBrowser::resolvePath(const QString &text) const
{
    const QString path = text.trimmed();
    if (path.isEmpty()) {
        return {};
    }
    if (url().isLocalFile() || url().isEmpty() || path.startsWith(QLatin1Char('~'))) {
        return QUrl::fromUserInput(path, url().isLocalFile() ? url().toLocalFile() : QDir::homePath(), QUrl::AssumeLocalFile);
    }
    const QUrl target(path);
    if (!target.isRelative()) {
        return target;
    }
    auto base = url();
    if (!base.path().endsWith(QLatin1Char('/'))) {
        base.setPath(base.path() + QLatin1Char('/'));
    }
    return base.resolved(target);
}

void MediaBrowser::navigate(const QString &path)
{
    setUrl(resolvePath(path));
}

void MediaBrowser::setUrl(const QUrl requested)
{
    const auto destination = requested.adjusted(QUrl::NormalizePathSegments | QUrl::StripTrailingSlash);
    if (!destination.isValid() || destination.isEmpty()) {
        return;
    }
    if (destination == url()) {
        m_error.clear();
        Q_EMIT stateChanged();
        return;
    }
    if (destination.isLocalFile() && !QFileInfo(destination.toLocalFile()).isDir()) {
        m_error = i18n("Folder not found: %1", destination.toLocalFile());
        Q_EMIT stateChanged();
        return;
    }
    m_history.resize(m_historyIndex + 1);
    m_history.append(destination);
    ++m_historyIndex;
    openLocation();
}

void MediaBrowser::openLocation()
{
    stopThumbnails();
    m_model->clear();
    for (auto *completion : {m_folderCompletion, m_fileCompletion}) {
        completion->stop();
        completion->setDir(url());
    }
    m_error.clear();
    m_loading = true;
    m_model->directory()->openUrl(url());
    Q_EMIT locationChanged();
    Q_EMIT stateChanged();
}

void MediaBrowser::back()
{
    if (m_historyIndex > 0) {
        --m_historyIndex;
        openLocation();
    }
}

void MediaBrowser::forward()
{
    if (m_historyIndex + 1 < m_history.size()) {
        ++m_historyIndex;
        openLocation();
    }
}

void MediaBrowser::up()
{
    setUrl(KIO::upUrl(url()));
}

void MediaBrowser::openPlace(int row)
{
    const auto index = m_places->index(row, 0);
    if (index.isValid()) {
        if (m_places->setupNeeded(index)) {
            m_pendingPlace = row;
            m_places->requestSetup(index);
        } else {
            setUrl(m_places->url(index));
        }
    }
}

void MediaBrowser::reload()
{
    if (url().isValid()) {
        stopThumbnails();
        m_thumbnails.clear();
        m_model->refreshIcons();
        m_error.clear();
        m_loading = true;
        m_model->directory()->openUrl(url(), KDirModel::Reload);
        Q_EMIT stateChanged();
    }
}

void MediaBrowser::setViewMode(int mode)
{
    if (mode < 0 || mode >= viewModes.size() || m_viewMode == viewModes.at(mode)) {
        return;
    }
    m_viewMode = viewModes.at(mode);
    browserConfig().writeEntry("QuickViewMode", m_viewMode);
    m_model->setTreeMode(isTreeMode(m_viewMode));
    Q_EMIT stateChanged();
}

void MediaBrowser::setSorting(int column, bool descending)
{
    if (column < 0 || column >= sortColumns.size()) {
        return;
    }
    m_model->sorting()->sort(sortColumns.at(column), descending ? Qt::DescendingOrder : Qt::AscendingOrder);
    auto config = browserConfig();
    config.writeEntry("QuickSortColumn", sortColumns.at(column));
    config.writeEntry("Sort reversed", descending);
    Q_EMIT stateChanged();
}

void MediaBrowser::setFilter(int category, const QString &text)
{
    auto *lister = m_model->directory()->dirLister();
    lister->clearMimeFilter();
    if (category >= 0 && category < m_filters.size()) {
        const auto &filter = m_filters.at(category);
        lister->setNameFilter(filter.filePatterns().join(QLatin1Char(' ')));
        if (!filter.mimePatterns().isEmpty()) {
            lister->setMimeFilter(QStringList{QStringLiteral("inode/directory")} + filter.mimePatterns());
        }
    } else {
        lister->setNameFilter(text.trimmed());
    }
    lister->emitChanges();
}

void MediaBrowser::zoom(int direction)
{
    const int current = WunjoSettings::mediaIconSize();
    WunjoSettings::setMediaIconSize(qBound(16, qRound(direction > 0 ? current * 1.5 : current / 1.5), 512));
    stopThumbnails();
    m_thumbnails.clear();
    m_model->refreshIcons();
    Q_EMIT stateChanged();
}

void MediaBrowser::setOption(const QString &name, bool enabled)
{
    auto config = browserConfig();
    if (name == QLatin1String("hidden")) {
        auto *lister = m_model->directory()->dirLister();
        lister->setShowHiddenFiles(enabled);
        lister->emitChanges();
        config.writeEntry("Show hidden files", enabled);
    } else if (name == QLatin1String("foldersFirst")) {
        m_model->sorting()->setSortFoldersFirst(enabled);
        m_model->sorting()->invalidate();
        config.writeEntry("Sort folders first", enabled);
    } else if (name == QLatin1String("hiddenLast")) {
        m_model->sorting()->setSortHiddenFilesLast(enabled);
        m_model->sorting()->invalidate();
        config.writeEntry("Sort hidden files last", enabled);
    } else if (name == QLatin1String("thumbnails")) {
        WunjoSettings::setMediaBrowserInlinePreview(enabled);
        stopThumbnails();
        m_model->refreshIcons();
    } else if (name == QLatin1String("preview")) {
        m_previewVisible = enabled;
        config.writeEntry("PreviewVisible", enabled);
        updateSelection();
    } else if (name == QLatin1String("autoplay")) {
        WunjoSettings::setMediaBrowserAutoPlay(enabled);
    } else if (name == QLatin1String("doubleClickImport")) {
        WunjoSettings::setMediaDoubleClickImport(enabled);
    } else if (name == QLatin1String("imageSequence")) {
        WunjoSettings::setAutoimagesequence(enabled);
    } else if (name == QLatin1String("flatImport")) {
        WunjoSettings::setIgnoresubdirstructure(enabled);
    }
    Q_EMIT stateChanged();
}

int MediaBrowser::browserExtent(bool horizontal) const
{
    return horizontal ? WunjoSettings::mediaManagerPanelWidth() : browserConfig().readEntry("BrowserHeight", 0);
}

void MediaBrowser::saveBrowserExtent(bool horizontal, int extent)
{
    if (extent > 0) {
        if (horizontal) {
            WunjoSettings::setMediaManagerPanelWidth(extent);
        } else {
            browserConfig().writeEntry("BrowserHeight", extent);
        }
    }
}

void MediaBrowser::complete(const QString &text, bool directory)
{
    auto *completion = directory ? m_folderCompletion : m_fileCompletion;
    auto &input = directory ? m_folderInput : m_fileInput;
    if (input != text) {
        completion->stop();
        input = text;
    }
    completion->makeCompletion(text);
}

KFileItemList MediaBrowser::selectedFiles() const
{
    return m_model->selectedItems();
}

QString MediaBrowser::selectionName() const
{
    const auto files = selectedFiles();
    return files.size() == 1 && !files.constFirst().isDir() ? files.constFirst().name() : QString();
}

int MediaBrowser::selectionCount() const
{
    return selectedFiles().size();
}

bool MediaBrowser::folderSelected() const
{
    const auto files = selectedFiles();
    return files.size() == 1 && files.constFirst().isDir();
}

void MediaBrowser::updateSelection()
{
    const auto files = selectedFiles();
    m_preview->setFile(m_previewVisible && isVisible() && !files.isEmpty() ? files.constFirst() : KFileItem());
    Q_EMIT selectionChanged();
}

void MediaBrowser::select(int row, int modifiers)
{
    m_model->select(row, Qt::KeyboardModifiers::fromInt(modifiers));
}

void MediaBrowser::selectAll()
{
    m_model->selectAll();
}

void MediaBrowser::toggleExpanded(int row)
{
    m_model->toggleExpanded(row);
}

void MediaBrowser::selectFileName(const QString &name)
{
    m_model->select(resolvePath(name));
}

void MediaBrowser::submitName()
{
    const auto files = selectedFiles();
    if (files.size() == 1 && files.constFirst().isDir()) {
        setUrl(files.constFirst().url());
    } else {
        importSelection();
    }
}

void MediaBrowser::activate(int row)
{
    const auto file = m_model->item(row);
    if (file.isDir()) {
        setUrl(file.url());
    } else if (!file.isNull()) {
        m_model->select(row, Qt::NoModifier, true);
        if (WunjoSettings::mediaDoubleClickImport()) {
            importSelection();
        } else {
            openExternalFile(file.url());
        }
    }
}

void MediaBrowser::startDrag(int row)
{
    m_model->select(row, Qt::NoModifier, true);
    const auto urls = selectedFiles().urlList();
    if (urls.isEmpty()) {
        return;
    }
    auto *drag = new QDrag(this);
    auto *mime = new QMimeData;
    mime->setUrls(urls);
    drag->setMimeData(mime);
    drag->setPixmap(QIcon::fromTheme(m_model->item(row).iconName()).pixmap(32, 32));
    drag->exec(Qt::CopyAction);
}

void MediaBrowser::showContextMenu(int row, const QPointF &position)
{
    m_model->select(row, Qt::NoModifier, true);
    const auto files = selectedFiles();
    QMenu menu(this);
    auto *import = menu.addAction(QIcon::fromTheme(QStringLiteral("document-open")), i18n("Import Selection"), this, &MediaBrowser::importSelection);
    import->setEnabled(!files.isEmpty());

    m_newFileMenu->setWorkingDirectory(url());
    m_newFileMenu->checkUpToDate();
    menu.addAction(m_newFileMenu);
    menu.addAction(QIcon::fromTheme(QStringLiteral("edit-rename")), i18n("Rename…"), this, &MediaBrowser::renamingDialog)->setEnabled(!files.isEmpty());
    menu.addAction(QIcon::fromTheme(QStringLiteral("user-trash")), i18n("Move to Trash"), this, &MediaBrowser::trashSelection)->setEnabled(!files.isEmpty());
    menu.addSeparator();

    auto *sortMenu = menu.addMenu(i18n("Sorting"));
    const auto names = sortNames();
    for (int i = 0; i < names.size(); ++i) {
        auto *action = sortMenu->addAction(names.at(i), this, [this, i] { setSorting(i, m_model->sorting()->sortOrder() == Qt::DescendingOrder); });
        action->setCheckable(true);
        action->setChecked(m_model->sorting()->sortColumn() == sortColumns.at(i));
    }
    sortMenu->addSeparator();
    auto *reverse = sortMenu->addAction(i18n("Descending"));
    reverse->setCheckable(true);
    reverse->setChecked(m_model->sorting()->sortOrder() == Qt::DescendingOrder);
    connect(reverse, &QAction::toggled, this, [this](bool checked) { setSorting(sortColumns.indexOf(m_model->sorting()->sortColumn()), checked); });
    auto *folders = sortMenu->addAction(i18n("Folders First"));
    folders->setCheckable(true);
    folders->setChecked(m_model->sorting()->sortFoldersFirst());
    connect(folders, &QAction::toggled, this, [this](bool checked) { setOption(QStringLiteral("foldersFirst"), checked); });
    auto *hidden = sortMenu->addAction(i18n("Hidden Files Last"));
    hidden->setCheckable(true);
    hidden->setChecked(m_model->sorting()->sortHiddenFilesLast());
    connect(hidden, &QAction::toggled, this, [this](bool checked) { setOption(QStringLiteral("hiddenLast"), checked); });

    auto *viewMenu = menu.addMenu(i18n("View Mode"));
    const auto views = viewModeNames();
    for (int i = 0; i < views.size(); ++i) {
        auto *action = viewMenu->addAction(views.at(i), this, [this, i] { setViewMode(i); });
        action->setCheckable(true);
        action->setChecked(m_viewMode == viewModes.at(i));
    }
    viewMenu->addSeparator();
    auto *showHidden = viewMenu->addAction(i18n("Show Hidden Files"));
    showHidden->setCheckable(true);
    showHidden->setChecked(m_model->directory()->dirLister()->showHiddenFiles());
    connect(showHidden, &QAction::toggled, this, [this](bool checked) { setOption(QStringLiteral("hidden"), checked); });

    menu.addAction(QIcon::fromTheme(QStringLiteral("view-refresh")), i18n("Reload"), this, &MediaBrowser::reload);
    menu.addSeparator();
    menu.addAction(QIcon::fromTheme(QStringLiteral("folder-open")), i18n("Open Containing Folder"), this, [this, files] {
        if (files.isEmpty()) {
            QDesktopServices::openUrl(url());
        } else {
            pCore->highlightFileInExplorer(files.urlList());
        }
    });
    menu.addAction(QIcon::fromTheme(QStringLiteral("document-properties")), i18n("Properties"), this, &MediaBrowser::itemProperties);

    menu.exec(mapToGlobal(position.toPoint()));
}

void MediaBrowser::renamingDialog()
{
    const auto files = selectedFiles();
    if (!files.isEmpty()) {
        auto *dialog = new KIO::RenameFileDialog(files, this);
        dialog->setAttribute(Qt::WA_DeleteOnClose);
        dialog->show();
    }
}

void MediaBrowser::itemProperties()
{
    const auto files = selectedFiles();
    auto *dialog = files.isEmpty() ? new KPropertiesDialog(url(), this) : new KPropertiesDialog(files, this);
    dialog->setAttribute(Qt::WA_DeleteOnClose);
    dialog->show();
}

void MediaBrowser::trashSelection()
{
    const auto urls = selectedFiles().urlList();
    if (urls.isEmpty()) {
        return;
    }
    auto *handler = new KIO::WidgetsAskUserActionHandler(this);
    connect(handler, &KIO::AskUserActionInterface::askUserDeleteResult, this, [handler, this](bool approved, const QList<QUrl> &items) {
        handler->deleteLater();
        if (approved) {
            auto *job = KIO::trash(items);
            KJobWidgets::setWindow(job, this);
            KIO::FileUndoManager::self()->recordJob(KIO::FileUndoManager::Trash, items, QUrl(QStringLiteral("trash:/")), job);
        }
    });
    handler->askUserDelete(urls, KIO::AskUserActionInterface::Trash, KIO::AskUserActionInterface::DefaultConfirmation, this);
}

void MediaBrowser::importSelection()
{
    const KFileItemList files = selectedFiles();
    if (files.isEmpty()) {
        return;
    }
    if (WunjoSettings::autoimagesequence() && files.size() == 1) {
        QMimeDatabase db;
        QUrl url = files.first().url();
        QMimeType type = db.mimeTypeForUrl(url);

        if (type.name().startsWith(QLatin1String("image/")) && !type.name().contains(QLatin1String("image/gif"))) {
            Timecode tc = pCore->timecode();
            QScopedPointer<SlideshowClip> dia(new SlideshowClip(tc, url.toLocalFile(), nullptr, this));
            if (dia->exec() == QDialog::Accepted) {
                const QString parentFolder = QStringLiteral("-1");
                std::unordered_map<QString, QString> properties;
                properties[QStringLiteral("ttl")] = QString::number(tc.getFrameCount(dia->clipDuration()));
                properties[QStringLiteral("loop")] = QString::number(static_cast<int>(dia->loop()));
                properties[QStringLiteral("crop")] = QString::number(static_cast<int>(dia->crop()));
                properties[QStringLiteral("fade")] = QString::number(static_cast<int>(dia->fade()));
                properties[QStringLiteral("luma_duration")] = QString::number(tc.getFrameCount(dia->lumaDuration()));
                properties[QStringLiteral("luma_file")] = dia->lumaFile();
                properties[QStringLiteral("softness")] = QString::number(dia->softness());
                properties[QStringLiteral("animation")] = dia->animation();
                properties[QStringLiteral("low-pass")] = QString::number(dia->lowPass());
                int duration = tc.getFrameCount(dia->clipDuration()) * dia->imageCount();
                ClipCreator::createSlideshowClip(dia->selectedPath(), duration, dia->clipName(), parentFolder, properties, pCore->projectItemModel());
            }
            return;
        }
    }
    pCore->activeBin()->droppedUrls(files.urlList());
}

void MediaBrowser::openExternalFile(const QUrl &url)
{
    if (pCore->packageType() == LinuxPackageType::AppImage) {
        QProcess process;
        QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
        QStringList libPath = env.value(QStringLiteral("LD_LIBRARY_PATH")).split(QLatin1Char(':'), Qt::SkipEmptyParts);
        QStringList updatedLDPath;
        for (auto &s : libPath) {
            if (!s.startsWith(QStringLiteral("/tmp/.mount_"))) {
                updatedLDPath << s;
            }
        }
        if (updatedLDPath.isEmpty()) {
            env.remove(QStringLiteral("LD_LIBRARY_PATH"));
        } else {
            env.insert(QStringLiteral("LD_LIBRARY_PATH"), updatedLDPath.join(QLatin1Char(':')));
        }
        // Path
        libPath = env.value(QStringLiteral("PATH")).split(QLatin1Char(':'), Qt::SkipEmptyParts);
        updatedLDPath.clear();
        for (auto &s : libPath) {
            if (!s.startsWith(QStringLiteral("/tmp/.mount_"))) {
                updatedLDPath << s;
            }
        }
        if (updatedLDPath.isEmpty()) {
            env.remove(QStringLiteral("PATH"));
        } else {
            env.insert(QStringLiteral("PATH"), updatedLDPath.join(QLatin1Char(':')));
        }
        // XDG
        libPath = env.value(QStringLiteral("XDG_DATA_DIRS")).split(QLatin1Char(':'), Qt::SkipEmptyParts);
        updatedLDPath.clear();
        for (auto &s : libPath) {
            if (!s.startsWith(QStringLiteral("/tmp/.mount_"))) {
                updatedLDPath << s;
            }
        }
        if (updatedLDPath.isEmpty()) {
            env.remove(QStringLiteral("XDG_DATA_DIRS"));
        } else {
            env.insert(QStringLiteral("XDG_DATA_DIRS"), updatedLDPath.join(QLatin1Char(':')));
        }
        env.remove(QStringLiteral("QT_QPA_PLATFORM"));
        process.setProcessEnvironment(env);
        QString openPath = QStandardPaths::findExecutable(QStringLiteral("xdg-open"));
        process.setProgram(openPath.isEmpty() ? QStringLiteral("xdg-open") : openPath);
        process.setArguments({url.toLocalFile()});
        process.startDetached();
    } else {
        QDesktopServices::openUrl(url);
    }
}


void MediaBrowser::detectShortcutConflicts()
{
    updateShortcuts(false);
    m_conflicts.clear();
    for (auto *action : pCore->window()->actionCollection()->actions()) {
        const auto keys = action->shortcuts();
        if (std::any_of(m_shortcuts.cbegin(), m_shortcuts.cend(), [&keys](QAction *shortcut) {
                return keys.contains(shortcut->shortcut());
            })) {
            m_conflicts.append(action);
        }
    }
    if (hasFocus()) {
        updateShortcuts(true);
    }
}

void MediaBrowser::updateShortcuts(bool focused)
{
    if (focused) {
        for (const auto &action : std::as_const(m_conflicts)) {
            if (action && action->isEnabled()) {
                m_suspendedActions.append(action);
                action->setEnabled(false);
            }
        }
    } else {
        for (const auto &action : std::as_const(m_suspendedActions)) {
            if (action) {
                action->setEnabled(true);
            }
        }
        m_suspendedActions.clear();
    }
}

void MediaBrowser::focusInEvent(QFocusEvent *event)
{
    QQuickWidget::focusInEvent(event);
    updateShortcuts(true);
}

void MediaBrowser::focusOutEvent(QFocusEvent *event)
{
    updateShortcuts(false);
    QQuickWidget::focusOutEvent(event);
}

void MediaBrowser::showEvent(QShowEvent *event)
{
    QQuickWidget::showEvent(event);
    m_model->directory()->dirLister()->setAutoUpdate(true);
    m_model->refreshIcons();
    updateSelection();
}

void MediaBrowser::hideEvent(QHideEvent *event)
{
    stopThumbnails();
    m_model->directory()->dirLister()->setAutoUpdate(false);
    m_preview->reset();
    QQuickWidget::hideEvent(event);
}

bool MediaBrowser::event(QEvent *event)
{
    if (event->type() == QEvent::WindowDeactivate) {
        m_preview->reset();
    } else if (event->type() == QEvent::WindowActivate && isVisible()) {
        updateSelection();
    }
    return QQuickWidget::event(event);
}

QPixmap MediaBrowser::filePixmap(const QString &key, const QSize &size)
{
    if (key.startsWith(QLatin1String("preview/"))) {
        return m_preview->pixmap(size);
    }
    const auto url = QUrl::fromEncoded(QByteArray::fromBase64(key.section(QLatin1Char('/'), 0, 0).toLatin1(), QByteArray::Base64UrlEncoding));
    const auto file = m_model->item(url);
    if (file.isNull()) {
        return {};
    }
    const QSize requested = size.isValid() ? size : QSize(64, 64);
    if (WunjoSettings::mediaBrowserInlinePreview() && !file.isDir()) {
        if (const auto *thumbnail = m_thumbnails.object(url)) {
            return thumbnail->scaled(requested, Qt::KeepAspectRatio, Qt::SmoothTransformation);
        }
        if (isVisible() && !m_thumbnailTried.contains(url)) {
            m_thumbnailTried.insert(url);
            m_thumbnailQueue.append(file);
            if (!m_thumbnailJob && !m_thumbnailScheduled) {
                m_thumbnailScheduled = true;
                QTimer::singleShot(0, this, &MediaBrowser::loadThumbnails);
            }
        }
    }
    return QIcon::fromTheme(file.iconName()).pixmap(requested);
}

void MediaBrowser::loadThumbnails()
{
    m_thumbnailScheduled = false;
    if (m_thumbnailQueue.isEmpty() || m_thumbnailJob) {
        return;
    }
    const int size = qMax(48, WunjoSettings::mediaIconSize());
    auto files = std::exchange(m_thumbnailQueue, {});
    auto *job = KIO::filePreview(files, QSize(size, size), &m_previewPlugins);
    m_thumbnailJob = job;
    connect(job, &KIO::PreviewJob::gotPreview, this, [this, job](const KFileItem &file, const QPixmap &pixmap) {
        if (m_thumbnailJob == job) {
            const auto cost = qMax(1, pixmap.width() * pixmap.height() * 4 / 1024);
            m_thumbnails.insert(file.url(), new QPixmap(pixmap), cost);
            m_model->updateIcon(file.url());
        }
    });
    connect(job, &KJob::finished, this, [this, job] {
        if (m_thumbnailJob == job) {
            m_thumbnailJob = nullptr;
            loadThumbnails();
        }
    });
}

void MediaBrowser::stopThumbnails()
{
    auto job = m_thumbnailJob;
    m_thumbnailJob = nullptr;
    m_thumbnailQueue.clear();
    m_thumbnailTried.clear();
    if (job) {
        job->kill();
    }
}
