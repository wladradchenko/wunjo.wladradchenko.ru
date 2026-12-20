/*
    SPDX-FileCopyrightText: 2021 Julius Künzel <julius.kuenzel@kde.org>
    SPDX-FileCopyrightText: 2011 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "resourcewidget.hpp"
#include "resourceservice.hpp"
#include "bin/bin.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "plugins/filedownloadjob.h"
#include "plugins/pluginmanager.h"
#include "wunjosettings.h"

#include <KConfigGroup>
#include <KIO/JobTracker>
#include <KJobTrackerInterface>
#include <KLocalizedString>
#include "dialogs/userprompt.h"
#include <KRecentDirs>
#include <KSharedConfig>

#include <QAbstractListModel>
#include <QDesktopServices>
#include <QDir>
#include <QDrag>
#include <QFileInfo>
#include <QLocale>
#include <QMimeData>
#include <QNetworkRequest>
#include <QProcess>
#include <QQmlEngine>
#include <QQuickImageProvider>
#include <QRegularExpression>
#include <QSortFilterProxyModel>
#include <QStandardPaths>
#include <QUuid>

#include <utility>

class ResourceResultsModel final : public QAbstractListModel
{
public:
    struct Entry {
        ResourceItemInfo item;
        QString title;
        QString subtitle;
        QString icon;
        QPixmap thumbnail;
        int revision{0};
    };

    using QAbstractListModel::QAbstractListModel;
    enum Role { Title = Qt::UserRole + 1, Subtitle, Icon, ImageKey, Revision };

    int rowCount(const QModelIndex &parent = {}) const override { return parent.isValid() ? 0 : m_entries.size(); }

    QHash<int, QByteArray> roleNames() const override
    {
        return {{Title, "entryTitle"}, {Subtitle, "entrySubtitle"}, {Icon, "entryIcon"}, {ImageKey, "imageKey"}, {Revision, "imageRevision"}};
    }

    QVariant data(const QModelIndex &index, int role) const override
    {
        const auto *row = entry(index.row());
        if (!row) {
            return {};
        }
        switch (role) {
        case Title: return row->title;
        case Subtitle: return row->subtitle;
        case Icon: return row->icon;
        case ImageKey: return QStringLiteral("%1/%2").arg(m_generation).arg(index.row());
        case Revision: return row->revision;
        default: return {};
        }
    }

    const Entry *entry(int row) const
    {
        return row >= 0 && row < m_entries.size() ? &m_entries.at(row) : nullptr;
    }

    const QList<Entry> &entries() const { return m_entries; }

    int rowForId(const QString &id) const
    {
        for (int row = 0; row < m_entries.size(); ++row) {
            if (m_entries.at(row).item.id == id) {
                return row;
            }
        }
        return -1;
    }

    const Entry *imageEntry(const QString &key) const
    {
        if (key.section(QLatin1Char('/'), 0, 0) != QString::number(m_generation)) {
            return nullptr;
        }
        return entry(key.section(QLatin1Char('/'), 1, 1).toInt());
    }

    void replace(QList<Entry> entries)
    {
        beginResetModel();
        m_entries = std::move(entries);
        ++m_generation;
        endResetModel();
    }

    void updateThumbnail(int row, const QPixmap &thumbnail)
    {
        if (entry(row)) {
            m_entries[row].thumbnail = thumbnail;
            ++m_entries[row].revision;
            Q_EMIT dataChanged(index(row), index(row), {Revision});
        }
    }

    void updateSubtitle(int row, const QString &subtitle)
    {
        if (entry(row) && m_entries.at(row).subtitle != subtitle) {
            m_entries[row].subtitle = subtitle;
            Q_EMIT dataChanged(index(row), index(row), {Subtitle});
        }
    }

private:
    QList<Entry> m_entries;
    int m_generation{0};
};

class ResourceResultsFilter final : public QSortFilterProxyModel
{
public:
    explicit ResourceResultsFilter(ResourceResultsModel *source, QObject *parent)
        : QSortFilterProxyModel(parent)
        , m_source(source)
    {
        setSourceModel(source);
        setDynamicSortFilter(false);
    }

    void setCriteria(const QString &query, const QString &group)
    {
        if (m_query == query && m_group == group) {
            return;
        }
        beginFilterChange();
        m_query = query;
        m_group = group;
        endFilterChange(Direction::Rows);
    }

protected:
    bool filterAcceptsRow(int sourceRow, const QModelIndex &) const override
    {
        const auto &item = m_source->entry(sourceRow)->item;
        return (m_group.isEmpty() || item.group == m_group) && (m_query.isEmpty() || item.name.contains(m_query, Qt::CaseInsensitive));
    }

private:
    ResourceResultsModel *const m_source;
    QString m_query;
    QString m_group;
};

namespace {
class ResourceImages final : public QQuickImageProvider
{
public:
    explicit ResourceImages(ResourceWidget *widget)
        : QQuickImageProvider(QQuickImageProvider::Pixmap)
        , m_widget(widget)
    {
    }

    QPixmap requestPixmap(const QString &id, QSize *size, const QSize &requestedSize) override
    {
        const auto image = m_widget->thumbnail(id, requestedSize);
        if (size) {
            *size = image.size();
        }
        return image;
    }

private:
    ResourceWidget *const m_widget;
};

QString mediaIcon(ProviderModel::SERVICETYPE type, const QString &contentType = {})
{
    if (type == ProviderModel::AUDIO || contentType.startsWith(QLatin1String("audio/"))) {
        return QStringLiteral("audio-x-generic");
    }
    if (type == ProviderModel::IMAGE || contentType.startsWith(QLatin1String("image/"))) {
        return QStringLiteral("image-x-generic");
    }
    return QStringLiteral("video-x-generic");
}

bool ready(const ResourceItemInfo &item)
{
    return item.status == QLatin1String("done") && !item.downloadUrl.isEmpty();
}

bool webLink(const QUrl &url)
{
    return url.scheme() == QLatin1String("https") || url.scheme() == QLatin1String("http");
}
} // namespace

ResourceWidget::ResourceWidget(QObject *parent)
    : QuickPanel(Core::sharedQmlEngine(), parent)
    , m_results(new ResourceResultsModel(this))
    , m_filter(new ResourceResultsFilter(m_results, this))
    , m_imageProvider(QStringLiteral("online-resources-") + QUuid::createUuid().toString(QUuid::WithoutBraces))
    , m_networkManager(new QNetworkAccessManager(this))
{

    const KConfigGroup config(KSharedConfig::openConfig(), QStringLiteral("OnlineResources"));
    m_stockZoom = qBound(0, config.readEntry("zoom", 7), 15);
    m_libraryZoom = qBound(0, config.readEntry("libraryZoom", 2), 15);
    rebuildProviders();
    const int saved = m_providerNames.indexOf(config.readEntry("provider", m_providerNames.value(0)));
    changeProvider(saved < 0 && !m_providerNames.isEmpty() ? 0 : saved);

    m_noteTimer.setSingleShot(true);
    connect(&m_noteTimer, &QTimer::timeout, this, [this]() { showNote({}); });
    connect(&PluginManager::instance(), &PluginManager::accountChanged, this, [this](const QString &id) {
        if (isLibrary() && m_provider->pluginId() == id) {
            cancelSearch();
            changeProvider(m_providerIndex);
            showNote(i18n("Press Refresh to load the list"));
        }
    });
    connect(&PluginManager::instance(), &PluginManager::pluginsChanged, this, [this]() {
        const QString providerKey = m_providerKeys.value(m_providerIndex);
        changeProvider(-1);
        auto &repository = ProvidersRepository::get();
        repository->refresh();
        rebuildProviders();
        const int restored = m_providerKeys.indexOf(providerKey);
        changeProvider(restored < 0 && !m_providerNames.isEmpty() ? 0 : restored);
        scheduleLibraryLoad();
    });
    connect(this, &QuickPanel::panelVisibilityChanged, this, &ResourceWidget::scheduleLibraryLoad);
    engine()->addImageProvider(m_imageProvider, new ResourceImages(this));
    setInitialProperties({{QStringLiteral("backend"), QVariant::fromValue(this)}});
    loadFromModule(QStringLiteral("online.wunjo.make"), QStringLiteral("OnlineResources"));
}

ResourceWidget::~ResourceWidget()
{
    if (m_provider) {
        m_provider->disconnect(this);
    }
    if (m_searchReply) {
        m_searchReply->abort();
    }
    cancelImport();
    stopImages();
    stopThumbnails();
    saveConfig();
    engine()->removeImageProvider(m_imageProvider);
}

void ResourceWidget::rebuildProviders()
{
    m_providerKeys.clear();
    m_providerNames.clear();
    auto &repository = ProvidersRepository::get();
    const auto providers = repository->getAllProviers();
    for (const bool library : {true, false}) {
        for (const auto &[name, key] : providers) {
            if (repository->getProvider(key)->isLibrary() == library) {
                m_providerNames << name;
                m_providerKeys << key;
            }
        }
    }
}

void ResourceWidget::saveConfig() const
{
    KConfigGroup config(KSharedConfig::openConfig(), QStringLiteral("OnlineResources"));
    config.writeEntry(QStringLiteral("provider"), m_providerNames.value(m_providerIndex));
    config.writeEntry(QStringLiteral("zoom"), m_stockZoom);
    config.writeEntry(QStringLiteral("libraryZoom"), m_libraryZoom);
    config.sync();
}

void ResourceWidget::started()
{
    m_started = true;
    scheduleLibraryLoad();
}

void ResourceWidget::scheduleLibraryLoad()
{
    if (m_started && isVisible() && isLibrary()) {
        QTimer::singleShot(0, this, [this] {
            if (isVisible()) {
                loadIfEmpty();
            }
        });
    }
}

void ResourceWidget::setService(ResourceService *service)
{
    m_service = service;
}

QString ResourceWidget::imagePrefix() const
{
    return QStringLiteral("image://") + m_imageProvider + QLatin1Char('/');
}

QAbstractItemModel *ResourceWidget::results() const
{
    return m_filter;
}

QPixmap ResourceWidget::thumbnail(const QString &key, const QSize &size) const
{
    const auto *entry = m_results->imageEntry(key);
    if (!entry || entry->thumbnail.isNull()) {
        QPixmap blank(1, 1);
        blank.fill(Qt::transparent);
        return blank;
    }
    return size.isValid() ? entry->thumbnail.scaled(size, Qt::KeepAspectRatio, Qt::SmoothTransformation) : entry->thumbnail;
}

const ResourceItemInfo *ResourceWidget::selected() const
{
    const auto *entry = m_results->entry(m_selected.row());
    return entry ? &entry->item : nullptr;
}

QVariantMap ResourceWidget::state() const
{
    const bool library = isLibrary();
    const auto *item = selected();
    const bool hasPreview = item && (library ? ready(*item) : m_provider->type() != ProviderModel::IMAGE && !item->previewUrl.isEmpty());
    const bool importPending = m_import && m_import->source.isEmpty() && m_import->versions.isEmpty();
    return {{QStringLiteral("providers"), m_providerNames},
            {QStringLiteral("providerIndex"), m_providerIndex},
            {QStringLiteral("providerLabel"), !m_provider ? QString() : library ? i18n("Your files from %1", m_provider->name())
                                                                                 : i18n("Media provided by %1", m_provider->name())},
            {QStringLiteral("providerUrl"), m_provider ? m_provider->homepage() : QString()},
            {QStringLiteral("groups"), m_groupNames},
            {QStringLiteral("groupIndex"), m_groupIndex},
            {QStringLiteral("query"), m_query},
            {QStringLiteral("from"), m_from.isValid() ? QLocale().toString(m_from, QLocale::ShortFormat) : QString()},
            {QStringLiteral("to"), m_to.isValid() ? QLocale().toString(m_to, QLocale::ShortFormat) : QString()},
            {QStringLiteral("fromIso"), m_from.toString(Qt::ISODate)},
            {QStringLiteral("toIso"), m_to.toString(Qt::ISODate)},
            {QStringLiteral("selectedRow"), m_filter->mapFromSource(m_selected).row()},
            {QStringLiteral("details"), item ? detailsFor(*item) : QString()},
            {QStringLiteral("license"), item && !library ? licenseNameFromUrl(item->license, true) : QString()},
            {QStringLiteral("licenseTip"), item && !library ? licenseNameFromUrl(item->license, false) : QString()},
            {QStringLiteral("licenseUrl"), item && !library ? item->license : QString()},
            {QStringLiteral("canPreview"), hasPreview && !m_searching},
            {QStringLiteral("canImport"), item && (!library || ready(*item)) && !m_searching && !m_import},
            {QStringLiteral("page"), m_page},
            {QStringLiteral("pageCount"), m_pageCount},
            {QStringLiteral("zoom"), library ? m_libraryZoom : m_stockZoom},
            {QStringLiteral("library"), library},
            {QStringLiteral("searching"), m_searching},
            {QStringLiteral("importPending"), importPending},
            {QStringLiteral("note"), importPending && !m_searching ? i18nc("@info:status", "Preparing download…") : m_note},
            {QStringLiteral("warning"), m_noteWarning}};
}

void ResourceWidget::changeProvider(int index)
{
    if (m_provider) {
        m_provider->disconnect(this);
    }
    m_searching = false;
    if (m_provider && m_provider->usesPluginHistory()) {
        m_provider->cancelPluginHistory();
    }
    if (m_searchReply) {
        m_searchReply->abort();
        m_searchReply.clear();
    }
    stopImages();
    stopThumbnails();
    cancelImport();
    m_loaded = false;
    m_backoff = 0;
    m_backoffCooldown.invalidate();
    m_page = m_pageCount = 1;
    m_providerIndex = index;
    m_groupIndex = 0;
    m_groupNames.clear();
    m_groupKeys.clear();
    m_provider = nullptr;
    if (index >= 0) {
        m_provider = ProvidersRepository::get()->getProvider(m_providerKeys.at(index)).get();
        connect(m_provider, &ProviderModel::searchDone, this, &ResourceWidget::searchFinished);
        connect(m_provider, &ProviderModel::searchError, this, &ResourceWidget::searchFailed);
        connect(m_provider, &ProviderModel::fetchedFiles, this, &ResourceWidget::versionsReady);
        connect(m_provider, &ProviderModel::authenticated, this, &ResourceWidget::accessTokenReady);
    }
    if (isLibrary()) {
        m_groupNames << i18n("All");
        m_groupKeys << QString();
        const auto groups = m_provider->groups();
        for (auto it = groups.cbegin(); it != groups.cend(); ++it) {
            m_groupNames << i18n(it.value().toUtf8().constData());
            m_groupKeys << it.key();
        }
    }
    replaceResults({});
    if (isLibrary()) {
        showNote(m_provider->hasKey() ? i18n("Press Refresh to load the list") : i18n("Add the key in the plugin's settings"), !m_provider->hasKey());
    } else {
        showNote({});
    }
}

void ResourceWidget::activateProvider(int index)
{
    if (m_searching || index < 0 || index >= m_providerKeys.size()) {
        return;
    }
    const bool changed = m_providerIndex != index;
    if (changed) {
        changeProvider(index);
    }
    if (isLibrary()) {
        loadIfEmpty();
    } else if (changed && !m_query.trimmed().isEmpty()) {
        submitSearch();
    }
}

bool ResourceWidget::isLibrary() const
{
    return m_provider && m_provider->isLibrary();
}

void ResourceWidget::loadIfEmpty()
{
    if (isLibrary() && !m_loaded && !m_searching) {
        refreshLibrary();
    }
}

void ResourceWidget::setQuery(const QString &query)
{
    m_query = query;
    applyFilter();
    Q_EMIT stateChanged();
}

void ResourceWidget::submitSearch()
{
    if (isLibrary()) {
        applyFilter();
        return;
    }
    goToPage(1);
}

void ResourceWidget::goToPage(int page)
{
    if (!m_searching && m_provider && page >= 1 && page <= m_pageCount && m_provider->canRequestPage(page)) {
        m_page = page;
        startSearch();
    }
}

void ResourceWidget::setGroup(int index)
{
    if (index >= 0 && index < m_groupKeys.size() && m_groupIndex != index) {
        m_groupIndex = index;
        applyFilter();
        Q_EMIT stateChanged();
    }
}

void ResourceWidget::setZoom(int zoom)
{
    int &current = isLibrary() ? m_libraryZoom : m_stockZoom;
    if (current != qBound(0, zoom, 15)) {
        current = qBound(0, zoom, 15);
        Q_EMIT stateChanged();
    }
}

QString ResourceWidget::setDate(bool isFrom, const QString &text)
{
    auto &current = isFrom ? m_from : m_to;
    const auto input = text.trimmed();
    auto date = QDate::fromString(input, Qt::ISODate);
    if (!date.isValid() && !input.isEmpty()) {
        date = QLocale().toDate(input, QLocale::ShortFormat);
    }
    if (isLibrary() && !m_searching && (date.isValid() || input.isEmpty()) && current != date) {
        current = date;
        refreshLibrary();
    }
    return current.isValid() ? QLocale().toString(current, QLocale::ShortFormat) : QString();
}

void ResourceWidget::refreshLibrary()
{
    if (isLibrary()) {
        goToPage(1);
    }
}

void ResourceWidget::applyFilter()
{
    m_filter->setCriteria(isLibrary() ? m_query.trimmed() : QString(), isLibrary() ? m_groupKeys.value(m_groupIndex) : QString());
    if (m_selected.isValid() && !m_filter->mapFromSource(m_selected).isValid()) {
        m_selected = QPersistentModelIndex();
    }
}

void ResourceWidget::select(int row)
{
    const auto selection = m_filter->mapToSource(m_filter->index(row, 0));
    if (m_selected != selection) {
        m_selected = selection;
        Q_EMIT stateChanged();
    }
}

void ResourceWidget::showNote(const QString &text, bool warning, int timeout)
{
    m_noteTimer.stop();
    m_note = text;
    m_noteWarning = warning;
    if (timeout > 0) {
        m_noteTimer.start(timeout);
    }
    Q_EMIT stateChanged();
}

void ResourceWidget::startSearch()
{
    if (isLibrary() && !m_provider->hasKey()) {
        replaceResults({});
        showNote(i18n("Add the key in the plugin's settings"), true);
        return;
    }
    if (isLibrary()) {
        m_provider->setDateRange(m_from, m_to);
    }

    stopImages();
    stopThumbnails();
    m_searching = true;
    replaceResults({});
    showNote(i18nc("@info:status", "Search pending…"));
    m_searchReply = m_provider->slotStartSearch(m_query, m_page);
    if (!m_searchReply && !m_provider->usesPluginHistory()) {
        searchFailed(i18n("Search could not start"));
    }
}

void ResourceWidget::cancelSearch()
{
    if (!m_searching) {
        return;
    }
    m_searching = false;
    if (m_provider && m_provider->usesPluginHistory()) {
        m_provider->cancelPluginHistory();
    }
    if (m_searchReply) {
        m_searchReply->abort();
        m_searchReply.clear();
    }
    showNote({});
}

void ResourceWidget::searchFailed(const QString &message)
{
    if (m_searching) {
        m_searching = false;
        if (m_searchReply && !m_searchReply->isFinished()) {
            m_searchReply->abort();
        }
        showNote(isLibrary() ? message : i18n("Search failed! %1", message), true);
    }
}

void ResourceWidget::replaceResults(const QList<ResourceItemInfo> &items)
{
    m_selected = QPersistentModelIndex();
    QList<ResourceResultsModel::Entry> results;
    results.reserve(items.size());
    const bool library = isLibrary();
    for (const auto &item : items) {
        const auto title = library ? libraryTitle(item) : !item.name.isEmpty() ? item.name
                                                           : !item.author.isEmpty() ? i18nc("Created by author name", "Created by %1", item.author)
                                                                                    : i18n("Unnamed");
        results.append({item, title, library ? librarySubtitle(item) : QString(),
                        mediaIcon(m_provider->type(), item.contentType), {}, 0});
    }
    m_results->replace(std::move(results));
    applyFilter();
}

void ResourceWidget::searchFinished(const QList<ResourceItemInfo> &items, int pageCount)
{
    if (!m_searching) {
        return;
    }
    m_searching = false;
    m_loaded = true;
    m_pageCount = qMax(m_page, pageCount);
    replaceResults(items);
    const bool library = isLibrary();
    const QString empty = library ? i18n("No files yet") : i18nc("@info", "No items found.");
    showNote(items.isEmpty() ? empty : QString(), !library && items.isEmpty());
    if (library) {
        requestThumbnails();
        return;
    }
    QSet<QString> images;
    for (const auto &item : items) {
        if (!item.imageUrl.isEmpty()) {
            images.insert(item.imageUrl);
        }
    }
    for (const auto &url : std::as_const(images)) {
        downloadImage(url);
    }
}

void ResourceWidget::stopImages()
{
    const auto replies = std::exchange(m_imageReplies, {});
    for (auto *reply : replies) {
        reply->disconnect(this);
        reply->abort();
        reply->deleteLater();
    }
    const auto timers = std::exchange(m_imageTimers, {});
    for (auto *timer : timers) {
        timer->stop();
        timer->deleteLater();
    }
}

void ResourceWidget::downloadImage(const QString &url, int attempt)
{
    if (!webLink(QUrl(url))) {
        return;
    }
    auto *timer = new QTimer(this);
    timer->setSingleShot(true);
    m_imageTimers.insert(timer);
    connect(timer, &QTimer::timeout, this, [this, url, attempt, timer]() {
        m_imageTimers.remove(timer);
        timer->deleteLater();
        auto *reply = m_networkManager->get(QNetworkRequest(QUrl(url)));
        m_imageReplies.insert(reply);
        connect(reply, &QNetworkReply::finished, this, [this, reply, url, attempt]() {
            m_imageReplies.remove(reply);
            if (reply->error() == QNetworkReply::NoError) {
                QPixmap pixmap;
                if (pixmap.loadFromData(reply->readAll())) {
                    for (int row = 0; row < m_results->rowCount(); ++row) {
                        if (m_results->entry(row)->item.imageUrl == url) {
                            m_results->updateThumbnail(row, pixmap);
                        }
                    }
                }
                m_backoff = m_backoff < 2000 ? 0 : m_backoff / 2;
            } else if (reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt() == 429 && attempt < 3) {
                if (!m_backoffCooldown.isValid() || m_backoffCooldown.elapsed() > m_backoff) {
                    m_backoff = qMin(qMax(m_backoff * 2, 1000 * ((1 << (attempt + 1)) - 1)), 15000);
                    m_backoffCooldown.restart();
                }
                downloadImage(url, attempt + 1);
            }
            reply->deleteLater();
        });
    });
    timer->start(m_backoff);
}

void ResourceWidget::openLink(const QString &text)
{
    const QUrl url(text);
    if (webLink(url)) {
        QDesktopServices::openUrl(url);
    }
}

QString ResourceWidget::detailsFor(const ResourceItemInfo &item) const
{
    if (isLibrary()) {
        QString details = QStringLiteral("<b>%1</b><br />%2<br />").arg(toolName(item.group).toHtmlEscaped(), librarySubtitle(item).toHtmlEscaped());
        if (item.price >= 0) {
            details += i18n("Price %1", item.price).toHtmlEscaped() + QStringLiteral("<br />");
        }
        return details + item.name.toHtmlEscaped().replace(QLatin1Char('\n'), QStringLiteral("<br />"));
    }

    const auto *entry = m_results->entry(m_selected.row());
    QString details = QStringLiteral("<b>") + entry->title.toHtmlEscaped();
    if (webLink(QUrl(item.infoUrl))) {
        details += QStringLiteral(" <a href=\"%1\">%2</a>").arg(item.infoUrl.toHtmlEscaped(), i18nc("the url link pointing to a web page", "link"));
    }
    details += QStringLiteral("</b><br />");
    if (webLink(QUrl(item.authorUrl))) {
        const QString author = item.author.isEmpty() ? i18n("Author") : item.author.toHtmlEscaped();
        details += i18n("Created by <a href=\"%1\">", item.authorUrl.toHtmlEscaped()) + author + QStringLiteral("</a><br />");
    } else if (!item.author.isEmpty()) {
        details += i18n("Created by %1", item.author.toHtmlEscaped()) + QStringLiteral("<br />");
    }
    if (m_provider->type() != ProviderModel::AUDIO && item.width != 0) {
        details += i18n("Size: %1 x %2", item.width, item.height) + QStringLiteral("<br />");
    }
    if (item.duration != 0) {
        details += i18n("Duration: %1 sec", item.duration) + QStringLiteral("<br />");
    }
    return details + item.description;
}

QString ResourceWidget::attributionText(const QString &name, const QString &url, const QString &author, const QString &licenseUrl)
{
    QString attribution = i18nc("item name, item url, author name, license name, license url",
                                "This video uses \"%1\" (%2) by \"%3\" licensed under %4. To view a copy of this license, visit %5",
                                name.isEmpty() ? i18n("Unnamed") : name, url, author, licenseNameFromUrl(licenseUrl, true), licenseUrl);
    attribution.append(QStringLiteral("<br/> "));
    return attribution;
}

/**
 * @brief ResourceWidget::licenseNameFromUrl
 * @param licenseUrl
 * @param shortName Whether the long name like "Attribution-NonCommercial-ShareAlike 3.0" or the short name like "CC BY-NC-SA 3.0" should be returned
 * @return the license name "Unnamed License" if url is not known.
 */
QString ResourceWidget::licenseNameFromUrl(const QString &licenseUrl, const bool shortName)
{
    QString licenseName;
    QString licenseShortName;

    if (licenseUrl.contains("creativecommons.org")) {
        if (licenseUrl.contains(QStringLiteral("/sampling+/"))) {
            licenseName = i18nc("Creative Commons License", "CC Sampling+");
        } else if (licenseUrl.contains(QStringLiteral("/by/"))) {
            licenseName = i18nc("Creative Commons License", "Creative Commons Attribution");
            licenseShortName = i18nc("Creative Commons License (short)", "CC BY");
        } else if (licenseUrl.contains(QStringLiteral("/by-nd/"))) {
            licenseName = i18nc("Creative Commons License", "Creative Commons Attribution-NoDerivs");
            licenseShortName = i18nc("Creative Commons License (short)", "CC BY-ND");
        } else if (licenseUrl.contains(QStringLiteral("/by-nc-sa/"))) {
            licenseName = i18nc("Creative Commons License", "Creative Commons Attribution-NonCommercial-ShareAlike");
            licenseShortName = i18nc("Creative Commons License (short)", "CC BY-NC-SA");
        } else if (licenseUrl.contains(QStringLiteral("/by-sa/"))) {
            licenseName = i18nc("Creative Commons License", "Creative Commons Attribution-ShareAlike");
            licenseShortName = i18nc("Creative Commons License (short)", "CC BY-SA");
        } else if (licenseUrl.contains(QStringLiteral("/by-nc/"))) {
            licenseName = i18nc("Creative Commons License", "Creative Commons Attribution-NonCommercial");
            licenseShortName = i18nc("Creative Commons License (short)", "CC BY-NC");
        } else if (licenseUrl.contains(QStringLiteral("/by-nc-nd/"))) {
            licenseName = i18nc("Creative Commons License", "Creative Commons Attribution-NonCommercial-NoDerivs");
            licenseShortName = i18nc("Creative Commons License (short)", "CC BY-NC-ND");
        } else if (licenseUrl.contains(QLatin1String("/publicdomain/zero/"))) {
            licenseName = i18nc("Creative Commons License", "Creative Commons 0");
            licenseShortName = i18nc("Creative Commons License (short)", "CC 0");
        } else if (licenseUrl.endsWith(QLatin1String("/publicdomain")) || licenseUrl.contains(QLatin1String("openclipart.org/share"))) {
            licenseName = i18nc("License", "Public Domain");
        } else {
            licenseShortName = i18nc("Short for: Unknown Creative Commons License", "Unknown CC License");
            licenseName = i18n("Unknown Creative Commons License");
        }

        if (licenseUrl.contains(QStringLiteral("/1.0"))) {
            licenseName.append(QStringLiteral(" 1.0"));
            licenseShortName.append(QStringLiteral(" 1.0"));
        } else if (licenseUrl.contains(QStringLiteral("/2.0"))) {
            licenseName.append(QStringLiteral(" 2.0"));
            licenseShortName.append(QStringLiteral(" 2.0"));
        } else if (licenseUrl.contains(QStringLiteral("/2.5"))) {
            licenseName.append(QStringLiteral(" 2.5"));
            licenseShortName.append(QStringLiteral(" 2.5"));
        } else if (licenseUrl.contains(QStringLiteral("/3.0"))) {
            licenseName.append(QStringLiteral(" 3.0"));
            licenseShortName.append(QStringLiteral(" 3.0"));
        } else if (licenseUrl.contains(QStringLiteral("/4.0"))) {
            licenseName.append(QStringLiteral(" 4.0"));
            licenseShortName.append(QStringLiteral(" 4.0"));
        }
    } else if (licenseUrl.contains("pexels.com/license/")) {
        licenseName = i18n("Pexels License");
    } else if (licenseUrl.contains("pixabay.com/service/license/")) {
        licenseName = i18n("Pixabay License");
        ;
    } else {
        licenseName = i18n("Unknown License");
    }

    if (shortName && !licenseShortName.isEmpty()) {
        return licenseShortName;
    } else {
        return licenseName;
    }
}

void ResourceWidget::previewSelected()
{
    const auto *item = selected();
    if (!item || !m_provider || m_searching) {
        return;
    }
    if (isLibrary()) {
        const QString title = libraryTitle(*item);
        fetchLibraryItem(*item, [this, title](const QString &path) { Q_EMIT previewClip(path, title); });
    } else if (!item->previewUrl.isEmpty() && m_provider->type() != ProviderModel::IMAGE) {
        const QString path = item->previewUrl;
        if (m_showLoadingWarning && !QUrl::fromUserInput(path).isLocalFile()) {
            m_showLoadingWarning = false;
            showNote(i18n("It maybe takes a while until the preview is loaded"), true, 6000);
        }
        Q_EMIT previewClip(path, i18n("Online Resources Preview"));
    }
}

void ResourceWidget::importSelected()
{
    const auto *item = selected();
    if (!item || m_searching || m_import) {
        return;
    }
    if (isLibrary()) {
        importLibraryItem(*item);
        return;
    }
    m_import.emplace();
    m_import->item = *item;
    m_import->project = pCore->currentDoc();
    Q_EMIT stateChanged();
    if (m_provider->downloadOAuth2()) {
        if (m_provider->requiresLogin()) {
            Q_EMIT loginRequired();
        } else {
            authorizeImport();
        }
    } else {
        resolveStockFile();
    }
}

void ResourceWidget::authorizeImport()
{
    if (m_import && m_provider) {
        m_provider->authorize();
    }
}

void ResourceWidget::accessTokenReady(const QString &token)
{
    if (!m_import) {
        return;
    }
    if (token.isEmpty()) {
        cancelImport();
        Q_EMIT notificationRequested(i18n("Error Getting Access Token from %1.", m_provider->name()), i18n("Try importing again to obtain a new connection"));
    } else {
        m_import->accessToken = token;
        resolveStockFile();
    }
}

void ResourceWidget::resolveStockFile()
{
    const auto &item = m_import->item;
    if (!item.downloadUrl.isEmpty()) {
        saveStockVersion(QUrl(item.downloadUrl));
    } else if (!item.downloadUrls.isEmpty()) {
        versionsReady(item.downloadUrls, item.downloadLabels, m_import->accessToken);
    } else if (m_provider->hasFilesRequest()) {
        m_import->request = m_provider->slotFetchFiles(item.id);
        if (!m_import->request) {
            versionsReady({}, {}, {});
        }
    } else {
        cancelImport();
        showNote(i18n("No downloadable files are available for this item."), true);
    }
}

void ResourceWidget::versionsReady(const QStringList &urls, const QStringList &labels, const QString &accessToken)
{
    if (!m_import || !m_import->source.isEmpty() || !m_import->versions.isEmpty()) {
        return;
    }
    if (!accessToken.isEmpty()) {
        m_import->accessToken = accessToken;
    }
    QStringList displayLabels;
    for (int index = 0; index < urls.size(); ++index) {
        const QUrl source(urls.at(index));
        if (source.isEmpty() || !source.isValid()) {
            continue;
        }
        m_import->versions << source.toString();
        const QString label = labels.value(index);
        displayLabels << (label.isEmpty() ? source.fileName() : label);
    }
    if (displayLabels.isEmpty()) {
        cancelImport();
        showNote(i18n("No downloadable files are available for this item."), true);
    } else if (displayLabels.size() == 1) {
        chooseVersion(0);
    } else {
        Q_EMIT stateChanged();
        Q_EMIT versionRequested(displayLabels);
    }
}

void ResourceWidget::chooseVersion(int index)
{
    if (m_import && index >= 0 && index < m_import->versions.size()) {
        saveStockVersion(QUrl(m_import->versions.at(index)));
    }
}

void ResourceWidget::saveStockVersion(const QUrl &source)
{
    if (source.isEmpty() || !source.isValid()) {
        cancelImport();
        return;
    }
    m_import->source = source;
    Q_EMIT stateChanged();
    if (auto saved = Prompt::rememberedChoice(i18n("Remember this decision"))) {
        confirmAttribution(*saved == Prompt::Primary, false);
    } else {
        Q_EMIT attributionRequested();
    }
}

void ResourceWidget::confirmAttribution(bool include, bool remember)
{
    if (!m_import || m_import->source.isEmpty()) {
        return;
    }
    if (remember) {
        Prompt::rememberChoice(i18n("Remember this decision"), include ? Prompt::Primary : Prompt::Secondary);
    }
    const auto &item = m_import->item;
    if (include) {
        m_import->attribution = attributionText(item.name, item.infoUrl, item.author, item.license);
    }

    QString folder = KRecentDirs::dir(QStringLiteral(":WunjoOnlineResourceFolder"));
    if (folder.isEmpty()) {
        folder = QStandardPaths::writableLocation(QStandardPaths::HomeLocation);
    }
    QString filename = m_import->source.fileName();
    const QString suffix = filename.isEmpty() ? item.filetype : QFileInfo(filename).suffix();
    if (filename.isEmpty()) {
        filename = item.name.isEmpty() ? i18n("Unnamed") : item.name;
        filename.replace(QLatin1Char('/'), QLatin1Char('_'));
        filename.replace(QLatin1Char('\\'), QLatin1Char('_'));
        if (!suffix.isEmpty()) {
            filename += QLatin1Char('.') + suffix;
        }
    }
    QStringList filters;
    if (!suffix.isEmpty()) {
        filters << i18n("%1 Files (*.%2)", suffix.toUpper(), suffix);
    } else {
        switch (m_provider->type()) {
        case ProviderModel::AUDIO:
            filters << i18n("Audio") + QStringLiteral(" (*.wav *.mp3 *.ogg *.aif *.aiff *.m4a *.flac)");
            break;
        case ProviderModel::VIDEO:
            filters << i18n("Video") + QStringLiteral(" (*.mp4 *.webm *.mpg *.mov *.avi *.mkv)");
            break;
        case ProviderModel::IMAGE:
            filters << i18n("Images") + QStringLiteral(" (*.png *.jpg *.jpeg *.svg)");
            break;
        default:
            break;
        }
    }
    filters << i18n("All Files") + QStringLiteral(" (*)");
    Q_EMIT saveRequested(QUrl::fromLocalFile(QDir(folder).filePath(filename)), filters);
}

void ResourceWidget::saveStockFile(const QUrl &destination)
{
    if (!m_import || m_import->source.isEmpty() || !destination.isLocalFile() || destination.toLocalFile().isEmpty()) {
        cancelImport();
        return;
    }

    auto *job = new FileDownloadJob(m_import->source, destination.toLocalFile(), this);
    if (!m_import->accessToken.isEmpty()) {
        job->setHeader("Authorization", QStringLiteral("Bearer %1").arg(m_import->accessToken).toUtf8());
    }
    job->setProperty("attribution", m_import->attribution);
    job->setProperty("usedOAuth2", !m_import->accessToken.isEmpty());
    const auto project = m_import->project;
    connect(job, &KJob::result, this, [this, project](KJob *finished) { stockFileFinished(finished, project); });
    cancelImport();
    KIO::getJobTracker()->registerJob(job);
    job->start();
}

void ResourceWidget::cancelImport()
{
    if (m_import) {
        const auto request = m_import->request;
        m_import.reset();
        if (request && !request->isFinished()) {
            request->abort();
        }
        Q_EMIT stateChanged();
    }
}

void ResourceWidget::stockFileFinished(KJob *job, const QPointer<WunjoDoc> &project)
{
    if (job->error() != 0) {
        const QString error = job->property("usedOAuth2").toBool() ? i18n("%1 Try again.", job->errorString()) : job->errorString();
        Q_EMIT notificationRequested(i18n("Error Loading Data"), error);
        return;
    }

    const auto *copy = static_cast<FileDownloadJob *>(job);
    const QUrl path = QUrl::fromLocalFile(copy->destination());
    KRecentDirs::add(QStringLiteral(":WunjoOnlineResourceFolder"), path.adjusted(QUrl::RemoveFilename).toLocalFile());
    if (!project || project.data() != pCore->currentDoc()) {
        Q_EMIT notificationRequested(i18n("Download Complete"), i18n("Resource saved to %1", path.toLocalFile()));
        return;
    }
    Q_EMIT addClip(path, {});
    const QString attribution = job->property("attribution").toString();
    if (!attribution.isEmpty()) {
        Q_EMIT addLicenseInfo(attribution);
    }
    Q_EMIT notificationRequested(i18n("Data Imported"), i18n("Resource saved to %1", path.toLocalFile()));
}

QString ResourceWidget::toolName(const QString &group) const
{
    const QString tool = isLibrary() ? m_provider->groups().value(group) : QString();
    return tool.isEmpty() ? group : i18n(tool.toUtf8().constData());
}

QString ResourceWidget::libraryTitle(const ResourceItemInfo &item) const
{
    QString title = item.name.simplified();
    if (title.isEmpty()) {
        title = toolName(item.group);
    }
    if (title.isEmpty()) {
        return i18n("Unnamed");
    }
    return title.size() > 60 ? title.left(59).trimmed() + QChar(0x2026) : title;
}

QString ResourceWidget::librarySubtitle(const ResourceItemInfo &item) const
{
    QStringList parts;
    auto created = QDateTime::fromString(item.date, Qt::ISODateWithMs);
    if (!created.isValid()) {
        QString shorter = item.date;
        shorter.remove(QRegularExpression(QStringLiteral("\\.\\d+")));
        created = QDateTime::fromString(shorter, Qt::ISODate);
    }
    if (created.isValid()) {
        parts << QLocale().toString(created.toLocalTime(), QLocale::ShortFormat);
    }
    const QString tool = toolName(item.group);
    if (!tool.isEmpty()) {
        parts << tool;
    }
    if (!ready(item)) {
        parts << i18n("in progress");
    } else if (QFile::exists(libraryTarget(item))) {
        parts << i18n("downloaded");
    }
    return parts.join(QStringLiteral(", "));
}

QString ResourceWidget::libraryTarget(const ResourceItemInfo &item)
{
    return ResourceService::libraryTarget(item.fileName, item.id, item.contentType, item.downloadUrl);
}

void ResourceWidget::fetchLibraryItem(const ResourceItemInfo &item, const std::function<void(const QString &)> &then)
{
    if (!ready(item) || !m_service) {
        return;
    }
    const QString dest = libraryTarget(item);
    if (dest.isEmpty()) {
        return;
    }

    const auto key = m_providerKeys.value(m_providerIndex);
    m_service->fetch(QUrl(item.downloadUrl), dest,
                     [widget = QPointer<ResourceWidget>(this), key, id = item.id, then](const QString &path, const QString &error) {
        if (!widget) {
            return;
        }
        if (path.isEmpty()) {
            if (!error.isEmpty()) {
                widget->showNote(error, true);
            }
            return;
        }
        if (widget->m_providerKeys.value(widget->m_providerIndex) == key) {
            const int row = widget->m_results->rowForId(id);
            if (const auto *entry = widget->m_results->entry(row)) {
                widget->m_results->updateSubtitle(row, widget->librarySubtitle(entry->item));
                Q_EMIT widget->stateChanged();
            }
        }
        if (then) {
            then(path);
        }
    });
}

void ResourceWidget::importLibraryItem(const ResourceItemInfo &item)
{
    const QString folder = m_provider->groups().value(item.group, m_provider->name());
    const QPointer<WunjoDoc> project(pCore->currentDoc());
    fetchLibraryItem(item, [this, folder, project](const QString &path) {
        if (!project || project.data() != pCore->currentDoc()) {
            Q_EMIT notificationRequested(i18n("Download Complete"), i18n("Resource saved to %1", path));
            return;
        }
        const auto model = pCore->projectItemModel();
        const QStringList known = model ? model->getClipByUrl(QFileInfo(path)) : QStringList();
        if (!known.isEmpty() && pCore->activeBin() != nullptr) {
            pCore->activeBin()->selectClipById(known.first());
        } else {
            Q_EMIT addClip(QUrl::fromLocalFile(path), PluginManager::resultsFolder(folder));
        }
    });
}

void ResourceWidget::activateRow(int row)
{
    select(row);
    if (isLibrary()) {
        importSelected();
    }
}

void ResourceWidget::startDrag(int row)
{
    if (!isLibrary()) {
        return;
    }
    select(row);
    const auto *item = selected();
    if (!item || !ready(*item)) {
        return;
    }
    const QString dest = libraryTarget(*item);
    if (dest.isEmpty()) {
        return;
    }
    if (!QFile::exists(dest)) {
        showNote(i18n("The file is downloading. Drag it when it is ready"), false, 6000);
        fetchLibraryItem(*item, {});
        return;
    }
    auto *mime = new QMimeData;
    mime->setUrls({QUrl::fromLocalFile(dest)});
    auto *drag = new QDrag(dragSource());
    drag->setMimeData(mime);
    const auto *entry = m_results->entry(m_selected.row());
    const QSize size(72, 42);
    const QPixmap preview = entry->thumbnail.isNull() ? QIcon::fromTheme(entry->icon).pixmap(24)
                                                      : entry->thumbnail.scaled(size, Qt::KeepAspectRatio, Qt::SmoothTransformation);
    drag->setPixmap(preview);
    drag->exec(Qt::CopyAction);
}

QString ResourceWidget::thumbnailPath(const QString &id) const
{
    QString safe = id;
    safe.replace(QRegularExpression(QStringLiteral("[^A-Za-z0-9_-]")), QStringLiteral("_"));
    return QStandardPaths::writableLocation(QStandardPaths::CacheLocation) + QStringLiteral("/library-thumbs/") + m_provider->pluginId() +
           QLatin1Char('/') + safe + QStringLiteral(".jpg");
}

void ResourceWidget::requestThumbnails()
{
    stopThumbnails();
    for (int row = 0; row < m_results->rowCount(); ++row) {
        const auto &item = m_results->entry(row)->item;
        if (!ready(item) || !item.contentType.startsWith(QLatin1String("video/"))) {
            continue;
        }
        const QPixmap cached(thumbnailPath(item.id));
        if (!cached.isNull()) {
            m_results->updateThumbnail(row, cached);
        } else {
            m_thumbQueue << item.id;
            m_thumbUrls.insert(item.id, item.downloadUrl);
        }
    }
    nextThumbnail();
    nextThumbnail();
}

void ResourceWidget::nextThumbnail()
{
    if (m_thumbQueue.isEmpty() || m_thumbProcesses.size() >= 2 || !isLibrary()) {
        return;
    }
    const QString id = m_thumbQueue.takeFirst();
    const QString url = m_thumbUrls.take(id);
    const QString target = thumbnailPath(id);
    const QString part = target + QStringLiteral(".part.jpg");
    QDir().mkpath(QFileInfo(target).absolutePath());

    auto *process = new QProcess(this);
    m_thumbProcesses << process;
    QTimer::singleShot(20000, process, [process]() { process->kill(); });
    auto finish = [this, process, id, target, part](bool ok) {
        if (!m_thumbProcesses.removeOne(process)) {
            return;
        }
        process->deleteLater();
        if (ok && QFileInfo(part).size() > 0) {
            QFile::remove(target);
            QFile::rename(part, target);
            const QPixmap image(target);
            if (!image.isNull()) {
                m_results->updateThumbnail(m_results->rowForId(id), image);
            }
        } else {
            QFile::remove(part);
        }
        nextThumbnail();
    };
    connect(process, &QProcess::finished, this,
            [finish](int code, QProcess::ExitStatus status) { finish(status == QProcess::NormalExit && code == 0); });
    connect(process, &QProcess::errorOccurred, this, [finish](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) {
            finish(false);
        }
    });
    process->setProperty("partialThumbnail", part);
    process->start(WunjoSettings::ffmpegpath(), {QStringLiteral("-hide_banner"), QStringLiteral("-loglevel"), QStringLiteral("error"), QStringLiteral("-y"),
                                                 QStringLiteral("-ss"), QStringLiteral("0"), QStringLiteral("-i"), url, QStringLiteral("-frames:v"),
                                                 QStringLiteral("1"), QStringLiteral("-vf"), QStringLiteral("scale=320:-2"), QStringLiteral("-update"),
                                                 QStringLiteral("1"), part});
}

void ResourceWidget::stopThumbnails()
{
    m_thumbQueue.clear();
    m_thumbUrls.clear();
    const auto running = std::exchange(m_thumbProcesses, {});
    for (auto *process : running) {
        process->disconnect(this);
        process->kill();
        process->waitForFinished(1000);
        QFile::remove(process->property("partialThumbnail").toString());
        process->deleteLater();
    }
}
