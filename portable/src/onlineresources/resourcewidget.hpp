/*
    SPDX-FileCopyrightText: 2021 Julius Künzel <julius.kuenzel@kde.org>
    SPDX-FileCopyrightText: 2011 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "providersrepository.hpp"

#include <QElapsedTimer>
#include <QPersistentModelIndex>
#include <QPointer>
#include <QQuickWidget>
#include <QSet>
#include <QTimer>
#include <QVariantMap>

#include <functional>
#include <optional>

class KJob;
class QProcess;
class QNetworkReply;
class ResourceService;
class WunjoDoc;
class ResourceResultsModel;
class ResourceResultsFilter;

class ResourceWidget : public QQuickWidget
{
    Q_OBJECT
    Q_PROPERTY(QAbstractItemModel *results READ results CONSTANT)
    Q_PROPERTY(QVariantMap state READ state NOTIFY stateChanged)
    Q_PROPERTY(QString imagePrefix READ imagePrefix CONSTANT)

public:
    explicit ResourceWidget(QWidget *parent = nullptr);
    ~ResourceWidget() override;
    void started();
    void setService(ResourceService *service);
    static QString licenseNameFromUrl(const QString &licenseUrl, bool shortName);
    static QString attributionText(const QString &name, const QString &url, const QString &author, const QString &licenseUrl);

    QAbstractItemModel *results() const;
    QVariantMap state() const;
    QString imagePrefix() const;
    QPixmap thumbnail(const QString &key, const QSize &size) const;

    Q_INVOKABLE void activateProvider(int index);
    Q_INVOKABLE void setQuery(const QString &query);
    Q_INVOKABLE void submitSearch();
    Q_INVOKABLE void goToPage(int page);
    Q_INVOKABLE void setGroup(int index);
    Q_INVOKABLE void setZoom(int zoom);
    Q_INVOKABLE QString setDate(bool isFrom, const QString &text);
    Q_INVOKABLE void refreshLibrary();
    Q_INVOKABLE void cancelSearch();
    Q_INVOKABLE void select(int row);
    Q_INVOKABLE void openLink(const QString &url);
    Q_INVOKABLE void previewSelected();
    Q_INVOKABLE void importSelected();
    Q_INVOKABLE void activateRow(int row);
    Q_INVOKABLE void startDrag(int row);
    Q_INVOKABLE void authorizeImport();
    Q_INVOKABLE void chooseVersion(int index);
    Q_INVOKABLE void confirmAttribution(bool include, bool remember);
    Q_INVOKABLE void saveStockFile(const QUrl &destination);
    Q_INVOKABLE void cancelImport();

Q_SIGNALS:
    void addClip(const QUrl &url, const QString &folder);
    void addLicenseInfo(const QString &text);
    void previewClip(const QString &path, const QString &title);
    void stateChanged();
    void loginRequired();
    void versionRequested(const QStringList &labels);
    void attributionRequested();
    void saveRequested(const QUrl &destination, const QStringList &filters);
    void notificationRequested(const QString &title, const QString &message);

protected:
    void showEvent(QShowEvent *event) override;

private:
    struct ImportRequest {
        ResourceItemInfo item;
        QPointer<WunjoDoc> project;
        QPointer<QNetworkReply> request;
        QStringList versions;
        QUrl source;
        QString accessToken;
        QString attribution;
    };

    void rebuildProviders();
    void changeProvider(int index);
    void loadIfEmpty();
    void saveConfig() const;
    bool isLibrary() const;
    const ResourceItemInfo *selected() const;
    void applyFilter();
    void replaceResults(const QList<ResourceItemInfo> &items);
    void showNote(const QString &text, bool warning = false, int timeout = 0);
    void startSearch();
    void searchFinished(const QList<ResourceItemInfo> &items, int pageCount);
    void searchFailed(const QString &message);
    void stopImages();
    void downloadImage(const QString &url, int attempt = 0);

    QString toolName(const QString &group) const;
    QString libraryTitle(const ResourceItemInfo &item) const;
    QString librarySubtitle(const ResourceItemInfo &item) const;
    QString detailsFor(const ResourceItemInfo &item) const;
    static QString libraryTarget(const ResourceItemInfo &item);
    void fetchLibraryItem(const ResourceItemInfo &item, const std::function<void(const QString &)> &then);
    void importLibraryItem(const ResourceItemInfo &item);
    void requestThumbnails();
    void nextThumbnail();
    void stopThumbnails();
    QString thumbnailPath(const QString &id) const;

    void resolveStockFile();
    void versionsReady(const QStringList &urls, const QStringList &labels, const QString &accessToken);
    void accessTokenReady(const QString &token);
    void saveStockVersion(const QUrl &source);
    void stockFileFinished(KJob *job, const QPointer<WunjoDoc> &project);

    ResourceResultsModel *const m_results;
    ResourceResultsFilter *const m_filter;
    const QString m_imageProvider;
    ProviderModel *m_provider{nullptr};
    ResourceService *m_service{nullptr};
    QStringList m_providerKeys;
    QStringList m_providerNames;
    QStringList m_groupKeys;
    QStringList m_groupNames;
    QPersistentModelIndex m_selected;
    QPointer<QNetworkReply> m_searchReply;
    QNetworkAccessManager *const m_networkManager;
    QSet<QNetworkReply *> m_imageReplies;
    QSet<QTimer *> m_imageTimers;
    int m_backoff{0};
    QElapsedTimer m_backoffCooldown;
    QTimer m_noteTimer;
    QString m_query;
    QString m_note;
    QDate m_from;
    QDate m_to;
    int m_providerIndex{-1};
    int m_groupIndex{0};
    int m_page{1};
    int m_pageCount{1};
    int m_stockZoom{7};
    int m_libraryZoom{2};
    bool m_started{false};
    bool m_searching{false};
    bool m_loaded{false};
    bool m_noteWarning{false};
    bool m_showLoadingWarning{true};
    QStringList m_thumbQueue;
    QHash<QString, QString> m_thumbUrls;
    QList<QProcess *> m_thumbProcesses;
    std::optional<ImportRequest> m_import;
};
