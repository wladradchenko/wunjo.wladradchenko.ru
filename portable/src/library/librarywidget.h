/*
    SPDX-FileCopyrightText: 2016 Jean-Baptiste Mardelle <jb@kdenlive.org>
    This file is part of Wunjo. See www.wunjo.online.

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

class QAction;

#include <KFileItem>
#include <QAbstractItemModel>
#include <QCache>
#include <QDir>
#include <QPixmap>
#include <QPointer>
#include "widgets/quickpanel.h"
class QDropEvent;
class QDragLeaveEvent;
class QDragMoveEvent;
class QDragEnterEvent;
#include <QSet>
#include <QTimer>

class KJob;
class MediaBrowserModel;
class ProjectManager;
namespace KIO {
class PreviewJob;
}

class LibraryWidget : public QuickPanel
{
    Q_OBJECT
    Q_PROPERTY(QAbstractItemModel *entries READ entries CONSTANT)
    Q_PROPERTY(QVariantMap state READ state NOTIFY stateChanged)
    Q_PROPERTY(QString imagePrefix READ imagePrefix CONSTANT)

public:
    explicit LibraryWidget(ProjectManager *manager, QObject *parent = nullptr);
    ~LibraryWidget() override;
    void setupActions();

    QAbstractItemModel *entries() const;
    QVariantMap state() const;
    QString imagePrefix() const;
    QPixmap itemPixmap(const QString &key, const QSize &size);

    Q_INVOKABLE void select(int row);
    Q_INVOKABLE void selectParent();
    Q_INVOKABLE void toggleExpanded(int row);
    Q_INVOKABLE void startDrag(int row);
    Q_INVOKABLE void createFolder(const QString &name);
    Q_INVOKABLE void renameItem(const QString &name);
    Q_INVOKABLE void requestDelete();
    Q_INVOKABLE void confirmDelete(bool confirmed);
    Q_INVOKABLE void addToProject();
    Q_INVOKABLE void openContainingFolder();

public Q_SLOTS:
    void slotAddToLibrary();
    void slotUpdateLibraryPath();

Q_SIGNALS:
    void addProjectClips(const QList<QUrl> &urls);
    void enableAddSelection(bool enabled);
    void saveTimelineSelection(QDir directory);
    void stateChanged();
    void currentRowChanged(int row);
    void deleteConfirmationRequested(const QString &message);

protected:
    bool handlePanelEvent(QEvent *event) override;
    void dragEnterEvent(QDragEnterEvent *event);
    void dragMoveEvent(QDragMoveEvent *event);
    void dragLeaveEvent(QDragLeaveEvent *event);
    void dropEvent(QDropEvent *event);

private:
    void loadPath(bool announce);
    void showMessage(const QString &message, bool warning = true);
    void updateSaveAction();
    void selectNewPlaylist(const QDir &destination, const QStringList &previous);
    void saveZone(const QStringList &info, const QDir &destination);
    QDir destinationFor(const KFileItem &item) const;
    bool isInsideLibrary(const QString &path) const;
    bool isUsableFolder(const QString &path) const;
    void deleteItem(const QString &path, bool recursive);
    void transferFiles(const QList<QUrl> &urls, const QDir &destination, Qt::DropAction action);
    bool acceptDrop(QDropEvent *event) const;
    int rowAt(const QPointF &position) const;
    void setDropRow(int row);
    void loadThumbnails();
    void stopThumbnails();

    ProjectManager *const m_manager;
    MediaBrowserModel *const m_model;
    const QString m_imageProvider;
    QAction *m_saveAction{nullptr};
    QDir m_directory;
    QString m_pendingDelete;
    QString m_message;
    bool m_warning{false};
    bool m_available{false};
    bool m_timelineSelection{false};
    QTimer m_messageTimer;
    QHash<KJob *, int> m_transfers;

    QCache<QUrl, QPixmap> m_thumbnails{24 * 1024};
    QSet<QUrl> m_requestedThumbnails;
    KFileItemList m_thumbnailQueue;
    QPointer<KIO::PreviewJob> m_thumbnailJob;
    bool m_thumbnailScheduled{false};
};
