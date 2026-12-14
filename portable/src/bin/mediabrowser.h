/*
SPDX-FileCopyrightText: 2023 Jean-Baptiste Mardelle <jb@kdenlive.org>
This file is part of Wunjo. See www.wunjo.online.

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <KFileFilter>
#include <KFileItem>
#include <QAbstractItemModel>
#include <QCache>
#include <QPointer>
#include <QQuickWidget>
#include <QSet>
#include <QVariantList>

class KFilePlacesModel;
class KNewFileMenu;
class KUrlCompletion;
class MediaBrowserModel;
class PreviewPanel;
namespace KIO {
class PreviewJob;
}

class MediaBrowser : public QQuickWidget
{
    Q_OBJECT
    Q_PROPERTY(QAbstractItemModel *entries READ entries CONSTANT)
    Q_PROPERTY(QObject *preview READ preview CONSTANT)
    Q_PROPERTY(QVariantMap state READ state NOTIFY stateChanged)
    Q_PROPERTY(QVariantList places READ places NOTIFY placesChanged)
    Q_PROPERTY(QVariantList breadcrumbs READ breadcrumbs NOTIFY locationChanged)
    Q_PROPERTY(QStringList filters READ filters CONSTANT)
    Q_PROPERTY(QString imagePrefix READ imagePrefix CONSTANT)
    Q_PROPERTY(QString location READ location NOTIFY locationChanged)
    Q_PROPERTY(QString selectionName READ selectionName NOTIFY selectionChanged)
    Q_PROPERTY(int selectionCount READ selectionCount NOTIFY selectionChanged)
    Q_PROPERTY(bool folderSelected READ folderSelected NOTIFY selectionChanged)

public:
    explicit MediaBrowser(QWidget *parent = nullptr);
    ~MediaBrowser() override;

    const QUrl url() const;
    void setUrl(const QUrl url);
    Q_INVOKABLE void back();
    Q_INVOKABLE void forward();

    QAbstractItemModel *entries() const;
    QObject *preview() const;
    QVariantMap state() const;
    QVariantList places() const;
    QVariantList breadcrumbs() const;
    QStringList filters() const;
    QString imagePrefix() const;
    QString location() const;
    QString selectionName() const;
    int selectionCount() const;
    bool folderSelected() const;
    QPixmap filePixmap(const QString &key, const QSize &size);

    Q_INVOKABLE void navigate(const QString &path);
    Q_INVOKABLE void up();
    Q_INVOKABLE void openPlace(int row);
    Q_INVOKABLE void reload();
    Q_INVOKABLE void setViewMode(int mode);
    Q_INVOKABLE void setSorting(int column, bool descending);
    Q_INVOKABLE void setFilter(int category, const QString &text = {});
    Q_INVOKABLE void zoom(int direction);
    Q_INVOKABLE void setOption(const QString &name, bool enabled);
    Q_INVOKABLE int browserExtent(bool horizontal) const;
    Q_INVOKABLE void saveBrowserExtent(bool horizontal, int extent);
    Q_INVOKABLE void complete(const QString &text, bool directory);
    Q_INVOKABLE void selectFileName(const QString &name);
    Q_INVOKABLE void submitName();
    Q_INVOKABLE void select(int row, int modifiers);
    Q_INVOKABLE void selectAll();
    Q_INVOKABLE void toggleExpanded(int row);
    Q_INVOKABLE void activate(int row);
    Q_INVOKABLE void showContextMenu(int row, const QPointF &position);
    Q_INVOKABLE void importSelection();
    Q_INVOKABLE void startDrag(int row);

public Q_SLOTS:
    void detectShortcutConflicts();

Q_SIGNALS:
    void stateChanged();
    void placesChanged();
    void locationChanged();
    void selectionChanged();
    void currentRowChanged(int row);
    void locationEditRequested();
    void completionReady(const QString &input, const QString &completion, bool directory);

protected:
    void showEvent(QShowEvent *event) override;
    void hideEvent(QHideEvent *event) override;
    void focusInEvent(QFocusEvent *event) override;
    void focusOutEvent(QFocusEvent *event) override;
    bool event(QEvent *event) override;

private:
    void openLocation();
    QUrl resolvePath(const QString &text) const;
    void updateSelection();
    KFileItemList selectedFiles() const;
    void renamingDialog();
    void itemProperties();
    void trashSelection();
    void openExternalFile(const QUrl &url);
    void updateShortcuts(bool focused);
    void loadThumbnails();
    void stopThumbnails();

    MediaBrowserModel *const m_model;
    PreviewPanel *const m_preview;
    KFilePlacesModel *const m_places;
    KNewFileMenu *const m_newFileMenu;
    KUrlCompletion *const m_folderCompletion;
    KUrlCompletion *const m_fileCompletion;
    QString m_folderInput;
    QString m_fileInput;
    const QList<KFileFilter> m_filters;
    const QString m_imageProvider;
    QList<QUrl> m_history;
    int m_historyIndex{-1};
    int m_viewMode{64};
    bool m_previewVisible{true};
    bool m_loading{false};
    QString m_error;
    int m_pendingPlace{-1};
    QCache<QUrl, QPixmap> m_thumbnails{64 * 1024};
    QSet<QUrl> m_thumbnailTried;
    KFileItemList m_thumbnailQueue;
    QPointer<KIO::PreviewJob> m_thumbnailJob;
    bool m_thumbnailScheduled{false};
    QStringList m_previewPlugins;
    QList<QAction *> m_shortcuts;
    QList<QPointer<QAction>> m_conflicts;
    QList<QPointer<QAction>> m_suspendedActions;
};
