/*
    SPDX-FileCopyrightText: 2022 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "bin/model/markerlistmodel.hpp"

#include <QIdentityProxyModel>
#include <QPersistentModelIndex>
#include <QPointer>
#include "widgets/quickpanel.h"
#include <QTimer>
#include <QUuid>
#include <QVariantMap>

class QAction;
class QConcatenateTablesProxyModel;
class QItemSelectionModel;
class MarkerSortModel;
class ProjectClip;

class GuidesProxyModel : public QIdentityProxyModel
{
    Q_OBJECT

public:
    using QIdentityProxyModel::QIdentityProxyModel;
    enum PanelRole { Timecode = Qt::UserRole + 100, RangeDuration };
    int timecodeOffset{0};
    QHash<int, QByteArray> roleNames() const override;
    QVariant data(const QModelIndex &index, int role) const override;
    QMimeData *mimeData(const QModelIndexList &indexes) const override;
};

class GuidesList : public QuickPanel
{
    Q_OBJECT
    Q_PROPERTY(QAbstractItemModel *entries READ entries CONSTANT)
    Q_PROPERTY(QVariantMap state READ state NOTIFY stateChanged)
    Q_PROPERTY(QString imagePrefix READ imagePrefix CONSTANT)

public:
    enum DisplayMode { ClipMarkers, TimelineMarkers, AllMarkers };
    GuidesList(QObject *parent, QAction *lockAction);
    ~GuidesList() override;
    void setModel(std::weak_ptr<MarkerListModel> model, std::shared_ptr<MarkerSortModel> viewModel);
    void setClipMarkerModel(std::shared_ptr<ProjectClip> clip);
    void setTimecodeOffset(int offset);
    void clear();
    void refreshDar();
    void focusSearch();
    bool hasListFocus() const;

    QAbstractItemModel *entries() const;
    QVariantMap state() const;
    QString imagePrefix() const;
    Q_INVOKABLE void pick(int row, bool extend, bool toggle);
    Q_INVOKABLE void editRow(int row);
    Q_INVOKABLE void dragRow(int row);
    Q_INVOKABLE void filterView(const QString &text);
    Q_INVOKABLE void showAllMarkers(bool enable);
    Q_INVOKABLE void sortView(int column);
    Q_INVOKABLE void changeSortOrder(bool descending);
    Q_INVOKABLE QVariantList categories(bool usedOnly) const;
    Q_INVOKABLE void toggleCategory(int category);
    Q_INVOKABLE void setDefaultCategory(int category);
    Q_INVOKABLE void setSelectZone(bool enabled);
    Q_INVOKABLE void toggleLock();

public Q_SLOTS:
    void removeGuide();
    void selectAll();
    void updateJobProgress();
    void markerActivated(int frame);
    void saveGuides();
    void editGuides();
    void importGuides();
    void addGuide();
    void renameTimeline(const QUuid &uuid, const QString &name);
    void slotShowThumbs(bool show);
    void rebuildThumbs();

Q_SIGNALS:
    void stateChanged();
    void revealRow(int row);
    void configureGuides();

private:
    void editGuide(const QModelIndex &ix);
    void activateMarker(const QModelIndex &ix);
    void rebuildCategories();
    void updateFilter(const QList<int> &categories);
    void rebuildAllMarkers();
    bool handlePanelEvent(QEvent *event) override;
    void buildMissingThumbs();
    void checkGuideChange(const QModelIndex &start, const QModelIndex &end, const QList<int> &roles);
    void fetchMovedThumbs();
    void applyModel(MarkerSortModel *model);
    MarkerSortModel *activeSortModel() const;

    std::weak_ptr<MarkerListModel> m_model;
    GuidesProxyModel *const m_proxy;
    QItemSelectionModel *const m_selection;
    QPointer<MarkerSortModel> m_sortModel;
    QConcatenateTablesProxyModel *m_containerProxy{nullptr};
    std::shared_ptr<MarkerSortModel> m_markerFilterModel;
    QPointer<QAction> m_lockAction;
    const QString m_imageProvider;
    QString m_name;
    QString m_search;
    QPersistentModelIndex m_anchor;
    QUuid m_uuid;
    QList<int> m_lastSelectedGuideCategories;
    QList<int> m_lastSelectedMarkerCategories;
    DisplayMode m_displayMode{TimelineMarkers};
    QTimer m_markerRefreshTimer;
    QList<QPersistentModelIndex> m_indexesToRefresh;
    int m_sortColumn{1};
    int m_thumbnailRevision{0};
    bool m_descending{false};
};
