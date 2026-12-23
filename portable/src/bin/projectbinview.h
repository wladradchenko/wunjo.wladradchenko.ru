/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once
#include <QMap>
#include <QSize>
#include <QPoint>

#include <QAbstractListModel>
#include <QPersistentModelIndex>
#include "projectbincolumns.h"
#include "widgets/quickpanel.h"
class QDropEvent;
class QDragMoveEvent;
class QDragEnterEvent;
class QMouseEvent;
class QFocusEvent;
#include <QSet>
#include <QtQml/qqmlregistration.h>

class ProjectSortProxyModel;
class ProjectBinPanel;

class ProjectBinViewModel final : public QAbstractListModel
{
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("Project Bin view model is owned by the editor")
    Q_PROPERTY(bool grid MEMBER m_grid NOTIFY layoutOptionsChanged)
    Q_PROPERTY(QSize thumbnailSize MEMBER m_thumbnailSize NOTIFY layoutOptionsChanged)
    Q_PROPERTY(QVariantList columns READ columns NOTIFY layoutOptionsChanged)
    Q_PROPERTY(QVariantMap currentMotion READ currentMotion NOTIFY currentRowChanged)
    Q_PROPERTY(bool hasMotion READ hasMotion NOTIFY currentRowChanged)
    Q_PROPERTY(int currentRow READ currentRow NOTIFY currentRowChanged)

public:
    enum Column { Name = 0, Date = 1, Description = 2, Rating = 7 };
    Q_ENUM(Column)
    explicit ProjectBinViewModel(QObject *parent);
    void setProxy(ProjectSortProxyModel *proxy);
    void setRoot(const QModelIndex &index);
    void setGrid(bool grid);
    void setThumbnailSize(QSize size);
    ProjectBinColumns *header() { return &m_header; }
    QModelIndex root() const;
    QModelIndex modelIndex(int row, int column = Name) const;
    int rowForIndex(const QModelIndex &index) const;
    void revealAncestors(const QModelIndex &index);
    bool isExpanded(const QModelIndex &index) const;
    void setExpanded(const QModelIndex &index, bool expanded);
    void expandAll();
    void collapseAll();
    QIcon iconFor(const QString &itemId) const;
    void setProviderName(QString name);

    int rowCount(const QModelIndex &parent = {}) const override;
    QVariant data(const QModelIndex &index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;
    QVariantList columns() const;
    int currentRow() const;
    QVariantMap currentMotion() const;
    int motionCount() const { return int(m_sources.size()); }
    bool hasMotion() const { return !m_motionRows.isEmpty(); }
    QString motionId(int row) const;
    Q_INVOKABLE void selectScene(const QString &sceneId, const QString &binId);
    Q_INVOKABLE void setMotionSources(const QVariantList &sources);

    Q_INVOKABLE int parentRow(int row) const;
    Q_INVOKABLE void select(int row, int modifiers);
    Q_INVOKABLE void toggleExpanded(int row, bool all);
    void trackEditor(const QModelIndex &index);
    Q_INVOKABLE void commitEdit(const QString &name);
    Q_INVOKABLE void setRating(int row, int stars);
    Q_INVOKABLE void resizeColumn(int column, int width);
    Q_INVOKABLE void sortBy(int column);

Q_SIGNALS:
    void layoutOptionsChanged();
    void currentRowChanged();
    void motionPreviewRequested(const QString &sceneId);
    void motionActivated(const QString &sceneId);

private:
    enum Role {
        Label = Qt::UserRole, Thumbnail, Duration, Depth, Folder, Expanded, HasChildren, Selected,
        Details, TagColors, Usage, Info, RatingValue, AudioVideo, AudioUsed, VideoUsed, Overlay, Progress,
        ProxyClip, Missing, Waiting, Ready, MotionId
    };
    struct Row {
        QPersistentModelIndex index;
        int depth;
        QString sceneId;
    };

    void rebuild();
    void appendRows(const QModelIndex &parent, int depth);
    void updateSelection();

    ProjectSortProxyModel *m_proxy = nullptr;
    ProjectBinColumns m_header;
    QPersistentModelIndex m_root;
    QPersistentModelIndex m_selectionAnchor;
    QPersistentModelIndex m_editIndex;
    QList<Row> m_rows;
    QMap<QString, QVariantMap> m_sources;
    QHash<QString, int> m_motionRows;
    QString m_currentMotion;
    QHash<QPersistentModelIndex, int> m_rowNumber;
    QSet<QString> m_expanded;
    QString m_providerName;
    QSize m_thumbnailSize;
    bool m_grid = false;
};

class ProjectBinView final : public QuickPanel
{
    Q_OBJECT

public:
    explicit ProjectBinView(bool grid, ProjectBinPanel *panel);
    ~ProjectBinView() override;
    void setProjectModel(ProjectSortProxyModel *model);
    ProjectBinViewModel *entries() const { return m_viewModel; }
    void setIconSize(QSize size);
    QSize iconSize() const;
    bool forwardEvent(QEvent *event);
    ProjectBinColumns *header() const;
    QModelIndex rootIndex() const;
    void setRootIndex(const QModelIndex &index);
    QModelIndex indexAt(const QPoint &pos) const;
    QString motionAt(const QPoint &pos) const;
    QRect visualRect(const QModelIndex &index) const;
    bool inViewport(const QPoint &pos) const;
    bool isEditing() const;
    void setHasMedia(bool hasMedia);
    void scrollTo(const QModelIndex &index);
    void setCurrentIndex(const QModelIndex &index);
    void edit(const QModelIndex &index);
    bool isExpanded(const QModelIndex &index) const;
    void setExpanded(const QModelIndex &index, bool expanded);
    void collapse(const QModelIndex &index);
    void expand(const QModelIndex &index);
    void expandAll();
    void collapseAll();

Q_SIGNALS:
    void itemClicked(const QModelIndex &index);
    void focusView();
    void displayBinFrame(const QModelIndex &index, int frame, bool setThumb = false);
    void performDrag(const QModelIndexList &indexes);

protected:
    void focusInEvent(QFocusEvent *event);
    void leaveEvent(QEvent *event);
    void mousePressEvent(QMouseEvent *event);
    void mouseReleaseEvent(QMouseEvent *event);
    void mouseMoveEvent(QMouseEvent *event);
    void dragEnterEvent(QDragEnterEvent *event);
    void dragMoveEvent(QDragMoveEvent *event);
    void dropEvent(QDropEvent *event);

private:
    QVariant invoke(const char *method, const QVariant &argument = {}, const QVariant &second = {}) const;
    void endHover();
    void updateHover(QMouseEvent *event);
    bool acceptsDrop(const QMimeData *mimeData) const;

    ProjectBinViewModel *const m_viewModel;
    ProjectBinPanel *const m_panel;
    void applySearch();
    void applyMediaTypeFilter();
    ProjectSortProxyModel *m_model = nullptr;
    const bool m_grid;
    QSize m_iconSize;
    QPersistentModelIndex m_dragCandidate;
    QPersistentModelIndex m_hoveredIndex;
    QPoint m_dragStart;
    QString m_providerName;
};
