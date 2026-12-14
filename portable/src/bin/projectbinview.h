/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QAbstractListModel>
#include <QPersistentModelIndex>
#include <QQuickWidget>
#include <QSet>
#include <QtQml/qqmlregistration.h>

class ProjectSortProxyModel;
class QHeaderView;

class ProjectBinViewModel final : public QAbstractListModel
{
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("Project Bin view model is owned by the editor")
    Q_PROPERTY(bool grid MEMBER m_grid NOTIFY layoutOptionsChanged)
    Q_PROPERTY(QSize thumbnailSize MEMBER m_thumbnailSize NOTIFY layoutOptionsChanged)
    Q_PROPERTY(QVariantList columns READ columns NOTIFY layoutOptionsChanged)
    Q_PROPERTY(int currentRow READ currentRow NOTIFY currentRowChanged)

public:
    enum Column { Name = 0, Date = 1, Description = 2, Rating = 7 };
    Q_ENUM(Column)
    explicit ProjectBinViewModel(QObject *parent);
    void setProxy(ProjectSortProxyModel *proxy);
    void setRoot(const QModelIndex &index);
    void setGrid(bool grid);
    void setThumbnailSize(QSize size);
    void setHeader(QHeaderView *header);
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

private:
    enum Role {
        Label = Qt::UserRole, Thumbnail, Duration, Depth, Folder, Expanded, HasChildren, Selected,
        Details, TagColors, Usage, Info, RatingValue, AudioVideo, AudioUsed, VideoUsed, Overlay, Progress,
        ProxyClip, Missing, Waiting, Ready
    };
    struct Row {
        QPersistentModelIndex index;
        int depth;
    };

    void rebuild();
    void appendRows(const QModelIndex &parent, int depth);
    void updateSelection();

    ProjectSortProxyModel *m_proxy = nullptr;
    QHeaderView *m_header = nullptr;
    QPersistentModelIndex m_root;
    QPersistentModelIndex m_selectionAnchor;
    QPersistentModelIndex m_editIndex;
    QList<Row> m_rows;
    QHash<QPersistentModelIndex, int> m_rowNumber;
    QSet<QString> m_expanded;
    QString m_providerName;
    QSize m_thumbnailSize;
    bool m_grid = false;
};

class ProjectBinView final : public QQuickWidget
{
    Q_OBJECT

public:
    explicit ProjectBinView(bool grid, QWidget *parent);
    ~ProjectBinView() override;
    void setProjectModel(ProjectSortProxyModel *model);
    void setIconSize(QSize size);
    QSize iconSize() const;
    QWidget *viewport();
    QHeaderView *header() const;
    QModelIndex rootIndex() const;
    void setRootIndex(const QModelIndex &index);
    QModelIndex indexAt(const QPoint &pos) const;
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
    void setColumnHidden(int column, bool hidden);
    bool isColumnHidden(int column) const;

Q_SIGNALS:
    void itemClicked(const QModelIndex &index);
    void focusView();
    void displayBinFrame(const QModelIndex &index, int frame, bool setThumb = false);
    void performDrag(const QModelIndexList &indexes);

protected:
    void focusInEvent(QFocusEvent *event) override;
    void leaveEvent(QEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void dragEnterEvent(QDragEnterEvent *event) override;
    void dragMoveEvent(QDragMoveEvent *event) override;
    void dropEvent(QDropEvent *event) override;

private:
    QVariant invoke(const char *method, const QVariant &argument = {}, const QVariant &second = {}) const;
    void endHover();
    void updateHover(QMouseEvent *event);
    bool acceptsDrop(const QMimeData *mimeData) const;

    ProjectBinViewModel *const m_viewModel;
    QHeaderView *const m_header;
    ProjectSortProxyModel *m_model = nullptr;
    const bool m_grid;
    QSize m_iconSize;
    QModelIndexList m_dragIndexes;
    QPersistentModelIndex m_hoveredIndex;
    QPoint m_dragStart;
    QString m_providerName;
};
