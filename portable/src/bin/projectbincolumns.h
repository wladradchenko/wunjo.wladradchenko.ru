// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QMap>
#include <QObject>

class ProjectBinColumns final : public QObject
{
    Q_OBJECT
public:
    ProjectBinColumns();
    void restore(const QByteArray &state, int thumbnailWidth, int fontPixels);
    QByteArray save() const;
    bool isVisible(int column) const;
    int width(int column) const;
    int sortColumn() const { return m_sortColumn; }
    Qt::SortOrder sortOrder() const { return m_order; }
    void setVisible(int column, bool visible);
    void resize(int column, int width);
    void setSort(int column, Qt::SortOrder order);

Q_SIGNALS:
    void columnsChanged();
    void sortChanged(int column, Qt::SortOrder order);

private:
    struct Column {
        int width = 0;
        bool visible = false;
    };
    static QMap<int, Column> defaultColumns(int thumbnailWidth, int fontPixels);
    QMap<int, Column> m_columns;
    int m_sortColumn = -1;
    Qt::SortOrder m_order = Qt::AscendingOrder;
};
