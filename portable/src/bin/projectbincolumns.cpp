// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "projectbincolumns.h"
#include "projectbinview.h"
#include <QJsonDocument>
#include <QJsonObject>

using namespace Qt::StringLiterals;
using View = ProjectBinViewModel;
// Preserve the maximum section width supported by the former Qt header.
static constexpr int maximumWidth = (1 << 20) - 1;

ProjectBinColumns::ProjectBinColumns()
    : m_columns(defaultColumns(0, 14))
{
}

QMap<int, ProjectBinColumns::Column> ProjectBinColumns::defaultColumns(int thumbnailWidth, int fontPixels)
{
    return {{View::Name, {qMax(230, thumbnailWidth + 95), true}},
            {View::Date, {140}},
            {View::Description, {180}},
            {View::Rating, {qMax(40, fontPixels * 4)}}};
}

void ProjectBinColumns::restore(const QByteArray &state, int thumbnailWidth, int fontPixels)
{
    m_columns = defaultColumns(thumbnailWidth, fontPixels);
    const auto saved = QJsonDocument::fromJson(state).object();
    for (auto it = m_columns.begin(); it != m_columns.end(); ++it) {
        const auto column = saved.value(QString::number(it.key())).toObject();
        it->width = qBound(40, column.value(u"width"_s).toInt(it->width), maximumWidth);
        it->visible = it.key() == View::Name || column.value(u"visible"_s).toBool();
    }
    Q_EMIT columnsChanged();
}

QByteArray ProjectBinColumns::save() const
{
    QJsonObject saved;
    for (auto it = m_columns.cbegin(); it != m_columns.cend(); ++it) {
        saved.insert(QString::number(it.key()), QJsonObject{{u"width"_s, it->width}, {u"visible"_s, it->visible}});
    }
    return QJsonDocument(saved).toJson(QJsonDocument::Compact);
}

bool ProjectBinColumns::isVisible(int column) const
{
    return m_columns.value(column).visible;
}

int ProjectBinColumns::width(int column) const
{
    return m_columns.value(column).width;
}

void ProjectBinColumns::setVisible(int column, bool visible)
{
    auto it = m_columns.find(column);
    if (it != m_columns.end() && column != View::Name && it->visible != visible) {
        it->visible = visible;
        Q_EMIT columnsChanged();
    }
}

void ProjectBinColumns::resize(int column, int width)
{
    auto it = m_columns.find(column);
    width = qBound(40, width, maximumWidth);
    if (it != m_columns.end() && it->width != width) {
        it->width = width;
        Q_EMIT columnsChanged();
    }
}

void ProjectBinColumns::setSort(int column, Qt::SortOrder order)
{
    if (m_sortColumn != column || m_order != order) {
        m_sortColumn = column;
        m_order = order;
        Q_EMIT sortChanged(column, order);
    }
}
