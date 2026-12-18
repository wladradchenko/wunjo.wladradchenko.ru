// SPDX-FileCopyrightText: 2023 Julius Künzel <julius.kuenzel@kde.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "missingclipscontroller.h"

#include <KLocalizedString>
#include <QFontInfo>
#include <QtConcurrentRun>
#include <algorithm>

using namespace Qt::StringLiterals;
using D = DocumentChecker;

MissingClipsController::MissingClipsController(const std::vector<D::DocumentResource> &items, const QUrl &project)
    : m_folder(project.adjusted(QUrl::RemoveFilename))
    , m_model(items)
    , m_selection(&m_sorted)
{
    m_sorted.setSourceModel(&m_model);
    m_sorted.sort(0, Qt::DescendingOrder);
    connect(&m_selection, &QItemSelectionModel::selectionChanged, this, &MissingClipsController::selectionChanged);
    connect(&m_selection, &QItemSelectionModel::currentChanged, this, &MissingClipsController::selectionChanged);
    connect(&m_search, &QFutureWatcherBase::progressValueChanged, this, &MissingClipsController::progressChanged);
    connect(&m_search, &QFutureWatcherBase::finished, this, &MissingClipsController::finishSearch);
    refresh();
}

MissingClipsController::~MissingClipsController()
{
    m_search.cancel();
}

void MissingClipsController::refresh()
{
    m_missing = m_withProxy = m_removed = m_placeholders = 0;
    m_remote = false;
    m_unavailable.clear();
    QStringList proxies;
    const auto &resources = m_model.resources();
    for (const auto &item : resources) {
        if (item.type == D::Proxy) {
            if (item.status == D::Missing) {
                proxies.append(item.clipId);
            }
            continue;
        }
        switch (item.status) {
        case D::Missing:
            ++m_missing;
            break;
        case D::MissingButProxy:
            ++m_withProxy;
            break;
        case D::Remove:
            ++m_removed;
            break;
        case D::Placeholder:
            ++m_placeholders;
            break;
        case D::Remote:
            m_remote = true;
            break;
        default:
            break;
        }
        if (item.type == D::Clip && (item.status == D::Missing || item.status == D::Placeholder || item.status == D::Remove || item.status == D::Remote)) {
            m_unavailable.insert(item.clipId);
        }
    }
    m_proxies = int(proxies.size());
    m_recoverable = int(std::count_if(proxies.cbegin(), proxies.cend(), [this](const QString &id) { return !m_unavailable.contains(id); }));
    Q_EMIT stateChanged();
}

QString MissingClipsController::summary() const
{
    QStringList messages;
    if (m_missing) {
        messages << i18np("%1 missing item", "%1 missing items", m_missing);
    }
    if (m_withProxy) {
        messages << i18np("%1 source with proxy", "%1 sources with proxies", m_withProxy);
    }
    if (m_placeholders) {
        messages << i18np("%1 placeholder", "%1 placeholders", m_placeholders);
    }
    if (m_removed) {
        messages << i18np("%1 removed item", "%1 removed items", m_removed);
    }
    if (m_proxies) {
        messages << i18np("%1 missing proxy", "%1 missing proxies", m_proxies);
        if (m_recoverable && m_recoverable != m_proxies) {
            messages << i18np("%1 proxy can be recreated", "%1 proxies can be recreated", m_recoverable);
        }
    }
    return messages.join(u", "_s);
}

void MissingClipsController::sort(int column, bool descending)
{
    m_sorted.sort(column, descending ? Qt::DescendingOrder : Qt::AscendingOrder);
}

void MissingClipsController::selectRows(int first, int last, bool toggle)
{
    const auto current = m_sorted.index(last, 0);
    if (!current.isValid() || !m_sorted.index(first, 0).isValid()) {
        return;
    }
    const auto flags = (toggle ? QItemSelectionModel::Toggle : QItemSelectionModel::ClearAndSelect) | QItemSelectionModel::Rows;
    m_selection.setCurrentIndex(current, QItemSelectionModel::NoUpdate);
    m_selection.select(QItemSelection(m_sorted.index(qMin(first, last), 0), m_sorted.index(qMax(first, last), 0)), flags);
}

bool MissingClipsController::canEdit() const
{
    const auto index = currentSource();
    if (!index.isValid()) {
        return false;
    }
    const auto item = m_model.resource(index);
    return item.type != D::Clip || !item.clipId.isEmpty();
}

bool MissingClipsController::canRemove() const
{
    const auto rows = m_selection.selectedRows();
    return !rows.isEmpty() && std::none_of(rows.cbegin(), rows.cend(), [this](const QModelIndex &index) {
        const auto item = m_model.resource(m_sorted.mapToSource(index));
        return item.type == D::TitleFont || item.type == D::TitleImage || item.type == D::Effect || item.type == D::Transition
            || (item.type == D::Clip && item.clipId.isEmpty());
    });
}

void MissingClipsController::removeSelected()
{
    if (m_busy || !canRemove()) {
        return;
    }
    // The proxy can re-sort as soon as the status of the first item changes.
    const auto rows = m_sorted.mapSelectionToSource(m_selection.selection()).indexes();
    for (const auto &index : rows) {
        if (index.column() == 0) {
            m_model.removeItem(index);
        }
    }
    refresh();
}

void MissingClipsController::usePlaceholders()
{
    if (!m_busy && canSearch()) {
        m_model.usePlaceholdersForMissing();
        refresh();
    }
}

QModelIndex MissingClipsController::currentSource() const
{
    const auto current = m_selection.currentIndex();
    if (current.isValid() && m_selection.isRowSelected(current.row())) {
        return m_sorted.mapToSource(current);
    }
    return m_sorted.mapToSource(m_selection.selectedRows().value(0));
}

QVariantMap MissingClipsController::editor() const
{
    const auto index = currentSource();
    if (!index.isValid()) {
        return {};
    }
    const auto item = m_model.resource(index);
    const QString path = item.newFilePath.isEmpty() ? item.originalFilePath : item.newFilePath;
    if (item.type == D::TitleFont) {
        return {{u"font"_s, QFontInfo(QFont(path)).family()}};
    }
    const bool slides = item.type == D::Clip && item.clipType == ClipType::SlideShow;
    const QDir parent = QFileInfo(path).absoluteDir();
    return {{u"slides"_s, slides}, {u"path"_s, slides ? parent.absolutePath() : path},
            {u"folder"_s, parent.exists() ? QUrl::fromLocalFile(parent.absolutePath()) : m_folder}};
}

void MissingClipsController::replace(const QString &value)
{
    const auto index = currentSource();
    if (m_busy || !canEdit() || value.isEmpty()) {
        return;
    }
    const auto item = m_model.resource(index);
    QString path = value;
    bool valid = true;
    const bool slides = item.type == D::Clip && item.clipType == ClipType::SlideShow;
    if (slides) {
        path = QDir(value).absoluteFilePath(QFileInfo(item.originalFilePath).fileName());
        valid = QFileInfo(value).isDir();
    } else if (item.type != D::TitleFont) {
        valid = QFileInfo(value).isFile();
    }
    m_model.replace(index.row(), path, valid ? D::Fixed : D::Missing, slides);
    refresh();
}

void MissingClipsController::search(const QUrl &folder, bool proxies)
{
    if (m_busy || !folder.isLocalFile() || !QFileInfo(folder.toLocalFile()).isDir() || !(proxies ? hasProxies() : canSearch())) {
        return;
    }
    m_busy = true;
    m_timer.start();
    Q_EMIT stateChanged();
    // Search a snapshot. Only the GUI thread reads or modifies the item model.
    m_search.setFuture(QtConcurrent::run([resources = m_model.resources(), dir = QDir(folder.toLocalFile()), proxies](QPromise<QMap<int, QString>> &job) {
        job.setProgressRange(0, int(resources.size()));
        QMap<int, QString> matches;
        for (int row = 0; row < resources.size(); ++row) {
            if (job.isCanceled()) {
                return;
            }
            const auto path = MissingClipsModel::locate(dir, resources.at(row), proxies);
            if (!path.isEmpty()) {
                matches.insert(row, path);
            }
            job.setProgressValue(row + 1);
        }
        job.addResult(matches);
    }));
}

void MissingClipsController::finishSearch()
{
    const auto matches = m_search.result();
    for (auto it = matches.cbegin(); it != matches.cend(); ++it) {
        m_model.replace(it.key(), it.value(), D::Fixed);
    }
    m_busy = false;
    refresh();
    Q_EMIT searchFinished(i18n("Recursive search: done in %1 s", QString::number(m_timer.elapsed() / 1000., 'f', 2)));
}

bool MissingClipsController::accept(bool recreate)
{
    if (!canAccept()) {
        return false;
    }
    m_accepted = true;
    m_recreate = recreate && canRecreate();
    return true;
}

QList<D::DocumentResource> MissingClipsController::items() const
{
    auto result = m_model.resources();
    for (auto &item : result) {
        if (item.type == D::Proxy && item.status == D::Missing) {
            item.status = m_recreate && !m_unavailable.contains(item.clipId) ? D::Reload : D::Remove;
        }
    }
    return result;
}
