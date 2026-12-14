/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "undohistorymodel.h"

#include <QUndoStack>
#include <utility>

UndoHistoryModel::UndoHistoryModel(QUndoGroup &group, QAction &clearAction, QString initialLabel, QObject *parent)
    : QAbstractListModel(parent)
    , m_group(group)
    , m_clearAction(clearAction)
    , m_initialLabel(std::move(initialLabel))
{
    connect(&m_clearAction, &QAction::enabledChanged, this, &UndoHistoryModel::canClearChanged);
    connect(&m_group, &QUndoGroup::indexChanged, this, &UndoHistoryModel::refresh);
    connect(&m_group, &QUndoGroup::activeStackChanged, this, &UndoHistoryModel::refresh);
    connect(&m_group, &QUndoGroup::cleanChanged, this, &UndoHistoryModel::refresh);
    refresh();
}

int UndoHistoryModel::rowCount(const QModelIndex &parent) const
{
    return parent.isValid() ? 0 : m_count;
}

QVariant UndoHistoryModel::data(const QModelIndex &index, int role) const
{
    if (!checkIndex(index, CheckIndexOption::IndexIsValid) || !m_group.activeStack()) {
        return {};
    }
    switch (role) {
    case Label:
        return index.row() == 0 ? m_initialLabel : m_group.activeStack()->text(index.row() - 1);
    case Saved:
        return index.row() == m_savedStep;
    default:
        return {};
    }
}

QHash<int, QByteArray> UndoHistoryModel::roleNames() const
{
    return {{Label, "label"}, {Saved, "saved"}};
}

int UndoHistoryModel::currentStep() const
{
    return m_currentStep;
}

QString UndoHistoryModel::clearLabel() const
{
    return m_clearAction.text();
}

bool UndoHistoryModel::canClear() const
{
    return m_clearAction.isEnabled();
}

void UndoHistoryModel::clearHistory()
{
    if (canClear()) {
        m_clearAction.trigger();
    }
}

void UndoHistoryModel::selectStep(int step)
{
    if (auto *stack = m_group.activeStack(); stack && step >= 0 && step <= stack->count()) {
        stack->setIndex(step);
    }
}

void UndoHistoryModel::refresh()
{
    const auto *stack = m_group.activeStack();
    const int previousStep = m_currentStep;
    beginResetModel();
    m_count = stack ? stack->count() + 1 : 0;
    m_currentStep = stack ? stack->index() : -1;
    m_savedStep = stack ? stack->cleanIndex() : -1;
    endResetModel();
    if (previousStep != m_currentStep) {
        Q_EMIT currentStepChanged();
    }
}
