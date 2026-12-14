/*
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include <QAbstractListModel>
#include <QAction>
#include <QUndoGroup>
#include <QtQml/qqmlregistration.h>

class UndoHistoryModel final : public QAbstractListModel
{
    Q_OBJECT
    QML_ELEMENT
    QML_UNCREATABLE("UndoHistoryModel is owned by the editor")
    Q_PROPERTY(int currentStep READ currentStep NOTIFY currentStepChanged)
    Q_PROPERTY(QString clearLabel READ clearLabel CONSTANT)
    Q_PROPERTY(bool canClear READ canClear NOTIFY canClearChanged)

public:
    explicit UndoHistoryModel(QUndoGroup &group, QAction &clearAction, QString initialLabel, QObject *parent = nullptr);

    int rowCount(const QModelIndex &parent = {}) const override;
    QVariant data(const QModelIndex &index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;

    int currentStep() const;
    QString clearLabel() const;
    bool canClear() const;
    Q_INVOKABLE void selectStep(int step);
    Q_INVOKABLE void clearHistory();

Q_SIGNALS:
    void currentStepChanged();
    void canClearChanged();

private:
    enum Role { Label = Qt::UserRole + 1, Saved };
    void refresh();
    QUndoGroup &m_group;
    QAction &m_clearAction;
    QString m_initialLabel;
    int m_count = 0;
    int m_currentStep = -1;
    int m_savedStep = -1;
};
