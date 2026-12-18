// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QAbstractItemModel>
#include <QObject>
#include <QKeySequence>
#include <QHash>
#include <QVariantList>

class CommandLayout;
class QWindow;
class QSortFilterProxyModel;

class CommandSettings final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QAbstractItemModel *shortcutTree READ shortcutTree CONSTANT)
    Q_PROPERTY(QStringList schemes READ schemes NOTIFY schemesChanged)
    Q_PROPERTY(QString scheme READ scheme NOTIFY changed)
public:
    explicit CommandSettings(CommandLayout *layout);
    void open(QWindow *parent, bool shortcuts);
    Q_INVOKABLE QVariantList commands() const;
    QAbstractItemModel *shortcutTree();
    Q_INVOKABLE void filterShortcuts(const QString &query);
    QStringList schemes() const;
    QString scheme() const { return m_scheme; }
    Q_INVOKABLE QStringList toolbar(const QString &id, bool defaults) const;
    Q_INVOKABLE bool saveBars(const QStringList &timeline, const QStringList &main, const QVariantMap &overrides);
    Q_INVOKABLE QString capture(int key, int modifiers) const;
    Q_INVOKABLE QString conflict(const QString &id, int slot, const QString &sequence) const;
    Q_INVOKABLE void assign(const QString &id, int slot, const QString &sequence);
    Q_INVOKABLE void reset(const QString &id);
    Q_INVOKABLE bool saveKeys();
    Q_INVOKABLE bool loadScheme(const QString &name);
    Q_INVOKABLE bool saveScheme(const QString &name);
    Q_INVOKABLE bool deleteScheme(const QString &name);
    Q_INVOKABLE bool importScheme();
    Q_INVOKABLE bool exportScheme();
    Q_INVOKABLE void manageSchemes();
    Q_INVOKABLE void printKeys();
    Q_INVOKABLE bool writableScheme(const QString &name) const;
    Q_INVOKABLE QStringList icons() const;
Q_SIGNALS:
    void changed();
    void schemesChanged();
    void failed(const QString &message);
private:
    CommandLayout *const m_layout;
    QWindow *m_parent{nullptr};
    QSortFilterProxyModel *m_shortcutTree{nullptr};
    QHash<QString, QList<QKeySequence>> m_keys;
    QString m_scheme;
};
