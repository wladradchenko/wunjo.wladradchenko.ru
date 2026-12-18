// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QAction>
#include <QStringList>
#include <functional>

enum class ResourceKind { Effects, Wipes, Luts, Titles, RenderPresets, Shortcuts };

class LocalResources final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QString title READ title CONSTANT)
    Q_PROPERTY(QString formats READ formats CONSTANT)
    Q_PROPERTY(QStringList files READ files NOTIFY changed)

public:
    explicit LocalResources(ResourceKind kind, const QString &activeScheme = {});
    static void open(ResourceKind kind, QObject *context, std::function<void()> reload, const QString &activeScheme = {});
    static QAction *action(ResourceKind kind, QObject *context, std::function<void()> reload);

    QString title() const;
    QString formats() const;
    QStringList files() const;
    QString importFile(const QString &path);
    Q_INVOKABLE void browse();
    Q_INVOKABLE void remove(const QString &name);
    Q_INVOKABLE bool isActive(const QString &name) const;

Q_SIGNALS:
    void changed();

private:
    bool accepts(const QString &name) const;
    const ResourceKind m_kind;
    const QString m_folder;
    const QStringList m_patterns;
    const QString m_activeScheme;
};
