// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include <QObject>
#include <QVariantMap>
#include <array>

class WunjoDoc;

class ProjectCache : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap report READ report NOTIFY changed)

public:
    ProjectCache(WunjoDoc *doc, QObject *parent);
    QVariantMap report() const;
    QString currentPath() const;
    QString clearCurrentFolder(const QString &expectedPath);
    Q_INVOKABLE void openFolder() const;
    Q_INVOKABLE QString confirmation(int index);
    Q_INVOKABLE QString clear(int index);
    Q_INVOKABLE void refresh();

Q_SIGNALS:
    void changed();
    void disableProxies();
    void disablePreview();

private:
    QString path(int index) const;
    WunjoDoc *m_doc;
    std::array<quint64, 5> m_sizes{};
    int m_generation = 0;
    QStringList m_proxies;
    QString m_confirmedPath;
};
