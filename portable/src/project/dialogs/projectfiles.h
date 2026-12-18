// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include <QObject>
#include <QUrl>
#include <QVariantMap>

class WunjoDoc;

class ProjectFiles : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap report READ report NOTIFY changed)

public:
    ProjectFiles(WunjoDoc *doc, QObject *parent);
    QVariantMap report() const { return m_report; }
    Q_INVOKABLE QStringList unusedFiles();
    Q_INVOKABLE void removeUnused();
    Q_INVOKABLE QString exportText(const QUrl &url, const QString &folder, const QString &profile) const;
    // Return original slideshow references separately when the caller needs the actual frames.
    static QStringList extractPlaylistUrls(const QString &path, QStringList *slideshows = nullptr);

Q_SIGNALS:
    void changed();

private:
    void refresh();
    WunjoDoc *m_doc;
    QVariantMap m_report;
    QStringList m_ids;
    QStringList m_files;
};
