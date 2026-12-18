// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QHash>
#include <QMap>
#include <QSet>
#include <QVariantList>

namespace ProjectArchive
{
enum class Kind { Video, Audio, Image, Slideshow, Title, Playlist, Other, Luma, Proxy, Subtitle };

struct File {
    QString source;
    QString destination;
    Kind kind;
    qint64 size;
};

struct Selection {
    QList<File> files;
    QHash<QString, QString> paths;
    QVariantList groups;
    QSet<QString> excludedIds;
    qint64 bytes = 0;
    int missing = 0;
    QByteArray rewrite(const QString &xml, const QString &folder, bool compressed, Kind kind) const;
};

class Plan
{
public:
    static Plan current(const QString &xml, const QStringList &lumas, const QStringList &effects);
    void add(Kind kind, const QString &source, const QString &id = {}, bool used = true);
    Selection select(bool proxyOnly, bool timelineOnly) const;
    QString sourceProject;
    QString xml;
    bool modified = false;
    QSet<QString> unusedIds;

private:
    struct Clip {
        QString id;
        QString source;
        QString destination;
        QList<File> files;
        bool used;
    };
    QMap<Kind, QList<Clip>> m_clips;
    QSet<QString> m_proxyIds;
    QMap<Kind, QSet<QString>> m_names;
};
}
