// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include "archiveplan.h"
#include <QPromise>

namespace ProjectArchive
{
enum class Format { Folder, TarGz, Zip };

struct Contents {
    QString project;
    QStringList paths;
    qint64 bytes = 0;
    QString error;
};

struct Job {
    QString source;
    QString folder;
    QString xml;
    Selection selection;
    Format format = Format::Folder;
    Contents contents;
    QSet<QString> overwrite;

    bool extracting() const { return xml.isEmpty(); }
    QString projectName() const;
    QString target() const;
    QStringList outputs() const;
    QString run(QPromise<QString> &progress) const;

    static Contents inspect(const QString &path);
};
}
