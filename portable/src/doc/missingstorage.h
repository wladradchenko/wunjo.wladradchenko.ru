// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QDir>
#include <QObject>
#include <QUrl>

class MissingStorage : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QString missingPath MEMBER missingPath CONSTANT)
    Q_PROPERTY(QUrl projectFolder MEMBER projectFolder CONSTANT)

public:
    MissingStorage(const QString &path, const QDir &parentFolder)
        : missingPath(path)
        , projectFolder(QUrl::fromLocalFile(parentFolder.absolutePath()))
        , m_directory(parentFolder)
    {
    }

    Q_INVOKABLE QString localPath(const QUrl &folder) const { return folder.toLocalFile(); }
    Q_INVOKABLE bool choose(const QString &path)
    {
        if (!QDir::isAbsolutePath(path) || !QDir(path).exists()) {
            return false;
        }
        m_directory = QDir(path);
        return true;
    }

    QDir directory() const { return m_directory; }

private:
    const QString missingPath;
    const QUrl projectFolder;
    QDir m_directory;
};
