// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>
#include <filesystem>

// Keep the original file intact until the encoder finishes. Preserve the extension for format detection.
class ClipJobOutput
{
public:
    ClipJobOutput(const QString &destination, bool overwrite)
        : m_target(destination)
        , m_directory(m_target.absoluteDir().filePath(QStringLiteral(".wunjo-XXXXXX")))
        , m_overwrite(overwrite)
    {
    }

    QString path() const { return m_directory.isValid() ? m_directory.filePath(m_target.fileName()) : QString(); }

    bool commit() const
    {
        const QFileInfo staged(path());
        if (!staged.isFile() || staged.size() == 0) {
            return false;
        }
        if (!m_overwrite) {
            return QFile::rename(staged.absoluteFilePath(), m_target.absoluteFilePath());
        }
        std::error_code error;
        std::filesystem::rename(staged.filesystemFilePath(), m_target.filesystemFilePath(), error);
        return !error;
    }

private:
    const QFileInfo m_target;
    QTemporaryDir m_directory;
    const bool m_overwrite;
};
