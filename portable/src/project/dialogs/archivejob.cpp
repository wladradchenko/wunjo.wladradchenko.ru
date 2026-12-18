// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "archivejob.h"

#include <KArchiveDirectory>
#include <KArchiveFile>
#include <QTemporaryDir>
#include <filesystem>
#include <KLocalizedString>
#include <KTar>
#include <KZip>
#include <QBuffer>
#include <QDir>
#include <QDomDocument>
#include <limits>
#include <QMimeDatabase>
#include <QSaveFile>
#include <memory>

using namespace Qt::StringLiterals;
namespace ProjectArchive
{
namespace
{
std::unique_ptr<KArchive> openReader(const QString &path)
{
    if (QMimeDatabase().mimeTypeForFile(path).inherits(u"application/x-compressed-tar"_s)) {
        return std::make_unique<KTar>(path);
    }
    return std::make_unique<KZip>(path);
}

bool listFiles(const KArchiveDirectory *directory, const QString &prefix, Contents &result)
{
    const auto entries = directory->entries();
    for (const auto &name : entries) {
        const auto *entry = directory->entry(name);
        if (!entry || name.isEmpty() || name == u"." || name == u".." || name.contains(u'/') || name.contains(u'\\')
            || name.contains(u':') || !entry->symLinkTarget().isEmpty()) {
            return false;
        }
        const QString path = prefix + name;
        if (entry->isDirectory()) {
            if (!listFiles(static_cast<const KArchiveDirectory *>(entry), path + u'/', result)) {
                return false;
            }
        } else if (entry->isFile()) {
            const auto size = static_cast<const KArchiveFile *>(entry)->size();
            if (size < 0 || size > std::numeric_limits<qint64>::max() - result.bytes) {
                return false;
            }
            result.bytes += size;
            result.paths.append(path);
            if (prefix.isEmpty() && name.endsWith(u".wmproj") && result.project.isEmpty()) {
                result.project = name;
            }
        }
    }
    return true;
}

class Transfer
{
public:
    Transfer(const Job &job, QPromise<QString> &progress)
        : m_job(job)
        , m_progress(progress)
        , m_total(job.extracting() ? job.contents.bytes : job.selection.bytes)
    {
        m_progress.setProgressRange(0, 100);
    }

    QString create();
    QString extract();

private:
    QString copy(QIODevice &input, const QString &name, KArchive *archive = nullptr);
    QString writeXml(QByteArray data, const QString &name, KArchive *archive);
    QString writeFiles(KArchive *archive);
    const Job &m_job;
    QPromise<QString> &m_progress;
    qint64 m_total;
    qint64 m_done = 0;
};

QString Transfer::copy(QIODevice &input, const QString &name, KArchive *archive)
{
    const auto error = i18n("Cannot write to file %1.", name);
    const auto size = input.size();
    if (size < 0) {
        return i18n("Cannot read file %1", name);
    }
    const QDir root(m_job.folder);
    const QString destination = root.filePath(name);
    QSaveFile output(destination);
    if (archive) {
        if (!archive->prepareWriting(name, {}, {}, size)) {
            return error;
        }
    } else {
        QDir dir = root;
        const auto parts = name.split(u'/');
        for (const auto &part : parts) {
            const QFileInfo info(dir, part);
            if (part.isEmpty() || part == u"." || part == u".." || info.isSymLink()) {
                return i18n("Invalid destination: %1", destination);
            }
            dir.setPath(info.absoluteFilePath());
        }
        if (QFileInfo::exists(destination) && !m_job.overwrite.contains(name)) {
            return i18n("File %1 already exists.", destination);
        }
        if (!root.mkpath(QFileInfo(destination).absolutePath()) || !output.open(QIODevice::WriteOnly)) {
            return i18n("Cannot write to file %1. %2", destination, output.errorString());
        }
    }

    QByteArray buffer(256 * 1024, Qt::Uninitialized);
    qint64 written = 0;
    while (written < size) {
        if (m_progress.isCanceled()) {
            return i18n("Operation canceled.");
        }
        const auto count = input.read(buffer.data(), qMin<qint64>(buffer.size(), size - written));
        if (count <= 0 || (archive ? !archive->writeData(buffer.constData(), count) : output.write(buffer.constData(), count) != count)) {
            return error;
        }
        written += count;
        m_done += count;
        const int percent = m_total > 0 ? int(qMin(99., 100. * m_done / m_total)) : 0;
        m_progress.setProgressValueAndText(percent, name);
    }
    if (m_progress.isCanceled()) {
        return i18n("Operation canceled.");
    }
    return (archive ? archive->finishWriting(written) : output.commit()) ? QString() : error;
}

QString Transfer::writeXml(QByteArray data, const QString &name, KArchive *archive)
{
    QBuffer buffer(&data);
    if (data.isEmpty() || !buffer.open(QIODevice::ReadOnly)) {
        return i18n("There was an error processing project file") + u'\n' + name;
    }
    return copy(buffer, name, archive);
}

QString Transfer::writeFiles(KArchive *archive)
{
    for (const auto &file : m_job.selection.files) {
        QFile input(file.source);
        if (!input.open(QIODevice::ReadOnly)) {
            return i18n("Cannot open file %1", file.source);
        }
        QString error;
        if (file.kind == Kind::Title || file.kind == Kind::Playlist) {
            const auto data = m_job.selection.rewrite(QString::fromUtf8(input.readAll()), m_job.folder, archive != nullptr, file.kind);
            error = writeXml(data, file.destination, archive);
        } else {
            error = copy(input, file.destination, archive);
        }
        if (!error.isEmpty()) {
            return error;
        }
    }
    const auto project = m_job.selection.rewrite(m_job.xml, m_job.folder, archive != nullptr, Kind::Other);
    if (!archive) {
        QFile source(m_job.source);
        if (!source.open(QIODevice::ReadOnly)) {
            return i18n("Cannot read the original project file %1. %2", source.fileName(), source.errorString());
        }
        const auto error = copy(source, m_job.projectName() + u"-backup.wmproj"_s);
        if (!error.isEmpty()) {
            return error;
        }
    }
    return writeXml(project, m_job.projectName() + u".wmproj"_s, archive);
}

QString Transfer::create()
{
    if (m_job.format == Format::Folder) {
        return writeFiles(nullptr);
    }
    const auto name = m_job.target();
    const QString path = QDir(m_job.folder).filePath(name);
    if (QFileInfo(path).isSymLink() || (QFileInfo::exists(path) && !m_job.overwrite.contains(name))) {
        return i18n("File %1 already exists.", path);
    }
    // KArchive finalizes its stream even after a canceled transfer. Publish only a complete result.
    QTemporaryDir staging(QDir(m_job.folder).filePath(u".wunjo-archive-XXXXXX"_s));
    if (!staging.isValid()) {
        return staging.errorString();
    }
    const auto staged = staging.filePath(name);
    std::unique_ptr<KArchive> archive;
    if (m_job.format == Format::Zip) {
        archive = std::make_unique<KZip>(staged);
    } else {
        archive = std::make_unique<KTar>(staged, u"application/x-gzip"_s);
    }
    if (!archive->open(QIODevice::WriteOnly)) {
        return i18n("Cannot open archive file %1", path);
    }
    const auto error = writeFiles(archive.get());
    const bool closed = archive->close();
    if (!error.isEmpty()) {
        return error;
    }
    if (!closed || m_progress.isCanceled()) {
        return i18n("Cannot write to file %1. %2", path, archive->errorString());
    }
    std::error_code ec;
    if (m_job.overwrite.contains(name)) {
        std::filesystem::rename(QFileInfo(staged).filesystemFilePath(), QFileInfo(path).filesystemFilePath(), ec);
    } else if (!QFile::rename(staged, path)) {
        return i18n("Cannot write to file %1.", path);
    }
    if (ec) {
        return i18n("Cannot write to file %1. %2", path, QString::fromStdString(ec.message()));
    }
    return {};
}

QString Transfer::extract()
{
    auto archive = openReader(m_job.source);
    if (!archive->open(QIODevice::ReadOnly)) {
        return i18n("Cannot open archive file %1", m_job.source);
    }
    for (const auto &name : m_job.contents.paths) {
        const auto *entry = archive->directory()->file(name);
        if (!entry || !entry->symLinkTarget().isEmpty()) {
            return i18n("Cannot open file %1", name);
        }
        std::unique_ptr<QIODevice> stream(entry->createDevice());
        if (!stream || !stream->isReadable()) {
            return i18n("Cannot open file %1", name);
        }
        QString error;
        if (stream->size() != entry->size()) {
            return i18n("Cannot read file %1", name);
        }
        if (name == m_job.contents.project) {
            QByteArray xml = stream->readAll();
            if (xml.size() != entry->size() || !QDomDocument().setContent(xml)) {
                return i18n("Cannot open project file %1", name);
            }
            xml.replace("$CURRENTPATH", m_job.folder.toHtmlEscaped().toUtf8());
            error = writeXml(xml, name, nullptr);
        } else {
            error = copy(*stream, name);
        }
        if (!error.isEmpty()) {
            return error;
        }
    }
    return {};
}
}

Contents Job::inspect(const QString &path)
{
    Contents result;
    auto archive = openReader(path);
    if (!archive->open(QIODevice::ReadOnly)) {
        result.error = i18n("Cannot open archive file:\n %1", path);
    } else if (!listFiles(archive->directory(), {}, result) || result.project.isEmpty()) {
        result.error = i18n("File %1\n is not an archived Wunjo project", path);
    }
    return result;
}

QString Job::projectName() const
{
    return QFileInfo(source).completeBaseName();
}

QString Job::target() const
{
    if (extracting()) {
        return contents.project;
    }
    return projectName() + (format == Format::Zip ? u".zip"_s : format == Format::TarGz ? u".tar.gz"_s : u".wmproj"_s);
}

QStringList Job::outputs() const
{
    if (extracting()) {
        return contents.paths;
    }
    QStringList paths{target()};
    if (format == Format::Folder) {
        paths << projectName() + u"-backup.wmproj"_s;
        for (const auto &file : selection.files) {
            paths << file.destination;
        }
    }
    return paths;
}

QString Job::run(QPromise<QString> &progress) const
{
    Transfer transfer(*this, progress);
    return extracting() ? transfer.extract() : transfer.create();
}
}
