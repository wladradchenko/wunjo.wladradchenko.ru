// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "mediafiledialog.h"
#include "core.h"
#include "dialogs/userprompt.h"
#include "project/dialogs/projectdialog.h"
#include "widgets/menumodel.h"
#include <KDesktopFile>
#include <KApplicationTrader>
#include <KIO/ChmodJob>
#include <KIO/CopyJob>
#include <KIO/FileUndoManager>
#include <KIO/MkdirJob>
#include <KIO/SimpleJob>
#include <KIO/StoredTransferJob>
#include <KLocalizedString>
#include <QCryptographicHash>
#include <QDir>
#include <QFutureWatcher>
#include <QGuiApplication>
#include <QMimeDatabase>
#include <QRegularExpression>
#include <QStandardPaths>
#include <QWindow>
#include <QtConcurrentRun>

using namespace Qt::StringLiterals;

namespace {
bool validName(const QString &name)
{
    return !name.trimmed().isEmpty() && name != u"." && name != u".." && !name.contains(u'/') && !name.contains(u'\\') && !name.contains(QChar::Null);
}

QUrl childUrl(QUrl folder, const QString &name)
{
    folder = folder.adjusted(QUrl::StripTrailingSlash);
    const auto path = folder.path();
    folder.setPath(path + (path.endsWith(u'/') ? QString() : u"/"_s) + name, QUrl::DecodedMode);
    return folder;
}

QUrl destination(const KFileItem &file, const QString &name)
{
    return childUrl(file.url().adjusted(QUrl::RemoveFilename), name);
}

void monitorJob(KIO::Job *job, QObject *owner)
{
    job->setUiDelegate(nullptr);
    QObject::connect(job, &KJob::result, owner, [job] {
        if (job->error() && job->error() != KJob::KilledJobError) Prompt::error(nullptr, job->errorString());
    });
}

QString extension(const KFileItem &file)
{
    if (file.isDir()) return {};
    const auto name = file.name();
    auto suffix = QMimeDatabase().suffixForFileName(name);
    if (suffix.isEmpty()) suffix = QFileInfo(name).suffix();
    return suffix.isEmpty() || suffix.size() + 1 == name.size() ? QString() : u'.' + suffix;
}

class FileSession final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap initial READ initial CONSTANT)
public:
    FileSession(KFileItemList files, bool properties, QObject *owner)
        : m_files(std::move(files))
        , m_properties(properties)
        , m_owner(owner)
    {
        if (properties && m_files.size() == 1 && !m_files.first().isDir()) {
            m_apps = KApplicationTrader::queryByMimeType(m_files.first().mimetype());
        }
    }

    Q_INVOKABLE void prefer(int index)
    {
        if (index > 0 && index < m_apps.size()) KApplicationTrader::setPreferredService(m_files.first().mimetype(), m_apps.at(index));
    }

    QVariantMap initial() const
    {
        const auto &first = m_files.first();
        const bool one = m_files.size() == 1;
        qint64 size = 0;
        int common = 07777;
        int combined = 0;
        bool directories = false;
        bool permissions = true;
        QString owner = first.user();
        QString group = first.group();
        QVariantList rows;
        for (const auto &file : m_files) {
            if (!file.isDir()) size += file.size();
            directories |= file.isDir();
            permissions &= !file.isLink() && file.permissions() != KFileItem::Unknown;
            common &= file.permissions();
            combined |= file.permissions();
            if (file.user() != owner) owner.clear();
            if (file.group() != group) group.clear();
            rows << QVariantMap{{u"name"_s, file.name()}, {u"url"_s, file.url().toDisplayString(QUrl::PreferLocalFile | QUrl::RemovePassword)}};
        }
        QVariantList details;
        const auto add = [&details](const QString &label, const QString &text) {
            if (!text.isEmpty()) details << QVariantMap{{u"label"_s, label}, {u"value"_s, text}};
        };
        if (one) {
            add(i18n("Type"), first.mimetype());
            add(i18n("Location"), first.url().toDisplayString(QUrl::PreferLocalFile | QUrl::RemovePassword));
            add(i18n("Link target"), first.linkDest());
            add(i18n("Created"), QLocale().toString(first.time(KFileItem::CreationTime), QLocale::ShortFormat));
            add(i18n("Modified"), QLocale().toString(first.time(KFileItem::ModificationTime), QLocale::ShortFormat));
            add(i18n("Accessed"), QLocale().toString(first.time(KFileItem::AccessTime), QLocale::ShortFormat));
        }
        if (!directories || size) add(directories ? i18n("Selected files") : i18n("Size"), i18n("%1 (%2 bytes)", QLocale().formattedDataSize(size), QLocale().toString(size)));
#ifdef Q_OS_WIN
        permissions = false;
#endif
        QStringList apps;
        for (const auto &app : m_apps) apps.append(app->name());
        return {{u"apps"_s, apps}, {u"properties"_s, m_properties}, {u"files"_s, rows}, {u"details"_s, details}, {u"owner"_s, owner}, {u"group"_s, group},
                {u"mode"_s, common}, {u"mixed"_s, combined ^ common}, {u"permissions"_s, permissions}, {u"folders"_s, directories},
                {u"checksum"_s, one && !first.isDir() && first.url().isLocalFile()},
                {u"stem"_s, first.name().size() - extension(first).size()}};
    }

    Q_INVOKABLE QVariantMap preview(const QString &pattern, int start, const QString &find, int position) const
    {
        const auto names = MediaFiles::plannedNames(m_files, pattern, start, find, position);
        if (names.isEmpty()) return {{u"error"_s, i18n("Enter valid, distinct names without path separators.")}};
        bool changed = false;
        for (int i = 0; i < names.size(); ++i) {
            if (names[i] != m_files[i].name()) {
                changed = true;
                break;
            }
        }
        return {{u"names"_s, names}, {u"changed"_s, changed}};
    }

    Q_INVOKABLE QString accept(const QString &pattern, int start, const QString &find, int position)
    {
        const auto names = MediaFiles::plannedNames(m_files, pattern, start, find, position);
        if (names.isEmpty()) return i18n("Check the file names.");
        for (int i = 0; i < names.size(); ++i) {
            if (names[i] == m_files[i].name()) continue;
            const auto url = destination(m_files[i], names[i]);
            if (url.isLocalFile() && QFileInfo::exists(url.toLocalFile())) return i18n("A file named %1 already exists.", names[i]);
        }
        accepted = names;
        return {};
    }

    Q_INVOKABLE void access(int mode, int mask, const QString &owner, const QString &group, bool recursive)
    {
        if (!mask && owner.isEmpty() && group.isEmpty()) return;
        permissionsJob = KIO::chmod(m_files, mode, mask & 07777, owner, group, recursive, KIO::HideProgressInfo);
        monitorJob(permissionsJob, m_owner);
    }

    Q_INVOKABLE void calculate(int algorithm)
    {
        const auto path = m_files.first().url().toLocalFile();
        auto *watcher = new QFutureWatcher<QString>(this);
        connect(watcher, &QFutureWatcher<QString>::finished, this, [this, watcher] {
            Q_EMIT checksumReady(watcher->result());
            watcher->deleteLater();
        });
        watcher->setFuture(QtConcurrent::run([path, algorithm] {
            const QList<QCryptographicHash::Algorithm> types{QCryptographicHash::Sha256, QCryptographicHash::Sha512, QCryptographicHash::Sha1, QCryptographicHash::Md5};
            QFile file(path);
            QCryptographicHash hash(types.value(algorithm, QCryptographicHash::Sha256));
            return file.open(QFile::ReadOnly) && hash.addData(&file) ? QString::fromLatin1(hash.result().toHex()) : QString();
        }));
    }
    QStringList accepted;
    KIO::ChmodJob *permissionsJob{nullptr};
Q_SIGNALS:
    void checksumReady(const QString &value);
private:
    const KFileItemList m_files;
    const bool m_properties;
    QObject *const m_owner;
    KService::List m_apps;
};

void renameFiles(const KFileItemList &files, const QStringList &names, QObject *owner)
{
    for (int i = 0; i < names.size(); ++i) {
        const auto &file = files[i];
        if (names[i] == file.name()) continue;
        const auto target = destination(file, names[i]);
        auto *job = KIO::rename(file.url(), target, KIO::HideProgressInfo);
        monitorJob(job, owner);
        KIO::FileUndoManager::self()->recordJob(KIO::FileUndoManager::Rename, {file.url()}, target, job);
    }
}

void show(const KFileItemList &files, QObject *owner, bool properties)
{
    if (files.isEmpty()) return;
    auto session = std::make_unique<FileSession>(files, properties, owner);
    auto *dialog = session.get();
    ProjectDialog::open(Core::sharedQmlEngine(), QGuiApplication::focusWindow(), owner, u"MediaFileWindow"_s, std::move(session),
        [files, owner, dialog] {
            if (dialog->accepted.isEmpty()) return;
            if (dialog->permissionsJob) {
                QObject::connect(dialog->permissionsJob, &KJob::result, owner, [files, owner, names = dialog->accepted](KJob *job) {
                    if (!job->error()) renameFiles(files, names, owner);
                });
            } else {
                renameFiles(files, dialog->accepted, owner);
            }
        }, Qt::ApplicationModal);
}
}

QStringList MediaFiles::plannedNames(const KFileItemList &files, const QString &pattern, int start, const QString &find, int position)
{
    static const QRegularExpression number(u"#+"_s);
    const auto match = number.match(pattern);
    QSet<QUrl> paths;
    QStringList names;
    for (const auto &file : files) {
        QString name = pattern;
        if (files.size() > 1) {
            const auto suffix = extension(file);
            const auto base = file.name().chopped(suffix.size());
            if (position == 1) {
                name = pattern + base;
            } else if (position == 2) {
                name = base + pattern;
            } else if (!find.isEmpty()) {
                name = QString(base).replace(find, pattern);
            } else {
                const auto index = QString::number(start++).rightJustified(match.capturedLength(), u'0');
                if (match.hasMatch()) name.replace(match.capturedStart(), match.capturedLength(), index);
                else name += index;
            }
            name += suffix;
        }
        if (!validName(name)) return {};
        const auto target = destination(file, name);
        if (paths.contains(target)) return {};
        paths.insert(target);
        names.append(name);
    }
    return names;
}

void MediaFiles::rename(const KFileItemList &files, QObject *owner)
{
    show(files, owner, false);
}

void MediaFiles::properties(const KFileItemList &files, QObject *owner)
{
    show(files, owner, true);
}

void MediaFiles::trash(const KFileItemList &files, QObject *owner)
{
    if (files.isEmpty()) return;
    const auto urls = files.urlList();
    if (Prompt::confirmList(QGuiApplication::focusWindow(), i18np("Move this item to the Trash?", "Move these %1 items to the Trash?", urls.size()),
                            QUrl::toStringList(urls, QUrl::PreferLocalFile | QUrl::RemovePassword), i18n("Move to Trash"), i18n("Move to Trash")) != Prompt::Primary) return;
    auto *job = KIO::trash(urls, KIO::HideProgressInfo);
    monitorJob(job, owner);
    KIO::FileUndoManager::self()->recordJob(KIO::FileUndoManager::Trash, urls, QUrl(u"trash:/"_s), job);
}

void MediaFiles::addCreateMenu(MenuModel *menu, const QUrl &folder, QObject *owner)
{
    auto *create = menu->addMenu(i18n("Create New"));
    const auto ask = [folder](const QString &title, const QString &suggestion) {
        const auto name = Prompt::input(QGuiApplication::focusWindow(), title, i18n("Name"), suggestion);
        if (name.isEmpty()) return QUrl();
        if (!validName(name)) {
            Prompt::error(nullptr, i18n("Enter a name without path separators."));
            return QUrl();
        }
        return childUrl(folder, name);
    };
    create->addAction(QIcon::fromTheme(u"folder-new"_s), i18n("Folder…"), owner, [ask, owner] {
        const auto url = ask(i18n("New Folder"), i18n("New Folder"));
        if (url.isValid()) monitorJob(KIO::mkdir(url), owner);
    });
    create->addAction(QIcon::fromTheme(u"document-new"_s), i18n("Text File…"), owner, [ask, owner] {
        const auto url = ask(i18n("New Text File"), i18n("New File.txt"));
        if (url.isValid()) monitorJob(KIO::storedPut(QByteArray(), url, -1, KIO::HideProgressInfo), owner);
    });
    create->addAction(QIcon::fromTheme(u"edit-link"_s), i18n("Link to File or Directory…"), owner, [ask, owner] {
        const auto target = Prompt::input(QGuiApplication::focusWindow(), i18n("New Link"), i18n("Link target"));
        if (target.isEmpty()) return;
        const auto url = ask(i18n("New Link"), QFileInfo(target).fileName());
        if (url.isValid()) monitorJob(KIO::symlink(target, url, KIO::HideProgressInfo), owner);
    });

    QStringList paths = QStandardPaths::locateAll(QStandardPaths::GenericDataLocation, u"templates"_s, QStandardPaths::LocateDirectory);
    const auto personal = QStandardPaths::writableLocation(QStandardPaths::TemplatesLocation);
    if (!personal.isEmpty() && personal != QDir::homePath()) paths.prepend(personal);
    QSet<QString> seen;
    for (const auto &path : std::as_const(paths)) {
        const auto templates = QDir(path).entryInfoList(QDir::Files | QDir::Readable);
        for (const auto &file : templates) {
            if (seen.contains(file.fileName())) continue;
            seen.insert(file.fileName());
            QFileInfo source = file;
            QString label = file.completeBaseName();
            if (file.suffix() == u"desktop") {
                const KDesktopFile descriptor(file.absoluteFilePath());
                const auto target = descriptor.readUrl();
                if (target.isEmpty() || descriptor.noDisplay()) continue;
                source = QFileInfo(file.dir(), target);
                if (!source.isFile()) continue;
                label = descriptor.readName();
            }
            create->addAction(QIcon::fromTheme(u"document-new"_s), label, owner, [ask, owner, source, label] {
                const auto url = ask(label, source.fileName());
                if (!url.isValid()) return;
                auto *job = KIO::copyAs(QUrl::fromLocalFile(source.absoluteFilePath()), url, KIO::HideProgressInfo);
                monitorJob(job, owner);
                KIO::FileUndoManager::self()->recordCopyJob(job);
            });
        }
    }
}

#include "mediafiledialog.moc"
