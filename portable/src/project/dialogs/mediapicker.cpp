// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "mediapicker.h"
#include "core.h"
#include "dialogs/userprompt.h"
#include "projectdialog.h"

#include <KConfigGroup>
#include <KLocalizedString>
#include <KSharedConfig>
#include <KWindowConfig>
#include <QDir>
#include <QWindow>

using namespace Qt::StringLiterals;

MediaPicker::MediaPicker(QVariantMap initial)
    : ClipJobDialog(std::move(initial))
{
    const auto start = folder(m_initial.value(u"folder"_s).toString());
    m_initial.insert(u"folder"_s, start.isValid() ? start : fileUrl(QDir::homePath()));
    m_initial.insert(u"home"_s, fileUrl(QDir::homePath()));
}

bool MediaPicker::run(QWindow *parent)
{
    auto window = ProjectDialog::createWindow(Core::sharedQmlEngine(), parent, u"MediaPickerWindow"_s, this);
    if (!window) {
        return false;
    }
    auto group = KSharedConfig::openConfig()->group(u"FileDialogSize"_s);
    if (group.exists()) {
        KWindowConfig::restoreWindowSize(window.get(), group);
    }
    ProjectDialog::exec(window.get());
    KWindowConfig::saveWindowSize(window.get(), group);
    return result().has_value();
}

QUrl MediaPicker::folder(const QString &path) const
{
    const QFileInfo info(path);
    return info.isDir() && info.isReadable() ? fileUrl(info.absoluteFilePath()) : QUrl();
}

QUrl MediaPicker::newFolder(QWindow *parent, const QUrl &directory) const
{
    const auto name = Prompt::input(parent, i18n("New Folder"), i18n("Name")).trimmed();
    if (name.isEmpty()) {
        return {};
    }
    const QDir base(directory.toLocalFile());
    if (name == u"." || name == u".." || QFileInfo(name).fileName() != name || !base.mkdir(name)) {
        Prompt::error(parent, i18n("Could not create folder %1.", name));
        return {};
    }
    return folder(base.filePath(name));
}

bool MediaPicker::confirm(QWindow *parent, const QUrl &directory, const QStringList &paths, const QString &fileName, const QVariantMap &options)
{
    if (!directory.isLocalFile()) {
        return false;
    }
    auto values = options;
    if (m_initial.value(u"saving"_s).toBool()) {
        if (fileName.trimmed().isEmpty()) {
            return false;
        }
        QString path = QDir(directory.toLocalFile()).absoluteFilePath(fileName);
        // Confirm the final destination, including the extension that will be written.
        const auto extensions = m_initial.value(u"extensions"_s).toStringList();
        if (!extensions.isEmpty() && !extensions.contains(QFileInfo(path).suffix(), Qt::CaseInsensitive)) {
            const auto extension = extensions.value(options.value(u"filterIndex"_s).toInt(), extensions.first());
            if (!extension.isEmpty()) {
                path += u'.' + extension;
            }
        }
        const QFileInfo target(path);
        if (target.isDir() || !QFileInfo(target.absolutePath()).isWritable() || (target.exists() && !target.isWritable())) {
            Prompt::error(parent, i18n("Cannot write to %1.", path));
            return false;
        }
        if (target.exists() && Prompt::choose(parent, i18n("File %1 already exists. Overwrite?", path), m_initial.value(u"title"_s).toString(),
                                               i18n("Overwrite"), i18n("Cancel")) != Prompt::Primary) {
            return false;
        }
        values.insert(u"path"_s, path);
    } else {
        const bool opening = m_initial.value(u"opening"_s).toBool();
        if (paths.isEmpty() || (opening && !m_initial.value(u"multiple"_s).toBool() && paths.size() != 1)) {
            return false;
        }
        const bool allowDirectories = !opening && !m_initial.value(u"attachments"_s).toBool();
        QList<QUrl> urls;
        for (const auto &path : paths) {
            const QFileInfo info(path);
            if (!info.isReadable() || (!info.isFile() && !(allowDirectories && info.isDir()))) {
                Prompt::error(parent, i18n("Cannot read %1.", path));
                return false;
            }
            urls.append(fileUrl(info.absoluteFilePath()));
        }
        values.insert(u"urls"_s, QVariant::fromValue(urls));
    }
    accept(values);
    return true;
}
