// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "filepicker.h"
#include "core.h"
#include "dialogs/userprompt.h"
#include "projectdialog.h"

#include <KLocalizedString>
#include <QDir>
#include <QEventLoop>
#include <QFileInfo>
#include <QGuiApplication>
#include <QPointer>
#include <QQmlComponent>
#include <QQmlEngine>
#include <QWindow>
#include <memory>

using namespace Qt::StringLiterals;

namespace {
std::unique_ptr<QObject> choose(const QString &module, const QString &type, QVariantMap properties, QWindow *owner)
{
    if (!owner || !owner->isVisible()) {
        owner = QGuiApplication::focusWindow();
    }
    owner = ProjectDialog::persistentOwner(owner);
    QQmlComponent component(Core::sharedQmlEngine());
    component.loadFromModule(module, type);
    properties.insert(u"parentWindow"_s, QVariant::fromValue(owner));
    properties.insert(u"modality"_s, Qt::ApplicationModal);
    std::unique_ptr<QObject> dialog(component.createWithInitialProperties(properties));
    if (!dialog) {
        qWarning().noquote() << component.errorString();
        return {};
    }
    QEventLoop loop;
    QObject::connect(dialog.get(), SIGNAL(accepted()), &loop, SLOT(quit()));
    QObject::connect(dialog.get(), SIGNAL(rejected()), &loop, SLOT(quit()));
    if (owner) {
        QObject::connect(owner, &QObject::destroyed, &loop, &QEventLoop::quit);
    }
    if (!QMetaObject::invokeMethod(dialog.get(), "open")) {
        return {};
    }
    if (dialog->property("visible").toBool()) {
        loop.exec();
    }
    if (!dialog->property("result").toInt()) {
        return {};
    }
    return dialog;
}

std::unique_ptr<QObject> fileDialog(const QString &title, const QString &path, const QString &filters, bool saving, bool multiple, QWindow *owner)
{
    const QFileInfo initial(path.isEmpty() ? QDir::homePath() : path);
    const QDir folder = initial.isDir() ? QDir(initial.absoluteFilePath()) : initial.absoluteDir();
    const QDir start = folder.exists() ? folder : QDir::home();
    QVariantMap properties{{u"title"_s, title}, {u"saving"_s, saving}, {u"multiple"_s, multiple},
                           {u"currentFolder"_s, QUrl::fromLocalFile(start.absolutePath())},
                           {u"nameFilters"_s, filters.split(u";;"_s, Qt::SkipEmptyParts)}};
    if (saving && !initial.isDir() && !initial.fileName().isEmpty()) {
        properties.insert(u"suggestedFile"_s, QUrl::fromLocalFile(start.filePath(initial.fileName())));
    }
    return choose(u"online.wunjo.make"_s, u"LocalFileDialog"_s, properties, owner);
}
}

QUrl FilePicker::openUrl(const QString &title, const QString &path, const QString &filters)
{
    const auto picker = fileDialog(title, path, filters, false, false, nullptr);
    const auto file = picker ? picker->property("selectedFile").toUrl() : QUrl();
    return file.isLocalFile() ? file : QUrl();
}

QString FilePicker::open(const QString &title, const QString &path, const QString &filters)
{
    return openUrl(title, path, filters).toLocalFile();
}

QList<QUrl> FilePicker::openUrls(const QString &title, const QString &path, const QString &filters, QWindow *owner)
{
    const auto picker = fileDialog(title, path, filters, false, true, owner);
    if (!picker) {
        return {};
    }
    auto urls = picker->property("selectedFiles").value<QList<QUrl>>();
    urls.removeIf([](const QUrl &url) { return !url.isLocalFile(); });
    return urls;
}

QStringList FilePicker::openMany(const QString &title, const QString &path, const QString &filters)
{
    QStringList result;
    const auto urls = openUrls(title, path, filters);
    for (const auto &url : urls) {
        result.append(url.toLocalFile());
    }
    return result;
}

QString FilePicker::save(const QString &title, const QString &path, const QString &filters, const QStringList &extensions, QWindow *owner)
{
    const QPointer<QWindow> parent(owner);
    const auto picker = fileDialog(title, path, filters, true, false, owner);
    if (!picker) {
        return {};
    }
    QString target = picker->property("selectedFile").toUrl().toLocalFile();
    if (target.isEmpty()) {
        return {};
    }
    if (extensions.isEmpty() || extensions.contains(QFileInfo(target).suffix(), Qt::CaseInsensitive)) {
        return target;
    }
    int index = picker->property("filterIndex").toInt();
    // Some desktop portals return no filter. Never guess a subtitle format
    // when neither the filename nor the dialog identified it.
    if (index < 0 && extensions.size() == 2) {
        const auto format = Prompt::chooseOrCancel(parent, i18n("Choose a file format"), title, extensions.first().toUpper(), extensions.last().toUpper());
        if (format == Prompt::Cancel) {
            return {};
        }
        index = format == Prompt::Secondary ? 1 : 0;
    }
    // The OS only confirmed the name it returned, before adding the suffix.
    const QString suffix = extensions.value(index, extensions.first());
    if (!suffix.isEmpty()) {
        target += u'.' + suffix;
        if (QFileInfo::exists(target)
            && Prompt::choose(parent, i18n("File %1 already exists. Overwrite?", target), title, i18n("Overwrite"), i18n("Cancel")) != Prompt::Primary) {
            return {};
        }
    }
    return target;
}

QColor FilePicker::color(const QString &title, const QColor &initial)
{
    auto picker = choose(u"QtQuick.Dialogs"_s, u"ColorDialog"_s, {{u"title"_s, title}, {u"selectedColor"_s, initial}}, nullptr);
    return picker ? picker->property("selectedColor").value<QColor>() : QColor();
}

QString FilePicker::folder(const QString &title, const QString &path, QWindow *owner)
{
    const auto start = QDir(path).exists() ? QDir(path).absolutePath() : QDir::homePath();
    auto picker = choose(u"QtQuick.Dialogs"_s, u"FolderDialog"_s, {{u"title"_s, title}, {u"currentFolder"_s, QUrl::fromLocalFile(start)}}, owner);
    return picker ? picker->property("selectedFolder").toUrl().toLocalFile() : QString();
}

QString FilePicker::resolveConflict(const QString &path)
{
    if (!QFileInfo::exists(path)) {
        return path;
    }
    return save(i18n("File already exists"), path, {}, {QFileInfo(path).suffix()});
}
