// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "filepicker.h"
#include "mediapicker.h"
#include "core.h"

#include <KLocalizedString>
#include <QDir>
#include <QEventLoop>
#include <QFileInfo>
#include <QGuiApplication>
#include <QQmlComponent>
#include <QQmlEngine>
#include <QWindow>

using namespace Qt::StringLiterals;

namespace {
std::unique_ptr<QObject> choose(const QString &module, const QString &type, QVariantMap properties, QWindow *owner)
{
    QQmlComponent component(Core::sharedQmlEngine());
    component.loadFromModule(module, type);
    if (!owner) {
        owner = QGuiApplication::focusWindow();
    }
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
    QMetaObject::invokeMethod(dialog.get(), "open");
    if (dialog->property("visible").toBool()) {
        loop.exec();
    }
    if (!dialog->property("result").toInt()) {
        return {};
    }
    return dialog;
}

QList<QUrl> files(bool multiple, const QString &title, const QString &path, const QString &filters)
{
    const QFileInfo info(path.isEmpty() ? QDir::homePath() : path);
    const auto folder = QUrl::fromLocalFile(info.isDir() ? info.absoluteFilePath() : info.absolutePath());
    const QVariantMap properties{{u"title"_s, title}, {u"multiple"_s, multiple}, {u"currentFolder"_s, folder},
                                 {u"nameFilters"_s, filters.split(u";;"_s, Qt::SkipEmptyParts)}};
    auto picker = choose(u"online.wunjo.make"_s, u"FilePicker"_s, properties, nullptr);
    return picker ? picker->property("selectedFiles").value<QList<QUrl>>() : QList<QUrl>();
}
}

QUrl FilePicker::openUrl(const QString &title, const QString &path, const QString &filters)
{
    return files(false, title, path, filters).value(0);
}

QString FilePicker::open(const QString &title, const QString &path, const QString &filters)
{
    return openUrl(title, path, filters).toLocalFile();
}

QStringList FilePicker::openMany(const QString &title, const QString &path, const QString &filters)
{
    QStringList result;
    const auto urls = files(true, title, path, filters);
    for (const auto &url : urls) {
        if (url.isLocalFile()) {
            result.append(url.toLocalFile());
        }
    }
    return result;
}

QString FilePicker::save(const QString &title, const QString &path, const QString &filters, const QStringList &extensions, QWindow *owner)
{
    const QFileInfo info(path.isEmpty() ? QDir::homePath() : path);
    MediaPicker picker({{u"title"_s, title}, {u"saving"_s, true}, {u"folder"_s, info.isDir() ? info.absoluteFilePath() : info.absolutePath()},
                        {u"name"_s, info.isDir() ? QString() : info.fileName()}, {u"extensions"_s, extensions},
                        {u"filters"_s, filters.split(u";;"_s, Qt::SkipEmptyParts)}});
    if (!picker.run(owner && owner->isVisible() ? owner : QGuiApplication::focusWindow())) {
        return {};
    }
    return picker.result()->value(u"path"_s).toString();
}

QColor FilePicker::color(const QString &title, const QColor &initial)
{
    auto picker = choose(u"QtQuick.Dialogs"_s, u"ColorDialog"_s, {{u"title"_s, title}, {u"selectedColor"_s, initial}}, nullptr);
    return picker ? picker->property("selectedColor").value<QColor>() : QColor();
}

QString FilePicker::folder(const QString &title, const QString &path)
{
    const auto start = QDir(path).exists() ? QDir(path).absolutePath() : QDir::homePath();
    auto picker = choose(u"QtQuick.Dialogs"_s, u"FolderDialog"_s, {{u"title"_s, title}, {u"currentFolder"_s, QUrl::fromLocalFile(start)}}, nullptr);
    return picker ? picker->property("selectedFolder").toUrl().toLocalFile() : QString();
}

QString FilePicker::resolveConflict(const QString &path)
{
    if (!QFileInfo::exists(path)) {
        return path;
    }
    return save(i18n("File already exists"), path, {}, {QFileInfo(path).suffix()});
}
