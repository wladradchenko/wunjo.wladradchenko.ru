/*
SPDX-FileCopyrightText: 2012 Jean-Baptiste Mardelle <jb@kdenlive.org>
SPDX-FileCopyrightText: 2014 Till Theato <root@ttill.de>
SPDX-FileCopyrightText: 2020 Julius Künzel <julius.kuenzel@kde.org>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "layouts/layoutmanagerdialog.h"
#include "dialogs/userprompt.h"
#include "wunjosettings.h"
#include "layouts/layoutcollection.h"
#include "layouts/layoutinfo.h"
#include <KLocalizedString>
#include <QDir>
#include <QFile>
#include <QGuiApplication>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSaveFile>
#include <QStandardPaths>

using namespace Qt::StringLiterals;

LayoutManagerDialog::LayoutManagerDialog(const LayoutCollection &layouts, const QString &currentId)
    : m_previewCollection(layouts)
{
    refresh(currentId);
}

void LayoutManagerDialog::refresh(const QString &id)
{
    const auto all = m_previewCollection.getAllLayouts();
    m_currentId = m_previewCollection.hasLayout(id) ? id : all.value(0).internalId;
    Q_EMIT layoutsChanged();
    Q_EMIT currentChanged();
}

QVariantList LayoutManagerDialog::layouts() const
{
    QVariantList result;
    const auto all = m_previewCollection.getAllLayouts();
    for (const auto &layout : all) {
        const bool wide = layout.hasHorizontalData();
        const bool tall = layout.hasVerticalData();
        const QString hint = !wide  ? i18nc("@info:tooltip", "This layout contains a vertical profile")
                             : tall ? i18nc("@info:tooltip", "This layout contains horizontal and vertical profiles")
                                    : i18nc("@info:tooltip", "This layout contains a horizontal profile");
        result.append(QVariantMap{{u"id"_s, layout.internalId}, {u"name"_s, layout.displayName}, {u"wide"_s, wide}, {u"tall"_s, tall}, {u"hint"_s, hint}});
    }
    return result;
}

void LayoutManagerDialog::rename(const QString &id, const QString &name)
{
    m_previewCollection.renameLayout(id, name);
    Q_EMIT layoutsChanged();
}

void LayoutManagerDialog::move(int offset)
{
    QStringList order;
    const auto all = m_previewCollection.getAllLayouts();
    for (const auto &layout : all) {
        order.append(layout.internalId);
    }
    const int from = order.indexOf(m_currentId);
    if (from >= 0 && (offset == -1 || offset == 1) && from + offset >= 0 && from + offset < order.size()) {
        order.move(from, from + offset);
        WunjoSettings::setLayoutsOrder(order);
        Q_EMIT layoutsChanged();
    }
}

void LayoutManagerDialog::remove()
{
    const auto info = m_previewCollection.getLayout(m_currentId);
    if (info.isValid()) {
        if (Prompt::choose(QGuiApplication::focusWindow(), i18n("Are you sure you want to delete the layout %1?", info.displayName), i18n("Delete Layout"),
                           i18n("Yes"), i18n("No")) != Prompt::Primary) {
            return;
        }
        QDir folder(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation));
        if (folder.cd(u"layouts"_s)) {
            for (const auto &path : {info.path, info.verticalPath}) {
                const QFileInfo file(path);
                if (path.isEmpty() || file.dir().canonicalPath() != folder.canonicalPath()) {
                    continue;
                }
                if (file.exists() && !QFile::remove(path)) {
                    Prompt::error(QGuiApplication::focusWindow(), i18n("Could not delete %1.", path));
                    return;
                }
            }
        }
        m_previewCollection.removeLayout(info.internalId);
        refresh({});
    }
}

void LayoutManagerDialog::reset()
{
    if (Prompt::choose(QGuiApplication::focusWindow(),
                       i18n("Are you sure you want to reset all layouts to the default set? This will remove all custom layouts."), i18n("Reset Layouts"),
                       i18n("Yes"), i18n("No")) == Prompt::Primary) {
        m_previewCollection.resetDefaultLayouts();
        refresh({});
    }
}

namespace {
QString writeLayoutFile(const QString &path, const QByteArray &data)
{
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly) || file.write(data) != data.size() || !file.commit()) {
        return i18n("Could not write %1.\n%2", path, file.errorString());
    }
    return {};
}
} // namespace

void LayoutManagerDialog::importLayout(const QUrl &url)
{
    const QString fileName = url.toLocalFile();
    if (fileName.isEmpty()) {
        return;
    }

    QFile srcFile(fileName);
    if (!srcFile.open(QIODevice::ReadOnly)) {
        Prompt::error(QGuiApplication::focusWindow(), i18n("Could not read %1.\n%2", fileName, srcFile.errorString()), i18n("Import Layout"));
        return;
    }
    const QByteArray data = srcFile.readAll();
    if (srcFile.error() != QFileDevice::NoError) {
        Prompt::error(QGuiApplication::focusWindow(), i18n("Could not read %1.\n%2", fileName, srcFile.errorString()), i18n("Import Layout"));
        return;
    }
    srcFile.close();

    QJsonParseError parseError;
    QJsonObject document = QJsonDocument::fromJson(data, &parseError).object();
    if (parseError.error != QJsonParseError::NoError) {
        Prompt::error(QGuiApplication::focusWindow(), i18n("Invalid JSON in %1.\n%2", fileName, parseError.errorString()), i18n("Import Layout"));
        return;
    }
    QJsonArray metadata = document.value(QStringLiteral("wunjoInfo")).toArray();
    if (metadata.isEmpty() || !metadata.first().isObject() || !document.value(QStringLiteral("serializationVersion")).isDouble()
        || !document.value(QStringLiteral("allDockWidgets")).isArray() || document.value(QStringLiteral("mainWindows")).toArray().isEmpty()) {
        Prompt::error(QGuiApplication::focusWindow(), i18n("%1 is not a Wunjo layout.", fileName), i18n("Import Layout"));
        return;
    }

    const QFileInfo fileInfo(fileName);
    const QLatin1StringView verticalSuffix("_vertical");
    QString suggestedName = fileInfo.completeBaseName();
    const bool hasVerticalSuffix = suggestedName.endsWith(verticalSuffix);
    if (hasVerticalSuffix) {
        suggestedName.chop(verticalSuffix.size());
    }
    QJsonObject description = metadata.first().toObject();
    const bool isVertical = description.value(QStringLiteral("vertical")).toBool(hasVerticalSuffix);
    const QString layoutName = Prompt::input(QGuiApplication::focusWindow(), i18n("Import Layout"), i18n("Layout name:"), suggestedName).trimmed();
    if (layoutName.isEmpty()) {
        return;
    }
    if (layoutName.contains(QLatin1Char('/')) || layoutName.contains(QLatin1Char('\\')) || layoutName == QLatin1String(".")
        || layoutName == QLatin1String("..")) {
        Prompt::error(QGuiApplication::focusWindow(), i18n("Invalid layout name: %1", layoutName), i18n("Import Layout"));
        return;
    }

    const QDir layoutsFolder(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation) + QStringLiteral("/layouts"));
    if (fileInfo.dir().canonicalPath() == layoutsFolder.canonicalPath()) {
        Prompt::information(QGuiApplication::focusWindow(), i18n("Selected layout is already imported"));
        return;
    }
    if (!QDir().mkpath(layoutsFolder.absolutePath())) {
        Prompt::error(QGuiApplication::focusWindow(), i18n("Could not create the layouts folder %1.", layoutsFolder.absolutePath()), i18n("Import Layout"));
        return;
    }
    LayoutInfo info = m_previewCollection.hasLayout(layoutName) ? m_previewCollection.getLayout(layoutName) : LayoutInfo(layoutName, layoutName);
    const QString newFile = layoutsFolder.absoluteFilePath(layoutName + (isVertical ? QStringLiteral("_vertical.json") : QStringLiteral(".json")));
    const QFileInfo destFile(newFile);
    if (destFile.exists() || destFile.isSymLink()) {
        if (Prompt::choose(QGuiApplication::focusWindow(), i18n("The layout %1 already exists. Do you want to replace it?", layoutName), {}, i18n("Overwrite"),
                           i18n("Cancel")) != Prompt::Primary) {
            return;
        }
    }

    // The layout scanner reads this metadata when the dialog closes and after a restart.
    description.insert(QStringLiteral("id"), info.internalId);
    description.insert(QStringLiteral("displayName"), info.displayName);
    description.insert(QStringLiteral("vertical"), isVertical);
    description.insert(QStringLiteral("default"), info.isDefault);
    metadata.replace(0, description);
    document.insert(QStringLiteral("wunjoInfo"), metadata);
    const QString error = writeLayoutFile(newFile, QJsonDocument(document).toJson());
    if (!error.isEmpty()) {
        Prompt::error(QGuiApplication::focusWindow(), error, i18n("Import Layout"));
        return;
    }

    if (isVertical) {
        info.verticalPath = newFile;
    } else {
        info.path = newFile;
    }
    m_previewCollection.addLayout(info);
    refresh(info.internalId);
}

QUrl LayoutManagerDialog::suggestedExport() const
{
    const auto layout = m_previewCollection.getLayout(m_currentId);
    return QUrl::fromLocalFile(QDir::home().filePath(layout.internalId + (layout.hasHorizontalData() ? u".json"_s : u"_vertical.json"_s)));
}

void LayoutManagerDialog::exportLayout(const QUrl &url)
{
    if (!url.isLocalFile()) {
        return;
    }
    const QString layoutId = m_currentId;
    const LayoutInfo layout = m_previewCollection.getLayout(layoutId);
    if (!layout.isValid()) {
        Prompt::warning(QGuiApplication::focusWindow(), i18n("Cannot find layout file for %1.", layoutId), i18n("Export Layout"));
        return;
    }
    const QFileInfo target(url.toLocalFile());
    QList<QPair<QString, QString>> exports;
    if (layout.hasHorizontalData()) {
        exports.append({layout.path, target.absoluteFilePath()});
    }
    if (layout.hasVerticalData()) {
        const QString destination = layout.hasHorizontalData()
            ? target.dir().absoluteFilePath(target.completeBaseName() + QStringLiteral("_vertical.json"))
            : target.absoluteFilePath();
        exports.append({layout.verticalPath, destination});
    }

    QStringList existingFiles;
    for (const auto &[source, destination] : std::as_const(exports)) {
        const QFileInfo info(destination);
        if (info.exists() || info.isSymLink()) {
            existingFiles.append(destination);
        }
    }
    if (!existingFiles.isEmpty() && Prompt::confirmList(QGuiApplication::focusWindow(), i18n("Do you want to overwrite these layout files?"), existingFiles,
                                                        i18n("Export Layout"), i18n("Overwrite")) != Prompt::Primary) {
        return;
    }

    // Read both sources before overwriting anything. A destination can be the other variant's source.
    QStringList errors;
    QList<QPair<QString, QByteArray>> pendingWrites;
    for (const auto &[source, destination] : std::as_const(exports)) {
        QFile input(source);
        if (input.open(QIODevice::ReadOnly)) {
            QByteArray data = input.readAll();
            if (input.error() == QFileDevice::NoError) {
                pendingWrites.append({destination, std::move(data)});
                continue;
            }
        }
        errors.append(i18n("Could not read %1 for export to %2.\n%3", source, destination, input.errorString()));
    }
    QStringList saved;
    for (const auto &[destination, data] : std::as_const(pendingWrites)) {
        const QString error = writeLayoutFile(destination, data);
        if (error.isEmpty()) {
            saved.append(destination);
        } else {
            errors.append(error);
        }
    }
    if (errors.isEmpty()) {
        Prompt::information(QGuiApplication::focusWindow(), i18n("Layout exported successfully."), i18n("Export Layout"));
    } else if (saved.isEmpty()) {
        Prompt::errorList(QGuiApplication::focusWindow(), i18n("Could not export the layout."), errors, i18n("Export Layout"));
    } else {
        Prompt::errorList(QGuiApplication::focusWindow(), i18n("Exported %1. The other layout file could not be exported.", saved.constFirst()), errors,
                          i18n("Export Layout"));
    }
}
