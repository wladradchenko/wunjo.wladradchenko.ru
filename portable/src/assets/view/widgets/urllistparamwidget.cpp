/*
    SPDX-FileCopyrightText: 2021 Julius Künzel <julius.kuenzel@kde.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "urllistparamwidget.h"
#include "assets/model/assetparametermodel.hpp"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "wunjosettings.h"
#include "assets/stackitem.hpp"
#include "mltconnection.h"
#include "plugins/pluginmanager.h"
#include "plugins/pluginsetstore.h"
#include "timeline2/model/timelineitemmodel.hpp"

#include "dialogs/localresources.h"
#include <KRecentDirs>
#include <QDirIterator>
#include <QPointer>
#include <QtConcurrent/QtConcurrentRun>

UrlListParamWidget::UrlListParamWidget(std::shared_ptr<AssetParameterModel> model, QModelIndex index, QObject *parent)
    : QuickParamWidget(std::move(model), index, parent)
{
    QVariantMap properties;
    QStringList values = m_model->data(m_index, AssetParameterModel::ListValuesRole).toStringList();
    if (!values.isEmpty()) {
        if (values.first() == QLatin1String("%lumaPaths")) {
            m_listType = LUMALIST;
        } else if (values.first() == QLatin1String("%lutPaths")) {
            m_listType = LUTLIST;
        } else if (values.first() == QLatin1String("%maskPaths")) {
            m_listType = MASKLIST;
        } else if (values.first().startsWith(QLatin1String("%pluginSets"))) {
            m_listType = PLUGINSETLIST;
            // a plugin that does several things keeps several sorts of preset;
            // the parameter says which of them it takes
            m_setKind = values.first().section(QLatin1Char(':'), 1);
        }
    }
    if (m_listType == LUMALIST || m_listType == LUTLIST) {
        const auto kind = m_listType == LUMALIST ? ResourceKind::Wipes : ResourceKind::Luts;
        auto *libraryAction = LocalResources::action(kind, this, [this] {
            if (m_listType == LUMALIST) {
                MltConnection::refreshLumas();
            }
            slotRefresh();
        });
        properties.insert(QStringLiteral("libraryAction"), QVariant::fromValue(libraryAction));
    }
    if (m_listType == MASKLIST || m_listType == PLUGINSETLIST) {
        const bool mask = m_listType == MASKLIST;
        properties.insert(QStringLiteral("editIcon"), mask ? QStringLiteral("path-mask-edit") : QStringLiteral("document-edit"));
        properties.insert(QStringLiteral("editLabel"), mask ? i18n("Create or edit a mask for this clip") : i18n("Record a set from a video or a photo"));
        connect(this, &StackItem::command, this, [this, mask](const QString &action) {
            if (action != QLatin1String("edit")) {
                return;
            }
            if (mask) {
                Q_EMIT pCore->switchMaskPanel(true);
            } else {
                const auto plugin = PluginManager::instance().pluginForEffect(m_model->getAssetId());
                if (!plugin.isEmpty()) {
                    Q_EMIT pCore->switchPluginSetPanel(plugin, m_setKind, true);
                }
            }
        });
    }
    loadEditor(QStringLiteral("choice"), properties);
    if (m_listType == PLUGINSETLIST) {
        connect(pCore.get(), &Core::switchPluginSetPanel, this, [this](const QString &, const QString &, bool show) {
            if (!show) {
                slotRefresh();
            }
        });
    }
    slotRefresh();
}

void UrlListParamWidget::selectChoice(int row)
{
    if (row < 0 || row >= m_choices.size()) {
        return;
    }
    const auto choice = m_choices.at(row).toMap();
    const auto path = choice.value(QStringLiteral("value")).toString();
    if (path == QStringLiteral("custom_file")) {
        openFile();
        return;
    }
    setField("selected", row);
    if (m_listType == MASKLIST) {
        const int out = choice.value(QStringLiteral("out")).toInt();
        paramVector params;
        params.append({m_index.data(AssetParameterModel::NameRole).toString(), path});
        params.append({QStringLiteral("in"), choice.value(QStringLiteral("in")).toInt()});
        params.append({QStringLiteral("out"), out == 0 ? -1 : out});
        QMetaObject::invokeMethod(m_model.get(), "setParametersFromTask", Q_ARG(paramVector, params));
    } else if (m_listType == PLUGINSETLIST) {
        applyPluginSet(path);
    } else {
        Q_EMIT valueChanged(m_index, path, true);
    }
}

void UrlListParamWidget::slotRefresh()
{
    m_choices.clear();
    QStringList names = m_model->data(m_index, AssetParameterModel::ListNamesRole).toStringList();
    QStringList values = m_model->data(m_index, AssetParameterModel::ListValuesRole).toStringList();
    QString currentValue = m_model->data(m_index, AssetParameterModel::ValueRole).toString();
    QString filter = m_model->data(m_index, AssetParameterModel::FilterRole).toString();
    QMap<QString, QString> listValues;
    m_fileExt = filter.section(QLatin1Char('('), 1).section(QLatin1Char(')'), 0, 0).split(QLatin1Char(' '), Qt::SkipEmptyParts);
    if (m_listType == LUMALIST) {
        values = pCore->getLumasForProfile();
        // Fetch names
        for (auto &v : values) {
            QString lumaName = pCore->nameForLumaFile(QFileInfo(v).fileName());
            if (listValues.contains(lumaName)) {
                // Duplicate name, add a suffix
                const QString baseName = lumaName;
                int i = 2;
                lumaName = baseName + QStringLiteral(" / %1").arg(i);
                while (listValues.contains(lumaName)) {
                    i++;
                    lumaName = baseName + QStringLiteral(" / %1").arg(i);
                }
            }
            listValues.insert(lumaName, v);
        }
        values.clear();
        addChoice(i18n("None (Dissolve)"));
        bool builtIn = false;
        QFileInfo info(currentValue);
        // This is an MLT build luma
        static const QRegularExpression lumaRegexp("^luma[0-2][0-9].pgm$");
        if (lumaRegexp.match(info.fileName()).hasMatch() && !info.exists()) {
            // This is a built in luma.
            currentValue = info.fileName();
            builtIn = true;
        }
        // add all matching files in the location of the current item too
        if (!currentValue.isEmpty() && !builtIn) {
            addItemsInSameFolder(currentValue, &listValues);
        }
        QMapIterator<QString, QString> i(listValues);
        while (i.hasNext()) {
            i.next();
            const QString &entry = i.value();
            addChoice(i.key(), entry, QFileInfo::exists(entry) ? QUrl::fromLocalFile(entry) : QUrl());
        }
    } else if (m_listType == LUTLIST) {
        // check for Wunjo installed luts files
        QStringList customLuts = QStandardPaths::locateAll(QStandardPaths::AppLocalDataLocation, QStringLiteral("luts"), QStandardPaths::LocateDirectory);
        const QString lastUsedPath = KRecentDirs::dir(QStringLiteral(":WunjoUrlLutParamFolder"));
        if (!lastUsedPath.isEmpty()) {
            customLuts << lastUsedPath;
        }
        customLuts.removeDuplicates();
        for (const QString &folderpath : std::as_const(customLuts)) {
            QDir dir(folderpath);
            if (!dir.exists()) {
                continue;
            }
            QDirIterator it(dir.absolutePath(), m_fileExt, QDir::Files,
                            folderpath == lastUsedPath ? QDirIterator::NoIteratorFlags : QDirIterator::Subdirectories);
            while (it.hasNext()) {
                const QString path = it.next();
                listValues.insert(QFileInfo(path).baseName(), path);
            }
        }
        // add all matching files in the location of the current item too
        if (!currentValue.isEmpty()) {
            addItemsInSameFolder(currentValue, &listValues);
        }
        // Ensure the lut files are valid
        QMapIterator<QString, QString> l(listValues);
        QStringList lutsToRemove;
        while (l.hasNext()) {
            l.next();
            if (l.value().endsWith(QLatin1String(".cube"), Qt::CaseInsensitive) && !WunjoSettings::validated_luts().contains(l.value())) {
                // Open LUT file and check validity
                if (isValidCubeFile(l.value())) {
                    QStringList validated = WunjoSettings::validated_luts();
                    validated << l.value();
                    WunjoSettings::setValidated_luts(validated);
                } else {
                    qDebug() << ":::: FOUND INVALID LUT FILE: " << l.value();
                    lutsToRemove << l.key();
                }
            }
        }
        while (!lutsToRemove.isEmpty()) {
            const QString lut = lutsToRemove.takeFirst();
            listValues.remove(lut);
        }
        QMapIterator<QString, QString> i(listValues);
        while (i.hasNext()) {
            i.next();
            const QString &entry = i.value();
            addChoice(i.key(), entry);
        }
    } else if (m_listType == MASKLIST) {
        QString binId;
        QVector<MaskInfo> masks;
        ObjectId owner = m_model->getOwnerId();
        if (owner.type == WunjoObjectType::TimelineClip) {
            auto tl = pCore->currentDoc()->getTimeline(owner.uuid);
            if (tl) {
                binId = tl->getClipBinId(owner.itemId);
            }
        } else if (owner.type == WunjoObjectType::BinClip) {
            binId = QString::number(owner.itemId);
        }
        if (!binId.isEmpty()) {
            masks = pCore->projectItemModel()->getClipMasks(binId);
        }
        // Check that current value is in the list or add a new entry
        bool currentFound = currentValue.isEmpty();
        for (const auto &mask : std::as_const(masks)) {
            if (!mask.isValid) {
                continue;
            }
            const QString filePath = mask.maskFile;
            if (!currentFound && filePath == currentValue) {
                currentFound = true;
            }
            const QString thumbnail = filePath.section(QLatin1Char('.'), 0, -2) + QStringLiteral(".png");
            addChoice(mask.maskName, filePath, QFileInfo::exists(thumbnail) ? QUrl::fromLocalFile(thumbnail) : QUrl());
            auto entry = m_choices.last().toMap();
            entry.insert(QStringLiteral("in"), mask.in);
            entry.insert(QStringLiteral("out"), mask.out);
            m_choices.last() = entry;
        }
        if (!currentFound) {
            addChoice(QFileInfo(currentValue).baseName(), currentValue);
        }
    } else if (m_listType == PLUGINSETLIST) {
        const QString plugin = PluginManager::instance().pluginForEffect(m_model->getAssetId());
        const QVector<PluginSets::Set> sets = PluginSets::sets(plugin, m_setKind);
        const bool stills = m_setKind == QLatin1String("face");
        bool found = currentValue.isEmpty();
        addChoice(i18n("None"));
        QVector<PluginSets::Set> withoutPicture;
        for (const auto &set : sets) {
            found |= set.file == currentValue;
            addChoice(stills ? set.name : i18np("%2 (%1 frame)", "%2 (%1 frames)", set.count, set.name), set.file, QUrl::fromLocalFile(set.thumb), set.source);
            if (set.thumb.isEmpty() && !set.source.isEmpty() && !m_setThumbsTried.contains(set.file)) {
                m_setThumbsTried.insert(set.file);
                withoutPicture.append(set);
            }
        }
        if (!withoutPicture.isEmpty()) {
            // Sets recorded before pictures existed get one from their source,
            // once and off the GUI thread — a video has to be opened for it.
            QPointer<UrlListParamWidget> guard(this);
            const QFuture<void> pictures = QtConcurrent::run([guard, withoutPicture]() {
                for (const PluginSets::Set &set : withoutPicture) {
                    PluginSets::makeThumbnail(set);
                }
                if (guard) {
                    QMetaObject::invokeMethod(
                        guard.data(),
                        [guard]() {
                            if (guard) {
                                guard->slotRefresh();
                            }
                        },
                        Qt::QueuedConnection);
                }
            });
            Q_UNUSED(pictures)
        }
        if (!found) {
            addChoice(i18n("%1 (missing)", QFileInfo(currentValue).completeBaseName()), currentValue);
        }
    }

    if (m_listType == OTHERLIST) {
        for (int i = 0; i < values.size(); ++i) {
            addChoice(names.value(i, values.at(i)), values.at(i));
        }
    } else if (m_listType != PLUGINSETLIST) {
        addChoice(i18n("Custom…"), QStringLiteral("custom_file"));
    }
    showChoices(currentValue);
}

void UrlListParamWidget::applyPluginSet(const QString &file)
{
    if (file.isEmpty()) {
        Q_EMIT valueChanged(m_index, QString(), true);
        return;
    }
    const PluginSets::Set set = PluginSets::read(file);
    if (!set.isValid()) {
        showChoices(m_index.data(AssetParameterModel::ValueRole).toString());
        return;
    }
    // The effect only points at the set: the recording plays at the density it
    // was made with, frame by frame, and the plugin reads it when it renders.
    // Squeezing it into the effect's keyframes would mean either a ruler with a
    // point on every frame — unusable, and slow enough to stall the interface —
    // or throwing away the fast moves; a blink lasts two frames. The keyframe
    // timeline below stays the user's own instead: what is drawn there is added
    // on top of the recording.
    Q_EMIT valueChanged(m_index, file, true);
    const int duration = pCore->getItemDuration(m_model->getOwnerId());
    if (duration > 0 && set.count > duration) {
        pCore->displayMessage(i18n("%1 holds %2 frames, this clip is %3 — the rest is cut when it renders", set.name, set.count, duration), InformationMessage);
    }
}

void UrlListParamWidget::addItemsInSameFolder(const QString currentValue, QMap<QString, QString> *listValues)
{
    QDir dir = QFileInfo(currentValue).absoluteDir();
    if (dir.exists()) {
        QStringList entries = dir.entryList(m_fileExt, QDir::Files);
        for (const auto &filename : std::as_const(entries)) {
            const QString path = dir.absoluteFilePath(filename);
            if (std::find((*listValues).cbegin(), (*listValues).cend(), path) == (*listValues).cend()) {
                (*listValues).insert(QFileInfo(filename).baseName(), path);
            }
        }
        // make sure the current value is added. If it is a duplicate we remove it later
        if (std::find((*listValues).cbegin(), (*listValues).cend(), currentValue) == (*listValues).cend()) {
            if (QFileInfo::exists(currentValue)) {
                (*listValues).insert(QFileInfo(currentValue).baseName(), currentValue);
            }
        }
    }
}

bool UrlListParamWidget::isValidCubeFile(const QString &path)
{
    QFile f(path);
    if (f.open(QFile::ReadOnly | QFile::Text)) {
        int lineCt = 0;
        QTextStream in(&f);
        while (!in.atEnd() && lineCt < 30) {
            const QString line = in.readLine();
            if (line.contains(QStringLiteral("LUT_3D_SIZE"))) {
                f.close();
                return true;
            }
        }
        f.close();
    }
    return false;
}

void UrlListParamWidget::openFile()
{
    QString path;
    switch (m_listType) {
    case LUTLIST:
        path = KRecentDirs::dir(QStringLiteral(":WunjoUrlLutParamFolder"));
        break;
    case MASKLIST: {
        bool ok;
        QDir dir = pCore->currentDoc()->getCacheDir(CacheMask, &ok);
        if (ok) {
            path = dir.absolutePath();
        }
        break;
    }
    case LUMALIST:
    default:
        path = KRecentDirs::dir(QStringLiteral(":WunjoUrlListParamFolder"));
    }
    browse(path.isEmpty() ? QDir::homePath() : path);
}

void UrlListParamWidget::fileSelected(const QString &urlString)
{
    if (urlString.isEmpty()) {
        return;
    }
    if (m_listType == LUTLIST) {
        KRecentDirs::add(QStringLiteral(":WunjoUrlLutParamFolder"), QFileInfo(urlString).absolutePath());
        if (urlString.endsWith(QLatin1String(".cube"), Qt::CaseInsensitive) && !isValidCubeFile(urlString)) {
            pCore->displayMessage(i18n("Invalid LUT file %1", urlString), ErrorMessage);
            return;
        }
    } else if (m_listType == LUMALIST || m_listType == OTHERLIST) {
        KRecentDirs::add(QStringLiteral(":WunjoUrlListParamFolder"), QFileInfo(urlString).absolutePath());
    }
    Q_EMIT valueChanged(m_index, urlString, true);
    slotRefresh();
}
