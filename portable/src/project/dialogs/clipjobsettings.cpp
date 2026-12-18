// SPDX-FileCopyrightText: 2022 Jean-Baptiste Mardelle <jb@kdenlive.org>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "clipjobsettings.h"
#include "wunjosettings.h"

#include <KConfigGroup>
#include <KLocalizedString>
#include <QFileInfo>
#include <QSet>
#include <QStandardPaths>
#include <QUuid>

using namespace Qt::StringLiterals;

namespace {
// Keep the group names used by existing clipjobsettings.rc files.
const QStringList groups{u"Ids"_s, u"Binary"_s, u"Parameters"_s, u"Output"_s, u"FolderName"_s, u"FolderUse"_s, u"EnabledTypes"_s,
                         u"Param1Type"_s, u"Param2Type"_s, u"Param1List"_s, u"Param2List"_s, u"Param1Name"_s, u"Param2Name"_s, u"Description"_s};
}

ClipJobSettings::ClipJobSettings(const QString &selected, const QString &fileName)
    : m_fileName(fileName)
{
    KConfig config(fileName, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    const auto names = config.group("Ids").entryMap();
    QVariantList jobs;
    int current = 0;
    auto append = [&](const QString &id, const QString &name, bool builtin) {
        QVariantMap job{{u"id"_s, id}, {u"builtin"_s, builtin}};
        for (const auto &group : groups) {
            job.insert(group, config.group(group).readEntry(id, QString()));
        }
        job.insert(u"Ids"_s, name);
        if (id == selected) {
            current = int(jobs.size());
        }
        m_original.insert(id, job);
        jobs.append(job);
    };
    append(u"stabilize"_s, i18n("Stabilize"), true);
    append(u"timewarp"_s, i18n("Duplicate Clip with Speed Change…"), true);
    for (auto it = names.cbegin(); it != names.cend(); ++it) {
        if (!it.value().isEmpty() && !m_original.contains(it.key())) {
            append(it.key(), it.value(), false);
        }
    }
    m_initial = {{u"jobs"_s, jobs}, {u"current"_s, current}};
}

QVariantMap ClipJobSettings::newJob(const QStringList &names) const
{
    QString name = i18n("My Clip Job");
    const QSet<QString> taken(names.cbegin(), names.cend());
    for (int number = 1; taken.contains(name); ++number) {
        name = i18n("My Clip Job %1", number);
    }
    return {{u"id"_s, QUuid::createUuid().toString()}, {u"Ids"_s, name}, {u"builtin"_s, false}, {u"Binary"_s, WunjoSettings::ffmpegpath()},
            {u"Parameters"_s, u"-i {source} -codec:a copy -codec:v copy {output}"_s}, {u"FolderUse"_s, u"replace"_s},
            {u"EnabledTypes"_s, u"v"_s}, {u"Param1Type"_s, u"file"_s}, {u"Param2Type"_s, u"file"_s}};
}

QString ClipJobSettings::warning(const QString &binary, const QString &arguments) const
{
    if (arguments.count(u'"') % 2 || arguments.count(QChar(39)) % 2) {
        return i18n("Check your parameters syntax (incorrect number of quotes)");
    }
    const QFileInfo file(binary);
    if (!file.isFile()) {
        return i18n("Missing executable");
    }
    return file.isExecutable() ? QString() : i18n("Your script or application %1 is not executable, change permissions", file.fileName());
}

bool ClipJobSettings::save(const QVariantList &jobs)
{
    QMap<QString, QVariantMap> updated;
    for (const auto &value : jobs) {
        const auto job = value.toMap();
        const QString id = job.value(u"id"_s).toString();
        if (id.isEmpty() || updated.contains(id) || job.value(u"Ids"_s).toString().trimmed().isEmpty()) {
            return false;
        }
        updated.insert(id, job);
    }

    KConfig config(m_fileName, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    for (auto it = m_original.cbegin(); it != m_original.cend(); ++it) {
        if (!updated.contains(it.key()) && !it.value().value(u"builtin"_s).toBool()) {
            for (const auto &group : groups) {
                config.group(group).deleteEntry(it.key());
            }
        }
    }
    for (auto it = updated.cbegin(); it != updated.cend(); ++it) {
        const auto before = m_original.value(it.key());
        const bool builtin = before.value(u"builtin"_s).toBool();
        for (const auto &group : groups) {
            if (builtin && group != u"FolderUse" && group != u"FolderName") {
                continue;
            }
            const auto value = it.value().value(group).toString();
            if (value != before.value(group).toString()) {
                config.group(group).writeEntry(it.key(), value);
            }
        }
    }
    if (!config.sync()) {
        return false;
    }
    m_original = updated;
    return true;
}

QMap<QString, QString> ClipJobSettings::customJobs()
{
    KConfig config(u"clipjobsettings.rc"_s, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    const auto names = config.group("Ids").entryMap();
    const auto types = config.group("EnabledTypes");
    QMap<QString, QString> actions;
    for (auto it = names.cbegin(); it != names.cend(); ++it) {
        if (!it.value().isEmpty()) {
            actions.insert(it.key() + u';' + types.readEntry(it.key(), QString()), it.value());
        }
    }
    return actions;
}

std::pair<ClipJobSettings::JobCompletionAction, QString> ClipJobSettings::getJobAction(const QString &jobId)
{
    KConfig config(u"clipjobsettings.rc"_s, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    const auto use = config.group("FolderUse").readEntry(jobId, QString());
    if (use == u"replace") {
        return {JobCompletionAction::ReplaceOriginal, {}};
    }
    const auto folder = config.group("FolderName").readEntry(jobId, QString());
    if (use == u"rootfolder") {
        return {JobCompletionAction::RootFolder, folder};
    }
    if (use == u"subfolder") {
        return {JobCompletionAction::SubFolder, folder};
    }
    return {JobCompletionAction::NoAction, folder};
}

QMap<QString, QString> ClipJobSettings::getJobParameters(const QString &jobId)
{
    KConfig config(u"clipjobsettings.rc"_s, KConfig::CascadeConfig, QStandardPaths::AppDataLocation);
    QMap<QString, QString> values;
    for (const auto &group : groups) {
        if (group == u"FolderUse" || group == u"FolderName" || group == u"EnabledTypes") {
            continue;
        }
        const auto key = group == u"Ids" ? u"description"_s : group == u"Description" ? u"details"_s : group.toLower();
        values.insert(key, config.group(group).readEntry(jobId, QString()));
    }
    return values;
}
