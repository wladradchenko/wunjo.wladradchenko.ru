// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include "clipjobdialog.h"

class ClipJobSettings final : public ClipJobDialog
{
    Q_OBJECT
public:
    enum class JobCompletionAction { ReplaceOriginal, RootFolder, SubFolder, NoAction };
    static QMap<QString, QString> customJobs();
    static std::pair<JobCompletionAction, QString> getJobAction(const QString &jobId);
    static QMap<QString, QString> getJobParameters(const QString &jobId);

    explicit ClipJobSettings(const QString &selected = {}, const QString &fileName = QStringLiteral("clipjobsettings.rc"));
    Q_INVOKABLE QVariantMap newJob(const QStringList &names) const;
    Q_INVOKABLE QString warning(const QString &binary, const QString &arguments) const;
    Q_INVOKABLE bool save(const QVariantList &jobs);

private:
    const QString m_fileName;
    QMap<QString, QVariantMap> m_original;
};
