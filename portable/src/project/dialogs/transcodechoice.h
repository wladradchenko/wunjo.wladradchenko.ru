// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include "clipjobdialog.h"
#include "project/transcodeseek.h"

class TranscodeChoice final : public ClipJobDialog
{
    Q_OBJECT
    Q_PROPERTY(QStringList sources MEMBER m_sources NOTIFY sourcesChanged)
    Q_PROPERTY(QString message MEMBER m_message NOTIFY sourcesChanged)
    Q_PROPERTY(QString profile READ profile WRITE setProfile NOTIFY profileChanged)
public:
    struct Request
    {
        TranscodeSeek::TranscodeInfo info;
        QString suffix;
    };
    TranscodeChoice(bool userRequest, bool forceReplace, bool showReplace);
    void addClip(const QString &id, const TranscodeSeek::TranscodeInfo &info, const QString &suffix, const QString &message = {});
    const QMap<QString, Request> &clips() const { return m_clips; }
    TranscodeSeek::Encoding encoding(const TranscodeSeek::TranscodeInfo &clip) const;
    void rememberProfile() const;
    QString profile() const { return m_profile; }
    void setProfile(const QString &name);
    Q_INVOKABLE QString action(const QString &name) const;

Q_SIGNALS:
    void sourcesChanged();
    void profileChanged();

private:
    QMap<QString, Request> m_clips;
    QMap<QString, QString> m_profiles;
    QString m_audioProfile;
    QStringList m_sources;
    QString m_message;
    QString m_profile;
};
