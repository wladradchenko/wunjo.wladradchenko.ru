// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include <QObject>
#include <QVariantMap>

class TranscodeSettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QStringList names READ names NOTIFY changed)

public:
    explicit TranscodeSettings(QObject *parent);
    QStringList names() const { return m_profiles.keys(); }
    bool hasChanges() const { return m_profiles != m_saved; }
    Q_INVOKABLE QVariantMap profile(const QString &name) const;
    Q_INVOKABLE QString saveProfile(const QString &name, const QString &parameters, const QString &extension, const QString &description, bool audio, bool create);
    Q_INVOKABLE void remove(const QString &name);
    bool apply();

Q_SIGNALS:
    void changed();

private:
    QMap<QString, QString> m_profiles;
    QMap<QString, QString> m_saved;
};
