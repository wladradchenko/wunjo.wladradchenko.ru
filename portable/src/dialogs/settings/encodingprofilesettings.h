// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>
#include <QStringList>
#include <QVariantMap>

class EncodingProfileSettings : public QObject
{
    Q_OBJECT

public:
    using QObject::QObject;

    Q_INVOKABLE QVariantList encodingProfiles(int category) const;
    Q_INVOKABLE void allowProxyParameters(const QStringList &params);
    Q_INVOKABLE QVariantMap saveEncodingProfile(int category, const QString &original, const QString &name, const QString &params,
                                                const QString &extension);
    Q_INVOKABLE QString deleteEncodingProfile(int category, const QString &name);

Q_SIGNALS:
    void profilesChanged(int category, const QString &previousValue, const QString &newValue);
    void proxyParametersAllowed(const QStringList &params);
};
