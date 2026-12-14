// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>
#include <QStringList>
#include <QVariantMap>

class MiscSettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap values READ values NOTIFY changed)
    Q_PROPERTY(QString durationMask READ durationMask CONSTANT)
    Q_PROPERTY(QStringList compositingModes READ compositingModes CONSTANT)
    Q_PROPERTY(bool exifToolAvailable READ exifToolAvailable CONSTANT)

public:
    explicit MiscSettings(QObject *parent = nullptr);

    QVariantMap values() const;
    QString durationMask() const;
    QStringList compositingModes() const;
    bool exifToolAvailable() const;

    Q_INVOKABLE bool editable(const QString &key) const;
    Q_INVOKABLE void setValue(const QString &key, const QVariant &value);
    Q_INVOKABLE QString formatDuration(const QString &value) const;

    bool hasChanges() const;
    bool isDefault() const;
    void reset(bool defaults = false);
    void apply();

Q_SIGNALS:
    void changed();

private:
    QVariantMap loadValues(bool defaults) const;
    void updateCompositing() const;

    const QString m_durationMask;
    const QStringList m_compositingModes;
    const bool m_exifToolAvailable;
    QVariantMap m_saved;
    QVariantMap m_draft;
};
