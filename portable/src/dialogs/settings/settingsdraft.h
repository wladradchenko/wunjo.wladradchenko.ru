// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>
#include <QVariantMap>

// A page edits a snapshot. Only fields changed by this window are written back.
class SettingsDraft : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap values READ values NOTIFY changed)

public:
    SettingsDraft(const QStringList &keys, QObject *parent);
    QVariantMap values() const { return m_values; }
    Q_INVOKABLE bool editable(const QString &key) const;
    Q_INVOKABLE void setValue(const QString &key, QVariant value);
    bool hasChanges() const { return m_values != m_saved; }
    bool isDefault() const { return m_values == m_defaults; }
    void restoreDefaults();
    void apply();

Q_SIGNALS:
    void changed();

protected:
    bool modified(const QString &key) const;
    void reload(const QString &key);
    QVariantMap m_values;
    QVariantMap m_saved;
    QVariantMap m_defaults;
};
