// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>
#include <QVariantMap>

class TimelineSettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap values READ values NOTIFY changed)

public:
    explicit TimelineSettings(QObject *parent = nullptr);

    QVariantMap values() const;
    Q_INVOKABLE bool editable(const QString &key) const;
    Q_INVOKABLE void setValue(const QString &key, const QVariant &value);

    bool hasChanges() const;
    bool isDefault() const;
    void reset(bool defaults = false);
    void apply();

Q_SIGNALS:
    void changed();
    void trackHeightChanged();

private:
    QVariantMap loadValues(bool defaults = false) const;

    const int m_minimumTrackHeight;
    const int m_defaultTrackHeight;
    QVariantMap m_saved;
    QVariantMap m_draft;
};
