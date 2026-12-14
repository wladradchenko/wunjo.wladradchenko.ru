// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include "settingsdraft.h"

class JogSettings : public SettingsDraft
{
    Q_OBJECT
    Q_PROPERTY(bool supported READ supported CONSTANT)
    Q_PROPERTY(QVariantList actions MEMBER m_actions CONSTANT)
    Q_PROPERTY(QVariantList devices MEMBER m_devices NOTIFY devicesChanged)
    Q_PROPERTY(QStringList buttons READ buttons NOTIFY changed)
    Q_PROPERTY(int buttonCount READ buttonCount NOTIFY changed)

public:
    JogSettings(const QMap<QString, QString> &actions, QObject *parent);
    static bool supported();
    QStringList buttons() const;
    int buttonCount() const { return m_count; }
    Q_INVOKABLE void refresh();
    Q_INVOKABLE void selectDevice(const QString &path);
    Q_INVOKABLE void assign(int button, const QString &action);
    void restoreDefaults();

Q_SIGNALS:
    void devicesChanged();

private:
    QVariantList m_devices;
    QVariantList m_actions;
    int m_count = 0;
};
