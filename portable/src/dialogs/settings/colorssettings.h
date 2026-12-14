// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once
#include "settingsdraft.h"
#include <QColor>

class GuideCategories;

class ColorsSettings : public SettingsDraft
{
    Q_OBJECT
    Q_PROPERTY(QObject *markers READ markers CONSTANT)

public:
    explicit ColorsSettings(QObject *parent);
    QObject *markers() const;
    void restoreDefaults();
    Q_INVOKABLE QColor clipColor(const QString &key) const;
    Q_INVOKABLE void resetClipColors();
    void apply();

private:
    GuideCategories *m_markers;
};
