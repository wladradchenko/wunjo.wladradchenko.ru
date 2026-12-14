/* SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL */
#pragma once

#include <QColor>
#include <QObject>

class AppearanceSettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(int theme READ theme WRITE setTheme NOTIFY changed)
    Q_PROPERTY(QColor primaryColor READ primaryColor WRITE setPrimaryColor NOTIFY changed)

public:
    explicit AppearanceSettings(QObject *parent = nullptr);

    int theme() const;
    QColor primaryColor() const;
    void setTheme(int theme);
    void setPrimaryColor(const QColor &color);

    bool hasChanges() const;
    bool isDefault() const;
    void reset(bool defaults = false);
    void apply();

Q_SIGNALS:
    void changed();

private:
    struct Values {
        int theme;
        QColor primaryColor;
        bool operator==(const Values &) const = default;
    };

    static Values read(bool defaults = false);

    Values m_saved;
    Values m_draft;
};
