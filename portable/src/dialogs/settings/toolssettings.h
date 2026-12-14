// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>

class ToolsSettings : public QObject
{
    Q_OBJECT
    Q_PROPERTY(int razorMode READ razorMode WRITE setRazorMode NOTIFY changed)
    Q_PROPERTY(int keyframeInterval READ keyframeInterval WRITE setKeyframeInterval NOTIFY changed)
    Q_PROPERTY(bool razorModeEditable READ razorModeEditable CONSTANT)
    Q_PROPERTY(bool intervalEditable READ intervalEditable CONSTANT)

public:
    explicit ToolsSettings(QObject *parent = nullptr);

    int razorMode() const { return m_draft.razorMode; }
    int keyframeInterval() const { return m_draft.keyframeInterval; }
    bool razorModeEditable() const;
    bool intervalEditable() const;
    void setRazorMode(int mode);
    void setKeyframeInterval(int interval);

    bool hasChanges() const { return m_draft != m_saved; }
    bool isDefault() const;
    void reset(bool defaults = false);
    void apply();

Q_SIGNALS:
    void changed();

private:
    struct Values {
        int razorMode;
        int keyframeInterval;
        bool operator==(const Values &) const = default;
    };

    Values read(bool defaults = false) const;
    Values m_saved;
    Values m_draft;
};
