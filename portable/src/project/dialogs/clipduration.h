// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "utils/timecode.h"
#include <QColor>
#include <QObject>

class ClipDuration : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QString inputMask READ inputMask CONSTANT)
    Q_PROPERTY(bool frameDisplay MEMBER m_frames CONSTANT)
public:
    explicit ClipDuration(const Timecode &timecode, bool frames = false);
    QString inputMask() const { return m_frames ? QString() : m_timecode.mask(); }
    Q_INVOKABLE QString formatFrame(int frame, int offset) const;
    Q_INVOKABLE int parseFrame(const QString &text, int offset) const;

private:
    const Timecode m_timecode;
    const bool m_frames;
};

class ColorClipDialog final : public ClipDuration
{
    Q_OBJECT
    Q_PROPERTY(QColor initialColor MEMBER m_initialColor CONSTANT)
    Q_PROPERTY(int initialDuration MEMBER m_initialDuration CONSTANT)
public:
    ColorClipDialog(const Timecode &timecode, bool frames, const QColor &color, int defaultDuration, int suggestedDuration);
    Q_INVOKABLE bool accept(const QString &name, const QColor &color, int frames);
    bool accepted() const { return m_duration >= 0; }
    QString name() const { return m_name; }
    QColor color() const { return m_color; }
    QString resource() const;
    int duration() const { return m_duration; }

private:
    const QColor m_initialColor;
    const int m_initialDuration;
    QString m_name;
    QColor m_color;
    int m_duration{-1};
};
