// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QColor>
#include <QObject>
#include <QVariantList>

class MixerControls final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantList stops READ stops NOTIFY styleChanged)
    Q_PROPERTY(bool gradient READ gradient WRITE setGradient NOTIFY styleChanged)
    Q_PROPERTY(bool blocks READ blocks WRITE setBlocks NOTIFY styleChanged)
    Q_PROPERTY(bool colorful READ colorful WRITE setColorful NOTIFY styleChanged)
public:
    explicit MixerControls(QObject *parent = nullptr);
    QVariantList stops() const;
    Q_INVOKABLE QColor peakColor(double level) const;
    bool gradient() const;
    void setGradient(bool enabled);
    bool blocks() const;
    void setBlocks(bool enabled);
    bool colorful() const;
    void setColorful(bool enabled);
    Q_INVOKABLE bool shiftPressed() const;
    Q_INVOKABLE double meterPosition(double db) const;
    Q_INVOKABLE double faderPosition(double db) const;
    Q_INVOKABLE double faderGain(double position) const;

Q_SIGNALS:
    void styleChanged();
};
