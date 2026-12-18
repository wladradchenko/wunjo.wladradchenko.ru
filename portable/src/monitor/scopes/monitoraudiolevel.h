// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QObject>
#include <QVector>

class SharedFrame;

class MonitorAudioLevel final : public QObject
{
    Q_OBJECT
public:
    using QObject::QObject;
    int audioChannels{2};
    void onNewFrame(const SharedFrame &frame);

Q_SIGNALS:
    void audioLevelsAvailable(const QVector<double> &levels);
};
