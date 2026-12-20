// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QtQml/qqmlregistration.h>
#include <QVideoSink>

// Both halves of a comparison live in one frame. A single decoder keeps
// the two clipped VideoOutputs in sync even on seeks and loop boundaries.
class PreviewFrameRelay : public QObject
{
    Q_OBJECT
    QML_ELEMENT

public:
    Q_INVOKABLE void mirror(QVideoSink *source, QVideoSink *destination)
    {
        if (source && destination && source != destination) {
            connect(source, &QVideoSink::videoFrameChanged, destination, &QVideoSink::setVideoFrame, Qt::UniqueConnection);
        }
    }
};
