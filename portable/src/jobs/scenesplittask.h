/*
    SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>

SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "abstracttask.h"

class SceneSplitTask : public AbstractTask
{
public:
    SceneSplitTask(const ObjectId &owner, double threshold, int markersCategory, bool rangeMarkers, bool addSubclips, int minDuration, QObject *object);
    static void start(QObject* object, bool force = false);

protected:
    void run() override;

private:
    void processLogInfo(const QString &buffer);
    double m_threshold;
    int m_jobDuration;
    int m_markersType;
    bool m_rangeMarkers;
    bool m_subClips;
    int m_minInterval;
    QString m_logDetails;
    QList<double> m_results;
};
