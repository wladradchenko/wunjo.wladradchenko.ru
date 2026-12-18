/*
    SPDX-FileCopyrightText: 2021 Jean-Baptiste Mardelle <jb@kdenlive.org>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#pragma once

#include "definitions.h"
#include "widgets/quickpanel.h"
#include <QTimer>
#include <QUuid>
#include <mlt++/Mlt.h>

class ProjectClip;
class ClipDuration;

// MLT maps output frames to source frames. The editor displays both relative to clip in.
class RemapCurve final : public QObject
{
    Q_OBJECT
public:
    explicit RemapCurve(QObject *parent);
    void reset(std::shared_ptr<Mlt::Producer> service, int start, int duration, int sourceLength);
    void loadKeyframes(const QString &mapData);
    QString serialize(const QMap<int, int> &points) const;
    QString getKeyframesData() const { return serialize(m_points); }
    void setBinClipDuration(const std::shared_ptr<ProjectClip> &clip, int start, int duration);
    void reloadProducer();
    bool isInRange() const { return m_output >= 0; }
    void slotSetPosition(int pos);
    void slotSetBottomPosition(int pos);
    QTimer timer;

public Q_SLOTS:
    void selectPoint(int index);
    void seek(bool source, int frame);
    void togglePoint();
    void stepPoint(bool next);
    void movePoint(int index, bool source, int frame, const QVariantList &selection);
    void changeSpeed(bool before, double speed);

Q_SIGNALS:
    void seekToPos(int source, int output);
    void cursorChanged(int source, int output);
    void changed();
    void initializeMap();
    void edited(const QMap<int, int> &points, const QMap<int, int> &previous);

private:
    friend class TimeRemap;
    int interpolate(int output) const;
    void commit(const QMap<int, int> &next, int selected);
    QMap<int, int> m_points;
    std::shared_ptr<ProjectClip> m_clip;
    std::shared_ptr<Mlt::Producer> m_service;
    int m_startPos{0};
    int m_inFrame{0};
    int m_duration{0};
    int m_sourceDuration{0};
    int m_selected{-1};
    int m_source{0};
    int m_output{-1};
    bool m_preserve{true};
};

class TimeRemap final : public QuickPanel
{
    Q_OBJECT
public:
    explicit TimeRemap(QObject *parent = nullptr);
    void selectedClip(int cid, const QUuid uuid);
    void setClip(std::shared_ptr<ProjectClip> clip, int in = -1, int out = -1);
    const QString &currentClip() const;
    bool isInRange() const;

private Q_SLOTS:
    void editOptions(bool pitch, bool blend, bool preserve);
    void removeEffect();
    void transcode();

private:
    void showOptions(bool pitch, bool blend);
    void displayCurve();
    void refreshFormat();
    void updateKeyframes();
    void updateKeyframesWithUndo(const QMap<int, int> &updated, const QMap<int, int> &previous);
    void checkClipUpdate(const QModelIndex &topLeft, const QModelIndex &bottomRight, const QVector<int> &roles);
    void monitorSeek(int pos);
    std::shared_ptr<Mlt::Link> m_remapLink;
    std::shared_ptr<Mlt::Link> m_splitRemap;
    RemapCurve *m_view;
    ClipDuration *m_format{nullptr};
    int m_lastLength{0};
    int m_cid{-1};
    QUuid m_uuid;
    int m_splitId{-1};
    QString m_binId;
    QMetaObject::Connection m_seekConnection1;
    QMetaObject::Connection m_seekConnection2;
    QMetaObject::Connection m_modelConnection;
    bool m_isUpdatingKeyframes{false};
};
