/*
    SPDX-FileCopyrightText: 2010 Till Theato <root@ttill.de>
    SPDX-FileCopyrightText: 2024 aisuneko icecat <iceneko@protonmail.ch>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#pragma once

#include "assets/keyframes/model/keyframemodellist.hpp"

// One controller serves all tabs. Canvas coordinates are normalized to [0, 1]
// and frame numbers exposed to QML are relative to the clip's visible start.
class KeyframeCurveEditor final : public QObject
{
    Q_OBJECT
public:
    KeyframeCurveEditor(std::shared_ptr<KeyframeModelList> model, bool relative, QObject *parent);
    void addChannel(const QPersistentModelIndex &index, int component);
    void setDuration(int duration);
    Q_INVOKABLE void select(int channel);
    Q_INVOKABLE QVariantMap plot(int width);
    Q_INVOKABLE void begin(int row);
    Q_INVOKABLE void drag(int frame, double y, bool lockTime);
    Q_INVOKABLE void finish(bool commit);
    Q_INVOKABLE void toggle(int row, int frame, double y);

Q_SIGNALS:
    void seekToPos(int frame);
    void activateEffect();
    void changed();

private:
    struct Channel {
        QPersistentModelIndex index;
        int component;
        double minimum;
        double maximum;
        double precision;
        double padding;
    };
    int offset() const;
    double valueAt(int frame) const;
    QVariant editedValue(int frame, double y) const;
    double normalized(double value) const;
    double valueFromCanvasPos(double y) const;
    void preview(int frame, const QVariant &value);

    std::shared_ptr<KeyframeModelList> m_model;
    const bool m_relative;
    QList<Channel> m_channels;
    Channel m_channel{};
    int m_duration{0};
    double m_minVal{0};
    double m_maxVal{0};
    int m_row{-1};
    int m_origin{0};
    int m_current{0};
    QVariant m_originalValue;
};
