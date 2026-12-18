// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <mlt++/MltService.h>
#include <QMap>
#include <QMutex>
#include <QObject>
#include <memory>

namespace Mlt {
class Tractor;
class Event;
}

// One track or the master bus. Only the MLT listener accesses the cache outside the GUI thread.
class MixerChannel final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(int tid MEMBER m_tid CONSTANT)
    Q_PROPERTY(int channels MEMBER m_channels CONSTANT)
    Q_PROPERTY(QString name MEMBER m_name NOTIFY stateChanged)
    Q_PROPERTY(bool muted MEMBER m_muted NOTIFY stateChanged)
    Q_PROPERTY(bool solo MEMBER m_solo NOTIFY stateChanged)
    Q_PROPERTY(bool monitoring MEMBER m_monitoring NOTIFY stateChanged)
    Q_PROPERTY(bool recording MEMBER m_recording NOTIFY stateChanged)
    Q_PROPERTY(double gain MEMBER m_gain NOTIFY stateChanged)
    Q_PROPERTY(int balance MEMBER m_balance NOTIFY stateChanged)
    Q_PROPERTY(QVector<double> levels MEMBER m_values NOTIFY levelsChanged)
public:
    MixerChannel(int tid, Mlt::Tractor *service, const QString &tag, const QString &name, bool dbPeak);
    ~MixerChannel() override;
    void setName(const QString &name);
    bool muted() const { return m_muted; }
    void setMuted(bool muted);
    void setSolo(bool solo);
    void setRecording(bool recording);
    void setMonitoring(bool monitoring);
    void setGain(double gain);
    void setBalance(int balance);
    void connectMixer(bool active);
    void pauseMonitoring(bool pause);
    void updateAudioLevel(int position);
    void clear();

Q_SIGNALS:
    void stateChanged();
    void levelsChanged();
    void filterChanged();

private:
    void setupFilters(Mlt::Tractor *service);
    static void propertyChanged(mlt_service, MixerChannel *channel, mlt_event_data data);
    void publish(const QVector<double> &values);
    void reset();

    const int m_tid;
    const int m_channels;
    const int m_maxLevels;
    const bool m_dbPeak;
    const QString m_tag;
    QString m_name;
    bool m_muted{false};
    bool m_solo{false};
    bool m_monitoring{false};
    bool m_recording{false};
    double m_gain{0};
    int m_balance{0};
    QVector<double> m_values;
    QMutex m_mutex;
    QMap<int, QVector<double>> m_levels;
    std::shared_ptr<Mlt::Filter> m_levelFilter;
    std::shared_ptr<Mlt::Filter> m_monitorFilter;
    std::shared_ptr<Mlt::Filter> m_balanceFilter;
    std::unique_ptr<Mlt::Event> m_listener;
    QMetaObject::Connection m_input;
};
