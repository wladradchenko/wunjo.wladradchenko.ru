// SPDX-FileCopyrightText: 2010 Simon Andreas Eugster <simon.eu@gmail.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "lib/audio/fftTools.h"
#include <QImage>
#include <QQuickPaintedItem>
#include <QtQml/qqmlregistration.h>

// Frequency history for SpectrogramPanel. Audio is interleaved PCM, as in AbstractMonitor::audioSamplesSignal.
class Spectrogram : public QQuickPaintedItem
{
    Q_OBJECT
    QML_ELEMENT
    Q_PROPERTY(int windowIndex MEMBER m_windowIndex NOTIFY windowChanged)
    Q_PROPERTY(int windowFunction MEMBER m_windowFunction NOTIFY windowChanged)
    Q_PROPERTY(int fftSize READ fftSize NOTIFY fftSizeChanged)
    Q_PROPERTY(bool trackMouse MEMBER m_trackMouse NOTIFY overlayChanged)
    Q_PROPERTY(bool drawGrid MEMBER m_drawGrid NOTIFY overlayChanged)
    Q_PROPERTY(bool highlightPeaks MEMBER m_highlightPeaks NOTIFY scaleChanged)
    Q_PROPERTY(int minimumDb READ minimumDb NOTIFY scaleChanged)
    Q_PROPERTY(int maximumDb READ maximumDb NOTIFY scaleChanged)
    Q_PROPERTY(int maximumFrequency READ maximumFrequency NOTIFY scaleChanged)

public:
    explicit Spectrogram(QQuickItem *parent = nullptr);
    ~Spectrogram() override;
    void paint(QPainter *painter) override;

    int fftSize() const { return m_fftSize; }
    int minimumDb() const { return m_minimumDb; }
    int maximumDb() const { return m_maximumDb; }
    int maximumFrequency() const { return m_frequencyOverride ? m_frequencyOverride : m_nyquist; }

    Q_INVOKABLE void adjustLevel(int delta, bool upper);
    Q_INVOKABLE void adjustFrequency(int delta);
    Q_INVOKABLE void resetFrequency();

public Q_SLOTS:
    void receiveAudio(const audioShortVector &samples, int sampleRate, int channels, int samplesPerChannel);

Q_SIGNALS:
    void windowChanged();
    void fftSizeChanged();
    void overlayChanged();
    void scaleChanged();

private:
    void renderRow(int row, const QVector<float> &bins);
    FFTTools m_fft;
    QList<QVector<float>> m_history;
    QImage m_image;
    int m_pendingRows{0};
    int m_windowIndex;
    int m_windowFunction;
    int m_fftSize{0};
    int m_minimumDb;
    int m_maximumDb;
    int m_frequencyOverride;
    int m_nyquist{10000};
    bool m_trackMouse;
    bool m_drawGrid;
    bool m_highlightPeaks;
};
