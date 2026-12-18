// SPDX-FileCopyrightText: 2010 Simon Andreas Eugster <simon.eu@gmail.com>
// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL

#include "spectrogram.h"

#include <KConfigGroup>
#include <KSharedConfig>
#include <QPainter>
#include <array>
#include <cmath>
#include <cstring>

namespace
{
constexpr int historyLimit = 1000;
constexpr int minimumRange = 6;
constexpr int noiseFloor = -120;

KConfigGroup settings()
{
    return KConfigGroup(KSharedConfig::openConfig(), QStringLiteral("Scope_Spectrogram"));
}

const auto colors = [] {
    std::array<QRgb, 256> map;
    for (int i = 0; i <= 51; ++i) {
        const int value = 5 * i;
        map[i] = qRgb(0, 0, value);
        map[51 + i] = qRgb(0, value, 255);
        map[102 + i] = qRgb(0, 255, 255 - value);
        map[153 + i] = qRgb(value, 255, 0);
        map[204 + i] = qRgb(255, 255 - value, 0);
    }
    return map;
}();
}

Spectrogram::Spectrogram(QQuickItem *parent)
    : QQuickPaintedItem(parent)
{
    setFillColor(Qt::black);
    const auto config = settings();
    m_windowIndex = qBound(0, config.readEntry("windowSize", 0), 3);
    m_windowFunction = qBound(0, config.readEntry("windowFunction", 0), 2);
    m_trackMouse = config.readEntry("trackMouse", true);
    m_drawGrid = config.readEntry("drawGrid", true);
    m_highlightPeaks = config.readEntry("highlightPeaks", true);
    m_maximumDb = qBound(noiseFloor + minimumRange, config.readEntry("dBmax", 0), 0);
    m_minimumDb = qBound(noiseFloor, config.readEntry("dBmin", -70), m_maximumDb - minimumRange);
    const int frequency = config.readEntry("freqMax", 0);
    m_frequencyOverride = frequency ? qBound(1000, frequency, 96000) : 0;

    connect(this, &Spectrogram::scaleChanged, this, [this] {
        m_image = {};
        update();
    });
}

Spectrogram::~Spectrogram()
{
    auto config = settings();
    config.writeEntry("windowSize", m_windowIndex);
    config.writeEntry("windowFunction", m_windowFunction);
    config.writeEntry("trackMouse", m_trackMouse);
    config.writeEntry("drawGrid", m_drawGrid);
    config.writeEntry("highlightPeaks", m_highlightPeaks);
    config.writeEntry("dBmax", m_maximumDb);
    config.writeEntry("dBmin", m_minimumDb);
    config.writeEntry("freqMax", m_frequencyOverride);
    config.sync();
}

void Spectrogram::adjustLevel(int delta, bool upper)
{
    if (upper) {
        m_maximumDb = qBound(noiseFloor + minimumRange, m_maximumDb + delta, 0);
        m_minimumDb = qMin(m_minimumDb, m_maximumDb - minimumRange);
    } else {
        m_minimumDb = qBound(noiseFloor, m_minimumDb + delta, -minimumRange);
        m_maximumDb = qMax(m_maximumDb, m_minimumDb + minimumRange);
    }
    Q_EMIT scaleChanged();
}

void Spectrogram::adjustFrequency(int delta)
{
    m_frequencyOverride = qBound(1000, maximumFrequency() + delta, 96000);
    Q_EMIT scaleChanged();
}

void Spectrogram::resetFrequency()
{
    m_frequencyOverride = 0;
    Q_EMIT scaleChanged();
}

void Spectrogram::receiveAudio(const audioShortVector &samples, int sampleRate, int channels, int samplesPerChannel)
{
    if (channels < 1 || sampleRate < 2 || samplesPerChannel < 4) {
        return;
    }
    const int requested = 256 << qBound(0, m_windowIndex, 3);
    const int available = qMin(samplesPerChannel, int(samples.size() / channels));
    const int size = qMin(requested, available) & ~1;
    if (size < 4) {
        return;
    }
    if (m_nyquist != sampleRate / 2) {
        // Rows recorded at a different sample rate use a different frequency axis.
        m_history.clear();
        m_nyquist = sampleRate / 2;
        Q_EMIT scaleChanged();
    }
    if (m_fftSize != size) {
        m_fftSize = size;
        Q_EMIT fftSizeChanged();
    }

    QVector<float> bins(size / 2);
    const auto function = static_cast<FFTTools::WindowType>(qBound(0, m_windowFunction, 2));
    m_fft.fftNormalized(samples, 0, uint(channels), bins.data(), function, uint(size));
    // Silence yields -infinity. Keep interpolation finite even at an exact bin boundary.
    for (auto &level : bins) {
        level = qMax(-180.f, level);
    }
    if (m_history.size() == historyLimit) {
        m_history.removeFirst();
    }
    m_history.append(std::move(bins));
    m_pendingRows = qMin(historyLimit, m_pendingRows + 1);
    update();
}

void Spectrogram::renderRow(int row, const QVector<float> &bins)
{
    const auto right = qMax(1U, uint(double(maximumFrequency()) * (bins.size() - 1) / m_nyquist));
    const auto levels = FFTTools::interpolatePeakPreserving(bins, uint(m_image.width()), 0, right, -180);
    auto *pixels = reinterpret_cast<QRgb *>(m_image.scanLine(row));
    const float scale = 255.f / (m_maximumDb - m_minimumDb);
    for (int x = 0; x < m_image.width(); ++x) {
        const float level = levels[x];
        const int index = qBound(0, int((level - m_minimumDb) * scale), 255);
        pixels[x] = m_highlightPeaks && level > m_maximumDb ? qRgb(255, 64, 19) : colors[index];
    }
}

void Spectrogram::paint(QPainter *painter)
{
    QSize size = boundingRect().size().toSize();
    size.setHeight(qMin(size.height(), historyLimit));
    if (size.width() < 2 || size.height() < 1) {
        return;
    }
    // Keep the raster between frames. Only resizing or rescaling needs the full FFT history.
    if (m_image.size() != size) {
        m_image = QImage(size, QImage::Format_RGB32);
        if (m_image.isNull()) {
            return;
        }
        m_image.fill(Qt::black);
        m_pendingRows = int(m_history.size());
    }
    const int rows = qMin(m_pendingRows, size.height());
    if (rows > 0 && rows < size.height()) {
        const auto bytes = (size.height() - rows) * m_image.bytesPerLine();
        std::memmove(m_image.bits(), m_image.constScanLine(rows), size_t(bytes));
    }
    for (int i = 0; i < rows; ++i) {
        renderRow(size.height() - 1 - i, m_history.at(m_history.size() - 1 - i));
    }
    m_pendingRows = 0;
    painter->drawImage(0, qRound(height()) - size.height(), m_image);
}
