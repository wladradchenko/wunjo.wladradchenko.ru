// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "monitor/spectrogram.h"

#include <KConfigGroup>
#include <KSharedConfig>
#include <QPainter>
#include <QScopeGuard>
#include <QTemporaryDir>
#include <algorithm>
#include <cmath>

namespace
{
QImage render(Spectrogram &graph, int width, int height)
{
    graph.setSize(QSizeF(width, height));
    QImage image(width, height, QImage::Format_RGB32);
    image.fill(Qt::black);
    QPainter painter(&image);
    graph.paint(&painter);
    painter.end();
    return image;
}
}

TEST_CASE("Spectrogram keeps the original scales and settings", "[spectrogram]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    const auto previousConfig = KConfig::mainConfigName();
    const auto restore = qScopeGuard([&] { KConfig::setMainConfigName(previousConfig); });
    KConfig::setMainConfigName(folder.filePath(QStringLiteral("spectrogramrc")));
    const auto file = KSharedConfig::openConfig();
    REQUIRE(file->name() == KConfig::mainConfigName());
    KConfigGroup config(file, QStringLiteral("Scope_Spectrogram"));
    config.writeEntry("windowSize", 2);
    config.writeEntry("windowFunction", 1);
    config.writeEntry("dBmin", -70);
    config.writeEntry("dBmax", 0);
    config.writeEntry("freqMax", 12000);
    SECTION("Rows are appended once and rebuilt after resize or scale changes") {
        Spectrogram graph;
        graph.resetFrequency();
        graph.setProperty("windowFunction", 0);
        // A quarter of the sample rate lands exactly on FFT bin 256.
        audioShortVector tone(1024);
        for (int i = 0; i < tone.size(); i += 4) {
            tone[i] = 16384;
            tone[i + 2] = -16384;
        }
        graph.receiveAudio(tone, 48000, 1, 1024);
        const auto original = render(graph, 512, 6);
        CHECK(original.pixel(256, 5) != qRgb(0, 0, 0));
        CHECK(original.pixel(120, 5) == qRgb(0, 0, 0));
        CHECK(render(graph, 512, 6) == original);
        graph.receiveAudio(audioShortVector(1024), 48000, 1, 1024);
        graph.receiveAudio(audioShortVector(1024), 48000, 1, 1024);
        const auto shifted = render(graph, 512, 6);
        CHECK(shifted.pixel(256, 3) == original.pixel(256, 5));
        CHECK(shifted.pixel(256, 5) == qRgb(0, 0, 0));
        render(graph, 1, 1);
        render(graph, 300, 2);
        CHECK(render(graph, 512, 6) == shifted);
        graph.setProperty("highlightPeaks", true);
        graph.adjustLevel(-12, true);
        CHECK(render(graph, 512, 6).pixel(256, 3) == qRgb(255, 64, 19));
        graph.receiveAudio(audioShortVector(1024), 44100, 1, 1024);
        CHECK(render(graph, 512, 6).pixel(256, 3) == qRgb(0, 0, 0));
    }
    SECTION("Reopen with manual scales, then resume automatic tracking") {
        {
            Spectrogram graph;
            CHECK(graph.property("windowIndex").toInt() == 2);
            CHECK(graph.property("windowFunction").toInt() == 1);
            CHECK(graph.maximumFrequency() == 12000);
            graph.receiveAudio({}, 48000, 0, 12);
            graph.receiveAudio({1, 2}, 48000, 2, 40);
            CHECK(graph.fftSize() == 0);
            graph.receiveAudio(audioShortVector(1502), 44100, 2, 2000);
            CHECK(graph.fftSize() == 750);
            graph.resetFrequency();
            CHECK(graph.maximumFrequency() == 22050);
            graph.adjustFrequency(-100000);
            CHECK(graph.maximumFrequency() == 1000);
            graph.adjustFrequency(100000);
            CHECK(graph.maximumFrequency() == 96000);
            graph.adjustLevel(-200, true);
            CHECK(graph.minimumDb() == -120);
            CHECK(graph.maximumDb() == -114);
            graph.adjustLevel(200, false);
            CHECK(graph.maximumDb() == 0);
            CHECK(graph.minimumDb() == -6);
            graph.setProperty("drawGrid", false);
            graph.setProperty("highlightPeaks", false);
            graph.setProperty("trackMouse", false);
        }
        Spectrogram reopened;
        CHECK(reopened.minimumDb() == -6);
        CHECK(reopened.maximumFrequency() == 96000);
        CHECK_FALSE(reopened.property("drawGrid").toBool());
        CHECK_FALSE(reopened.property("highlightPeaks").toBool());
        CHECK_FALSE(reopened.property("trackMouse").toBool());
        reopened.resetFrequency();
        reopened.receiveAudio(audioShortVector(2048), 48000, 1, 2048);
        CHECK(reopened.maximumFrequency() == 24000);
        CHECK(reopened.fftSize() == 1024);
    }
}

TEST_CASE("FFT handles short frames, zero padding and the Nyquist bin", "[spectrogram]")
{
    FFTTools fft;
    for (const int size : {256, 512, 1024, 2048}) {
        for (auto window : {FFTTools::Window_Rect, FFTTools::Window_Triangle, FFTTools::Window_Hamming}) {
            QVector<float> bins(size / 2);
            fft.fftNormalized(audioShortVector(128, 0), 0, 2, bins.data(), window, size);
            CHECK(std::all_of(bins.cbegin(), bins.cend(), [](float level) { return std::isinf(level) && level < 0; }));
        }
    }
}
