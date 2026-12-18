// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "audiomixer/mixercontrols.h"
#include "scopes/colorscopes/planeexport.h"
#include "scopes/colorscopes/videoscopegraph.h"

#include <KConfig>
#include <QImageReader>
#include <QImageWriter>
#include <QTemporaryDir>

using namespace Qt::StringLiterals;

TEST_CASE("Scope options survive reopening the original config groups", "[scopes]")
{
    QTemporaryDir dir;
    REQUIRE(dir.isValid());
    const auto path = dir.filePath(u"scopesrc"_s);
    {
        KConfig config(path, KConfig::SimpleConfig);
        VideoScopeGraph graph(VideoScopeGraph::Vector, &config);
        graph.setOption(u"paintmode"_s, 5);
        graph.setOption(u"backgroundmode"_s, 1);
        graph.setOption(u"colorspace_ypbpr"_s, true);
        graph.setOption(u"gain"_s, 2.4);
        graph.setOption(u"75PBox"_s, true);
        graph.setOption(u"rec601"_s, true);
        CHECK_FALSE(graph.options().contains(u"rec601"_s));
        VideoScopeGraph histogram(VideoScopeGraph::Histogram, &config);
        histogram.setOption(u"sEnabled"_s, true);
        histogram.setOption(u"logScale"_s, true);
        histogram.setOption(u"unscaled"_s, true);
        config.sync();
    }
    KConfig config(path, KConfig::SimpleConfig);
    const auto vector = VideoScopeGraph(VideoScopeGraph::Vector, &config).options();
    CHECK(vector.value(u"paintmode"_s).toInt() == 5);
    CHECK(vector.value(u"backgroundmode"_s).toInt() == 3);
    CHECK(vector.value(u"gain"_s).toDouble() == Approx(2.4));
    CHECK(vector.value(u"75PBox"_s).toBool());
    const auto histogram = VideoScopeGraph(VideoScopeGraph::Histogram, &config).options();
    CHECK(histogram.value(u"sEnabled"_s).toBool());
    CHECK(histogram.value(u"logScale"_s).toBool());
    CHECK_FALSE(histogram.value(u"unscaled"_s).toBool());
    config.group(u"Scope_Waveform"_s).writeEntry("paintmode", 100);
    CHECK(VideoScopeGraph(VideoScopeGraph::Waveform, &config).options().value(u"paintmode"_s).toInt() <= 2);
}

TEST_CASE("Export all seven colour planes without silently overwriting a file", "[scopes]")
{
    QTemporaryDir dir;
    REQUIRE(dir.isValid());
    PlaneExport plane;
    const auto path = dir.filePath(u"plane.png"_s);
    CHECK_FALSE(plane.save(path, 0, 24, false).isEmpty());
    CHECK_FALSE(plane.save(dir.filePath(u"missing/result.png"_s), 20, 24, false).isEmpty());
    for (int mode = PlaneExport::Yuv; mode <= PlaneExport::Saturation; ++mode) {
        plane.configure(mode, 128, 50, 0);
        REQUIRE(plane.save(path, 48, 32, true).isEmpty());
        const QImage image(path);
        REQUIRE(image.size() == QSize(48, 32));
        CHECK_FALSE(plane.save(path, 2, 2, false).isEmpty());
        CHECK(QImage(path) == image);
    }
    for (const auto &format : {QByteArray("jpg"), QByteArray("tif"), QByteArray("tiff")}) {
        const auto output = dir.filePath(u"plane."_s + QString::fromLatin1(format));
        CHECK(plane.knownExtension(output));
        const auto error = plane.save(output, 24, 18, false);
        if (QImageWriter::supportedImageFormats().contains(format)) {
            REQUIRE(error.isEmpty());
            CHECK(QImage(output).size() == QSize(24, 18));
        } else {
            CHECK_FALSE(error.isEmpty());
            CHECK_FALSE(plane.exists(output));
        }
    }
    const auto noExtension = dir.filePath(u"plane"_s);
    CHECK_FALSE(plane.knownExtension(noExtension));
    REQUIRE(plane.save(noExtension, 1, 1, false).isEmpty());
    CHECK(QImageReader::imageFormat(noExtension) == "png");
    CHECK(QImage(noExtension).size() == QSize(1, 1));
}

TEST_CASE("Mixer fader and meter use their respective audio scales", "[mixer]")
{
    MixerControls controls;
    const auto stops = controls.stops();
    REQUIRE(stops.size() == 6);
    CHECK(stops.first().toMap().value(u"position"_s).toDouble() == 0);
    CHECK(stops.last().toMap().value(u"position"_s).toDouble() == 1);
    CHECK(controls.meterPosition(-100) == 0);
    CHECK(controls.meterPosition(-20) == Approx(.5));
    CHECK(controls.meterPosition(0) == 1);
    CHECK(controls.faderPosition(0) == 60);
    for (const double db : {-24., -10., -4., 0., 4., 10., 24.}) {
        CHECK(controls.faderGain(controls.faderPosition(db)) == Approx(db).margin(.01));
    }
}
