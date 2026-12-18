// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "core.h"
#include "dialogs/timeremap.h"
#include "timeline2/view/dialogs/timelinedialog.h"

TEST_CASE("Track insertion respects mixed audio order and MLT background", "[timeline]")
{
    CHECK(TimelineDialog::insertionPosition(2, false, false, false) == 3);
    CHECK(TimelineDialog::insertionPosition(2, false, true, true) == 2);
    CHECK(TimelineDialog::insertionPosition(1, true, false, false) == 2);
    CHECK(TimelineDialog::insertionPosition(1, true, true, false) == 1);
    CHECK(TimelineDialog::insertionPosition(1, true, false, true) == 1);
    CHECK(TimelineDialog::insertionPosition(1, true, true, true) == 2);
    CHECK(TimelineDialog::insertionPosition(-1, true, false, false) == 0);
    CHECK(TimelineDialog::insertionPosition(-1, false, true, true) == -1);
}

TEST_CASE("Timeline edits stay local until confirmation", "[timeline]")
{
    const QVariantMap original{{QStringLiteral("duration"), 200}};
    TimelineDialog draft(Timecode(), original);
    CHECK_FALSE(draft.result().has_value());
    CHECK(draft.formatFrame(50, 25) == QStringLiteral("00:00:03:00"));
    CHECK(draft.parseFrame(QStringLiteral("00:00:03:00"), 25) == 50);
    draft.accept({{QStringLiteral("duration"), 100}});
    REQUIRE(draft.result().has_value());
    CHECK(draft.result()->value(QStringLiteral("duration")).toInt() == 100);
    CHECK(draft.property("initial").toMap() == original);
    TimelineDialog frames(Timecode(), original, true);
    CHECK(frames.formatFrame(50, 25) == QStringLiteral("50"));
    CHECK(frames.parseFrame(QStringLiteral("50"), 25) == 50);
}

TEST_CASE("Time remap keeps source and output frames separate", "[timeline][remap]")
{
    auto clip = std::make_shared<Mlt::Producer>(pCore->getProjectProfile(), "color", "red");
    REQUIRE(clip->is_valid());
    RemapCurve curve(nullptr);
    curve.reset(clip, 0, 200, 200);
    curve.loadKeyframes({});
    const auto initial = curve.getKeyframesData();
    QMap<int, int> current;
    QMap<int, int> previous;
    QObject::connect(&curve, &RemapCurve::edited, [&current, &previous](const auto &points, const auto &old) {
        current = points;
        previous = old;
    });
    curve.seek(false, 0);
    curve.togglePoint();
    CHECK(curve.getKeyframesData() == initial);
    curve.seek(false, 72);
    curve.togglePoint();
    REQUIRE(current.size() == 3);
    CHECK(current.value(72) == 72);
    CHECK(previous.size() == 2);
    const auto withPoint = curve.getKeyframesData();
    curve.movePoint(1, false, 0, {});
    CHECK(curve.getKeyframesData() == withPoint);
    curve.movePoint(1, true, 44, {});
    CHECK(current.value(72) == 44);
    CHECK(current.value(199) == 171);
    CHECK(curve.serialize(previous) == withPoint);
    const auto moved = curve.serialize(current);
    curve.loadKeyframes(curve.serialize(previous));
    CHECK(curve.getKeyframesData() == withPoint);
    curve.loadKeyframes(moved);
    CHECK(curve.getKeyframesData() == moved);
    curve.seek(false, 199);
    curve.togglePoint();
    CHECK(curve.getKeyframesData() == moved);
}
