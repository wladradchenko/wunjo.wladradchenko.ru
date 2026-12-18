/*
    SPDX-FileCopyrightText: 2017-2019 Nicolas Carion <french.ebook.lover@gmail.com>
    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#include "catch.hpp"
#include "test_utils.hpp"
// test specific headers
#include "doc/docundostack.hpp"
#include "doc/wunjodoc.h"

#include "assets/model/assetcommand.hpp"
#include "assets/stackitem.hpp"
#include "assets/view/widgets/curves/keyframe/keyframecurveeditor.h"
#include "assets/model/assetparametermodel.hpp"
#include "assets/view/widgets/keyframeimport.h"
#include "assets/keyframes/model/keyframemodellist.hpp"
#include "core.h"
#include "utils/effectgeometry.hpp"
#include "utils/numberexpression.hpp"
#include "effects/effectsrepository.hpp"
#include "effects/effectlist/model/effecttreemodel.hpp"
#include <QTemporaryDir>
#include <QFile>
#include "effects/effectstack/model/effectstackmodel.hpp"

TEST_CASE("Stack captions use plain text without losing literal angle signs", "[Effects]")
{
    StackItem item(nullptr);
    CHECK(item.formRow("<u>Font</u> Family").value("label") == "Font Family");
    CHECK(item.formRow("<b><u>Component #0</u></b> Noise Seed").value("label") == "Component #0 Noise Seed");
    CHECK(item.formRow("<Gain").value("label") == "<Gain");
    CHECK(item.formRow("A < B > C").value("label") == "A < B > C");
}

TEST_CASE("Effect number input", "[Effects]")
{
    QValidator::State state;
    CHECK(NumberExpression::evaluate(QStringLiteral("2 + 3 * 4"), state) == 14);
    CHECK(state == QValidator::Acceptable);
    CHECK(NumberExpression::evaluate(QStringLiteral("(2 + 3) * -2"), state) == -10);
    CHECK(state == QValidator::Acceptable);
    NumberExpression::evaluate(QStringLiteral("12 / 0"), state);
    CHECK(state == QValidator::Invalid);
}

TEST_CASE("Effect points keep both default coordinates", "[Effects]")
{
    const AssetPointInfo point({}, {QStringLiteral("0.25"), QStringLiteral("0.75")}, {}, {}, {});
    CHECK(point.getDefaultValue() == QPointF(0.25, 0.75));
}

TEST_CASE("Geometry fields and monitor share project coordinates", "[Effects]")
{
    EffectGeometry geometry;
    geometry.profile = QSize(1920, 1080);
    geometry.source = QSize(800, 600);
    geometry.hasOpacity = true;
    REQUIRE(geometry.read(QStringLiteral("120 80 601 401 0.375")));
    SECTION("Moving preserves fractional opacity")
    {
        geometry.move(-50, 180);
        CHECK(geometry.value() == QStringLiteral("-50 180 601 401 0.375000"));
        geometry.hasOpacity = false;
        CHECK(geometry.value() == QStringLiteral("-50 180 601 401"));
    }
    SECTION("Composite stores percent opacity even when moving a nearly transparent frame")
    {
        geometry.opacityUnit = 100.;
        REQUIRE(geometry.read(QStringLiteral("20 40 600 400 1")));
        CHECK(geometry.opacity == Approx(0.01));
        geometry.move(10, 20);
        CHECK(geometry.value() == QStringLiteral("10 20 600 400 1.000000"));
    }
    SECTION("Scaling preserves a half-pixel center")
    {
        const auto center = QRectF(geometry.rect).center();
        geometry.setScale(50.);
        CHECK(QRectF(geometry.rect).center() == center);
        geometry.setScale(125.);
        CHECK(QRectF(geometry.rect).center() == center);
    }
    SECTION("Lock uses the selected aspect ratio")
    {
        geometry.locked = true;
        geometry.resize(2, 640);
        CHECK(geometry.rect.size() == QSize(640, 360));
        geometry.original = true;
        geometry.resize(3, 480);
        CHECK(geometry.rect.size() == QSize(640, 480));
        CHECK(geometry.scale() == Approx(80.));
    }
    SECTION("Frame fit respects rotation and a custom pivot")
    {
        geometry.angle = 90.;
        geometry.anchor = QPointF(0.25, 0.75);
        geometry.fit(EffectGeometry::Fit::Frame);
        CHECK(geometry.rect.size() == QSize(1080, 810));
        CHECK((geometry.bounds().center() - QPointF(960, 540)).manhattanLength() <= 1.);
        geometry.align(Qt::AlignLeft | Qt::AlignBottom);
        CHECK(qAbs(geometry.bounds().left()) <= 0.5);
        CHECK(qAbs(geometry.bounds().bottom() - 1080.) <= 0.5);
    }
    SECTION("Mapped effects keep the region within the frame")
    {
        geometry.minimum = QPoint(1, 1);
        geometry.maximum = QSize(1919, 1079);
        geometry.minSize = QSize(1, 1);
        geometry.setRect(QRect(1800, 800, 300, 500));
        CHECK(geometry.rect == QRect(1800, 800, 119, 279));
        geometry.move(-10, -10);
        CHECK(geometry.rect.topLeft() == QPoint(1, 1));
        geometry.resize(2, 0);
        CHECK(geometry.rect.width() == 1);
    }
}

QString anEffect;
TEST_CASE("Effects stack", "[Effects]")
{
    // Create timeline
    auto binModel = pCore->projectItemModel();
    std::shared_ptr<DocUndoStack> undoStack = std::make_shared<DocUndoStack>(nullptr);

    // Here we do some trickery to enable testing.
    // We mock the project class so that the undoStack function returns our undoStack
    WunjoDoc document(undoStack);

    pCore->projectManager()->testSetDocument(&document);
    QDateTime documentDate = QDateTime::currentDateTime();
    WunjoTests::updateTimeline(false, QString(), QString(), documentDate, 0);
    auto timeline = document.getTimeline(document.uuid());
    pCore->projectManager()->testSetActiveTimeline(timeline);

    // Create a request
    int tid1;
    REQUIRE(timeline->requestTrackInsertion(-1, tid1));

    // Create clip
    QString binId = WunjoTests::createProducer(pCore->getProjectProfile(), "red", binModel);
    int cid1;
    REQUIRE(timeline->requestClipInsertion(binId, tid1, 100, cid1));
    std::shared_ptr<ProjectClip> clip = binModel->getClipByBinID(binId);

    auto model = clip->getEffectStack();

    REQUIRE(model->checkConsistency());
    REQUIRE(model->rowCount() == 0);

    // Check whether repo works
    QVector<QPair<QString, QString>> effects = EffectsRepository::get()->getNames();
    REQUIRE(!effects.isEmpty());

    anEffect = QStringLiteral("sepia"); // effects.first().first;

    REQUIRE(!anEffect.isEmpty());

    SECTION("Missing effects cannot change the stack or the undo history")
    {
        REQUIRE(model->appendEffect(QStringLiteral("qtblend")));
        const auto undoIndex = undoStack->index();
        const auto undoCount = undoStack->count();
        const auto active = model->getActiveEffect();
        const auto missing = QStringLiteral("wunjo.unavailable-test-effect");
        REQUIRE_FALSE(EffectsRepository::get()->exists(missing));
        CHECK_FALSE(model->appendEffect(missing));
        Fun undo = []() { return true; };
        Fun redo = []() { return true; };
        CHECK_FALSE(model->appendEffectWithUndo(missing, undo, redo).first);

        QDomDocument group;
        auto root = group.appendChild(group.createElement(QStringLiteral("effectgroup"))).toElement();
        for (const auto &id : {QStringLiteral("sepia"), missing}) {
            auto effect = group.createElement(QStringLiteral("effect"));
            effect.setAttribute(QStringLiteral("id"), id);
            root.appendChild(effect);
        }
        CHECK_FALSE(model->copyXmlEffect(root));
        CHECK(model->rowCount() == 1);
        CHECK(model->getActiveEffect() == active);
        CHECK(undoStack->index() == undoIndex);
        CHECK(undoStack->count() == undoCount);
        REQUIRE(model->checkConsistency());
        undoStack->undo();
        CHECK(model->rowCount() == 0);
        undoStack->redo();
        CHECK(model->rowCount() == 1);
    }

    SECTION("Failed custom effect rename keeps the original XML and the effect")
    {
        QTemporaryDir folder;
        REQUIRE(folder.isValid());
        QFile source(folder.filePath(QStringLiteral("different-file-name.xml")));
        const QByteArray xml = R"(<effect id="test-custom-id" type="customVideo" tag="qtblend"><name>Example</name></effect>)";
        REQUIRE(source.open(QIODevice::WriteOnly));
        REQUIRE(source.write(xml) == xml.size());
        source.close();

        auto &repository = EffectsRepository::get();
        const auto id = repository->reloadCustom(source.fileName()).first;
        REQUIRE(id == QStringLiteral("test-custom-id"));
        CHECK(repository->getCustomPath(id) == source.fileName());
        const auto catalog = EffectTreeModel::construct(QString(), nullptr);
        const auto matches = catalog->match(catalog->index(0, 0), AssetTreeModel::IdRole, id, 1, Qt::MatchExactly);
        REQUIRE(matches.size() == 1);
        const auto index = matches.first();
        CHECK_FALSE(catalog->editCustomAsset(QStringLiteral("qtblend"), {}, index).isEmpty());
        CHECK_FALSE(catalog->editCustomAsset(QString(512, QLatin1Char('a')), {}, index).isEmpty());
        CHECK(repository->exists(id));
        REQUIRE(source.open(QIODevice::ReadOnly));
        CHECK(source.readAll() == xml);
        repository->unregisterEffect(id);
    }

    SECTION("Updating one preset preserves other presets from the legacy file")
    {
        REQUIRE(model->appendEffect(QStringLiteral("qtblend")));
        auto effect = model->getAssetModelById(QStringLiteral("qtblend"));
        REQUIRE(effect);
        QTemporaryDir folder;
        REQUIRE(folder.isValid());
        const QString path = folder.filePath(QStringLiteral("qtblend.json"));
        QFile file(path);
        REQUIRE(file.open(QIODevice::WriteOnly));
        REQUIRE(file.write(R"({"Keep":{"rotation":17},"Replace":{"rotation":42}})") > 0);
        file.close();
        effect->savePreset(path, QStringLiteral("Replace"));
        CHECK(effect->getPresetList(path).size() == 2);
        const auto kept = effect->loadPreset(path, QStringLiteral("Keep"));
        REQUIRE(kept.size() == 1);
        CHECK(kept.first().second.toInt() == 17);
        effect->deletePreset(path, QStringLiteral("Replace"));
        CHECK(effect->getPresetList(path) == QStringList{QStringLiteral("Keep")});
        effect->deletePreset(path, QStringLiteral("Keep"));
        CHECK_FALSE(file.exists());
    }

    SECTION("Color wheel undo keeps channels and frames separate")
    {
        REQUIRE(model->appendEffect(QStringLiteral("lift_gamma_gain")));
        const auto effect = model->getAssetModelById(QStringLiteral("lift_gamma_gain"));
        REQUIRE(effect);
        REQUIRE(effect->rowCount() >= 6);
        const QList<QModelIndex> lift{effect->index(0, 0), effect->index(1, 0), effect->index(2, 0)};
        const QList<QModelIndex> gamma{effect->index(3, 0), effect->index(4, 0), effect->index(5, 0)};
        const QStringList source{QStringLiteral("0"), QStringLiteral("0"), QStringLiteral("0")};
        const QStringList values{QStringLiteral("0.2"), QStringLiteral("0.3"), QStringLiteral("0.4")};
        AssetMultiKeyframeCommand first(effect, lift, source, values, GenTime());
        AssetMultiKeyframeCommand otherWheel(effect, gamma, source, values, GenTime());
        AssetMultiKeyframeCommand otherFrame(effect, lift, source, values, GenTime(1.0));
        CHECK_FALSE(first.mergeWith(&otherWheel));
        CHECK_FALSE(first.mergeWith(&otherFrame));
    }

    SECTION("Keyframe import is a single reversible preview")
    {
        auto stack = timeline->getClipEffectStackModel(cid1);
        REQUIRE(stack->appendEffect(QStringLiteral("qtblend")));
        auto effect = stack->getAssetModelById(QStringLiteral("qtblend"));
        REQUIRE(effect);
        effect->prepareKeyframes();
        auto keys = effect->getKeyframeModel();
        const auto rect = effect->getParamIndexFromName(QStringLiteral("rect"));
        REQUIRE(rect.isValid());
        const auto original = keys->getInterpolatedValue(0, rect);
        const auto clipboard = QStringLiteral("5=20 30 200 100 1;15|=60 50 180 90 0.75;25=100 80 160 80 0.5");
        const auto undoIndex = undoStack->index();

        SECTION("Actual range only changes the plot scale for geometry")
        {
            KeyframeImport dialog(clipboard, effect, 0, 55);
            const auto before = keys->snapshot();
            auto channel = [&dialog]() { return dialog.options().value("plots").toList().first().toMap(); };
            REQUIRE(dialog.options().value("plots").toList().size() == 4);
            CHECK(channel().value("low").toDouble() == 0);
            dialog.setOption("actual", true);
            CHECK(channel().value("low").toDouble() == Approx(20));
            CHECK(channel().value("high").toDouble() == Approx(100));
            CHECK((keys->snapshot() == before));
        }

        SECTION("Reject malformed input without touching the model")
        {
            for (const auto &text : QStringList{"[]", "0=foo;1=bar", "0=1 2;1=3 4", "{\"0\":[[1,2]]}"}) {
                KeyframeImport invalid(text, effect, 0, 55);
                CHECK_FALSE(invalid.accept());
            }
            CHECK(keys->count() == 1);
            CHECK(undoStack->index() == undoIndex);
        }

        SECTION("Limit to one frame, change the offset and cancel")
        {
            KeyframeImport dialog(clipboard, effect, 0, 55);
            REQUIRE(keys->count() == 3);
            dialog.setOption("limit", 1);
            CHECK(keys->count() == 1);
            CHECK(keys->getInterpolatedValue(0, rect).toString().startsWith("20 30 "));
            dialog.setOption("offset", 8);
            CHECK(keys->hasKeyframe(8));
            CHECK(keys->getInterpolatedValue(0, rect) == original);
            dialog.cancel();
            CHECK(keys->count() == 1);
            CHECK(keys->getInterpolatedValue(0, rect) == original);
            CHECK(undoStack->index() == undoIndex);
        }

        SECTION("Changing sources restores the previous channel and scales only on request")
        {
            const auto rotation = effect->getParamIndexFromName(QStringLiteral("rotation"));
            REQUIRE(rotation.isValid());
            const auto json = QStringLiteral(R"([{"name":"rotation","value":"0=10;10=20;20=30","min":0,"max":40},)"
                                             R"({"name":"rect","value":"0=25 50 120 240 1;30=75 100 60 120 0.5"}])");
            KeyframeImport dialog(json, effect, 0, 55);
            REQUIRE(dialog.options().value("source").toInt() == 1);
            CHECK(keys->hasKeyframe(30));
            dialog.setOption("source", 0);
            CHECK_FALSE(keys->hasKeyframe(30));
            CHECK(keys->getInterpolatedValue(0, rect) == original);
            CHECK(keys->getInterpolatedValue(10, rotation).toDouble() == Approx(20));
            dialog.setOption("remap", true);
            dialog.setOption("low", -10);
            dialog.setOption("high", 10);
            CHECK(keys->getInterpolatedValue(0, rotation).toDouble() == Approx(-5));
            dialog.setOption("actual", true);
            CHECK(keys->getInterpolatedValue(0, rotation).toDouble() == Approx(-10));
            CHECK(keys->getInterpolatedValue(20, rotation).toDouble() == Approx(10));
            dialog.setOption("limit", 2);
            CHECK_FALSE(keys->hasKeyframe(10));
            CHECK(keys->hasKeyframe(20));
            dialog.cancel();
            CHECK(keys->count() == 1);
        }

        SECTION("Clip limits, position anchors and interpolation")
        {
            KeyframeImport dialog(clipboard, effect, 0, 55);
            dialog.setOption("mode", 1);
            dialog.setOption("sourceAnchor", 4);
            CHECK(keys->getInterpolatedValue(0, rect).toString().startsWith("120 80 "));
            CHECK(keys->getKeyModel(rect)->data(keys->getKeyModel(rect)->index(1), KeyframeModel::TypeRole).toInt() == int(KeyframeType::Discrete));
            dialog.setOption("offset", 50);
            CHECK(keys->hasKeyframe(50));
            CHECK(keys->hasKeyframe(54));
            CHECK_FALSE(keys->hasKeyframe(60));
            CHECK(dialog.options().value("duration").toInt() == 5);
            dialog.setOption("offset", 0);
            CHECK(dialog.options().value("duration").toInt() == 21);
        }

        SECTION("Trim, map a single component and preserve the preview across undo and redo")
        {
            KeyframeImport dialog(clipboard, effect, 0, 55);
            dialog.setOption("inFrame", 15);
            dialog.setOption("offset", 7);
            dialog.setOption("mode", 4);
            dialog.setOption("dx", 10);
            REQUIRE(keys->hasKeyframe(7));
            REQUIRE(keys->hasKeyframe(17));
            CHECK_FALSE(keys->hasKeyframe(10));
            const auto value = keys->getInterpolatedValue(7, rect).toString();
            CHECK(value.section(' ', 0, 0).toInt() == 70);
            CHECK(value.section(' ', 1, 3) == original.toString().section(' ', 1, 3));
            CHECK(undoStack->index() == undoIndex);
            REQUIRE(dialog.accept());
            CHECK(undoStack->index() == undoIndex + 1);
            undoStack->undo();
            CHECK(keys->count() == 1);
            CHECK(keys->getInterpolatedValue(0, rect) == original);
            undoStack->redo();
            CHECK(keys->getInterpolatedValue(7, rect).toString() == value);
            CHECK(keys->hasKeyframe(17));
        }
    }

    SECTION("Rotoscoping import sorts numeric frame names and restores the empty spline")
    {
        auto stack = timeline->getClipEffectStackModel(cid1);
        REQUIRE(stack->appendEffect(QStringLiteral("rotoscoping")));
        auto effect = stack->getAssetModelById(QStringLiteral("rotoscoping"));
        REQUIRE(effect);
        effect->prepareKeyframes();
        auto keys = effect->getKeyframeModel();
        const auto original = keys->snapshot();
        const auto shape = QStringLiteral(R"([[[0,0],[0,0],[0,0]],[[1,0],[1,0],[1,0]],[[1,1],[1,1],[1,1]]])");
        KeyframeImport dialog(QStringLiteral(R"({"10":%1,"2":%1,"3":%1})").arg(shape), effect, 0, 55);
        CHECK(keys->hasKeyframe(0));
        CHECK(keys->hasKeyframe(1));
        CHECK(keys->hasKeyframe(8));
        dialog.setOption("limit", 2);
        CHECK_FALSE(keys->hasKeyframe(1));
        CHECK(keys->hasKeyframe(8));
        dialog.cancel();
        CHECK((keys->snapshot() == original));
    }

    SECTION("Keyframe graph keeps row and frame distinct")
    {
        auto stack = timeline->getClipEffectStackModel(cid1);
        REQUIRE(stack->appendEffect(QStringLiteral("qtblend")));
        auto effect = stack->getAssetModelById(QStringLiteral("qtblend"));
        REQUIRE(effect);
        effect->prepareKeyframes();
        auto keys = effect->getKeyframeModel();
        REQUIRE(keys);
        const auto rect = effect->getParamIndexFromName(QStringLiteral("rect"));
        REQUIRE(rect.isValid());
        REQUIRE(keys->addKeyframe(GenTime(30, pCore->getCurrentFps()), KeyframeType::Linear));
        REQUIRE(keys->count() == 2);

        KeyframeCurveEditor graph(keys, true, nullptr);
        graph.setDuration(55);
        graph.addChannel(rect, 4);
        graph.select(0);
        const auto plot = graph.plot(400);
        const auto points = plot.value(QStringLiteral("points")).value<QList<QPointF>>();
        REQUIRE(points.size() == 2);
        CHECK(points.last().x() == 30.);
        CHECK(plot.value(QStringLiteral("samples")).value<QList<QPointF>>().size() == 55);

        const auto original = keys->getInterpolatedValue(30, rect);
        graph.begin(1);
        CHECK(keys->activeKeyframe() == 1);
        graph.drag(36, 0.25, false);
        graph.finish(true);
        CHECK(keys->hasKeyframe(36));
        CHECK_FALSE(keys->hasKeyframe(30));
        CHECK(keys->getInterpolatedValue(36, rect).toString().section(QLatin1Char(' '), 4).toDouble() == Approx(0.95));
        undoStack->undo();
        REQUIRE(keys->hasKeyframe(30));
        CHECK(keys->getInterpolatedValue(30, rect) == original);
        undoStack->redo();
        REQUIRE(keys->hasKeyframe(36));

        graph.begin(1);
        graph.drag(51, 0.1, true);
        CHECK(keys->hasKeyframe(36));
        graph.finish(false);
        graph.toggle(0, 0, 0);
        CHECK(keys->count() == 2);
        graph.toggle(1, 36, 0);
        CHECK(keys->count() == 1);
        CHECK(keys->hasKeyframe(0));
    }

    SECTION("Create and delete effects")
    {
        REQUIRE(model->appendEffect(anEffect));
        REQUIRE(model->checkConsistency());
        REQUIRE(model->rowCount() == 1);

        REQUIRE(model->appendEffect(anEffect));
        REQUIRE(model->checkConsistency());
        REQUIRE(model->rowCount() == 2);

        undoStack->undo();
        REQUIRE(model->checkConsistency());
        REQUIRE(model->rowCount() == 1);
    }

    SECTION("A deleted bin clip has no effect stack")
    {
        REQUIRE(binModel->getClipEffectStack(binId.toInt()) == model);
        REQUIRE(binModel->requestBinClipDeletionById(binId));
        REQUIRE_FALSE(binModel->getClipEffectStack(binId.toInt()));
    }

    SECTION("Create cut with fade in")
    {
        auto clipModel = timeline->getClipEffectStackModel(cid1);
        REQUIRE(clipModel->rowCount() == 0);
        clipModel->appendEffect("fade_from_black");
        REQUIRE(clipModel->checkConsistency());
        REQUIRE(clipModel->rowCount() == 1);

        int l = timeline->getClipPlaytime(cid1);
        REQUIRE(TimelineFunctions::requestClipCut(timeline, cid1, 100 + l - 10));
        int splitted = timeline->getClipByPosition(tid1, 100 + l - 9);
        auto splitModel = timeline->getClipEffectStackModel(splitted);
        REQUIRE(clipModel->rowCount() == 1);
        REQUIRE(splitModel->rowCount() == 0);
    }

    SECTION("Create cut with fade out")
    {
        auto clipModel = timeline->getClipEffectStackModel(cid1);
        REQUIRE(clipModel->rowCount() == 0);
        clipModel->appendEffect("fade_to_black");
        REQUIRE(clipModel->checkConsistency());
        REQUIRE(clipModel->rowCount() == 1);

        int l = timeline->getClipPlaytime(cid1);
        REQUIRE(TimelineFunctions::requestClipCut(timeline, cid1, 100 + l - 10));
        int splitted = timeline->getClipByPosition(tid1, 100 + l - 9);
        auto splitModel = timeline->getClipEffectStackModel(splitted);
        REQUIRE(clipModel->rowCount() == 0);
        REQUIRE(splitModel->rowCount() == 1);
    }
    timeline.reset();
    clip.reset();
    pCore->projectManager()->closeCurrentDocument(false, false);
}
