// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "catch.hpp"
#include "chat/chatgeneratorrules.h"
#include "chat/chathistorystore.h"
#include "chat/chatmessagemodel.h"
#include "chat/chatpaneldata.h"
#include "plugins/pluginmanifest.h"

#include <QTemporaryDir>

using namespace Qt::StringLiterals;

TEST_CASE("An empty tool result clears progress and late updates cannot reopen it", "[chat]")
{
    ChatMessageModel model;
    const auto id = u"acp-tool:1"_s;
    model.appendToolCard(id, u"motion_render"_s);
    model.updateTool(id, ChatMessage::ToolStatus::Running, 60, u"Still rendering"_s);
    model.updateTool(id, ChatMessage::ToolStatus::Done, 100, {});
    model.updateTool(id, ChatMessage::ToolStatus::Running, 70, u"Late progress"_s);
    CHECK(model.index(0).data(ChatMessageModel::ToolStatusRole).toInt() == int(ChatMessage::ToolStatus::Done));
    CHECK(model.index(0).data(ChatMessageModel::TextRole).toString().isEmpty());
}

TEST_CASE("Chat history reopens text, jobs, questions and generator values", "[chat]")
{
    QTemporaryDir folder;
    REQUIRE(folder.isValid());
    ChatHistoryStore history;
    history.setProjectFolder(folder.path());
    ChatMessageModel model;
    model.appendText(ChatMessage::Author::User, u"Preview"_s);
    model.updateLastText(ChatMessage::Author::Assistant, u"First"_s);
    model.updateLastText(ChatMessage::Author::Assistant, u"First reply"_s);
    model.appendToolCard(u"render:1"_s, u"Preview"_s);
    model.updateTool(u"render:1"_s, ChatMessage::ToolStatus::Running, 42, u"Working"_s);
    model.appendQuestion(u"permissions"_s, u"Continue?"_s, {});
    model.appendGenerator(u"card"_s, u"Voice"_s, {{u"values"_s, QJsonObject{{u"rate"_s, 1.25}}}});
    const auto id = history.createSessionId();
    history.saveSession(id, u"Rough cut"_s, model.toJson());
    ChatMessageModel restored;
    QString title;
    restored.loadJson(history.loadSession(id, &title), {u"render:1"_s});
    CHECK(title == u"Rough cut"_s);
    REQUIRE(restored.rowCount() == 5);
    CHECK(restored.index(1).data(ChatMessageModel::TextRole).toString() == u"First reply"_s);
    CHECK(restored.index(2).data(ChatMessageModel::ToolProgressRole).toInt() == 42);
    CHECK(restored.index(2).data(ChatMessageModel::ToolStatusRole).toInt() == int(ChatMessage::ToolStatus::Running));
    CHECK(restored.index(3).data(ChatMessageModel::PayloadRole).toJsonObject().contains(u"answer"_s));
    CHECK(restored.payload(u"card"_s) == model.payload(u"card"_s));
    restored.updatePayload(u"card"_s, {{u"collapsed"_s, true}, {u"values"_s, QJsonObject{{u"rate"_s, 0.75}}}});
    history.saveSession(id, title, restored.toJson());
    model.loadJson(history.loadSession(id));
    CHECK(model.index(2).data(ChatMessageModel::ToolStatusRole).toInt() == int(ChatMessage::ToolStatus::Failed));
    CHECK(model.payload(u"card"_s) == restored.payload(u"card"_s));
    history.deleteSession(id);
    CHECK(history.sessions().isEmpty());
}

TEST_CASE("Only a successful quote for the current generator values opens Generate", "[chat]")
{
    PluginGenerator generator;
    PluginField count;
    count.key = u"frames"_s;
    count.type = u"number"_s;
    count.defaultValue = 24;
    generator.fields = {count};
    generator.actions = {{u"quote"_s, u"Calculate"_s, true}};
    QJsonObject answer{{u"action"_s, u"quote"_s}, {u"ok"_s, true}, {u"asked"_s, QJsonObject{}}, {u"message"_s, u"12 credits"_s}};
    const auto state = [&](int frames) { return ChatPanelData::evaluateGenerator(generator, {{count.key, frames}}, answer); };
    CHECK(state(24).value(u"gate"_s).toString().isEmpty());
    CHECK(state(25).value(u"gate"_s).toString() == u"quote"_s);
    CHECK(state(25).value(u"message"_s).toString().isEmpty());
    answer.insert(u"pending"_s, true);
    CHECK(state(24).value(u"gate"_s).toString() == u"quote"_s);
    answer.insert(u"pending"_s, false);
    answer.insert(u"ok"_s, false);
    CHECK(state(24).value(u"gate"_s).toString() == u"quote"_s);
    answer = {};
    CHECK(state(24).value(u"gate"_s).toString() == u"quote"_s);
}

TEST_CASE("A fixed model hides the unused field and skips its required check", "[chat]")
{
    PluginGenerator generator;
    PluginField field;
    field.key = u"option"_s;
    field.label = u"Option"_s;
    field.type = u"text"_s;
    field.required = true;
    field.showIfKey = u"model"_s;
    field.showIfValue = u"fixed"_s;
    field.hideIfMatch = true;
    generator.fields = {field};
    QJsonObject values{{u"model"_s, u"fixed"_s}};
    const auto visible = [&] { return ChatPanelData::evaluateGenerator(generator, values, {}).value(u"visible"_s).toMap().value(field.key).toBool(); };
    CHECK_FALSE(visible());
    CHECK(ChatGeneratorRules::missing(generator, values).isEmpty());
    values.insert(u"model"_s, u"custom"_s);
    CHECK(visible());
    CHECK_FALSE(ChatGeneratorRules::missing(generator, values).isEmpty());
}

TEST_CASE("Generator media caps follow the model without renumbering references", "[chat]")
{
    PluginGenerator generator;
    PluginField field;
    field.type = u"media_list"_s;
    field.key = u"refs"_s;
    field.label = u"References"_s;
    field.required = true;
    field.showIfKey = u"enabled"_s;
    field.showIfValue = u"true"_s;
    field.kinds = {{u"image"_s, u"image"_s, u"Image"_s, 10, u"model"_s, {{u"small"_s, 1}}}};
    generator.fields = {field};
    QJsonObject values;
    CHECK(ChatGeneratorRules::missing(generator, values).isEmpty());
    values.insert(u"enabled"_s, true);
    CHECK_FALSE(ChatGeneratorRules::missing(generator, values).isEmpty());
    const QJsonObject refs{{u"image10"_s, u"a.png"_s}, {u"image2"_s, u"b.png"_s}};
    values.insert(field.key, refs);
    const auto media = [&](const QString &key) {
        return ChatPanelData::evaluateGenerator(generator, values, {}).value(u"media"_s).toMap().value(field.key).toMap().value(key).toList();
    };
    CHECK(ChatGeneratorRules::missing(generator, values).isEmpty());
    const auto sources = media(u"sources"_s);
    REQUIRE(sources.size() == 1);
    CHECK(sources.first().toMap().value(u"name"_s).toString() == u"image1"_s);
    values.insert(u"model"_s, u"small"_s);
    CHECK_FALSE(ChatGeneratorRules::missing(generator, values).isEmpty());
    CHECK(media(u"sources"_s).isEmpty());
    const auto items = media(u"items"_s);
    REQUIRE(items.size() == 2);
    CHECK(items.last().toMap().value(u"name"_s).toString() == u"image10"_s);
    CHECK(items.last().toMap().value(u"over"_s).toBool());
}

TEST_CASE("Chat generator rows survive history reloads and expire on session change", "[chat]")
{
    ChatMessageModel model;
    const auto id = u"generate:one"_s;
    const QJsonObject initial{{u"collapsed"_s, false}};
    const QJsonObject edited{{u"collapsed"_s, true}};
    model.appendText(ChatMessage::Author::Assistant, u"Before the card"_s);
    model.appendGenerator(id, u"First"_s, initial);
    model.appendGenerator(u"generate:two"_s, u"Second"_s, initial);
    const auto saved = model.toJson();
    int updates = 0;
    QObject::connect(&model, &ChatMessageModel::dataChanged, [&updates](const QModelIndex &first, const QModelIndex &last, const QList<int> &roles) {
        CHECK(first.row() == 1);
        CHECK(last == first);
        CHECK(roles == QList<int>{ChatMessageModel::PayloadRole});
        ++updates;
    });
    model.updatePayload(id, edited);
    model.updatePayload(id, edited);
    CHECK(updates == 1);
    CHECK(model.payload(id) == edited);
    model.clear();
    model.appendText(ChatMessage::Author::User, u"Another chat"_s);
    model.updatePayload(id, initial);
    CHECK(model.payload(id).isEmpty());
    model.loadJson(saved);
    CHECK(model.payload(id) == initial);
    model.updatePayload(id, edited);
    CHECK(updates == 2);
    CHECK(model.payload(u"generate:two"_s) == initial);
    model.loadJson({});
    CHECK(model.payload(id).isEmpty());
}

TEST_CASE("A price requires the matching action and an explicit snapshot", "[chat]")
{
    PluginGenerator generator;
    generator.actions = {{u"quote"_s, u"Calculate"_s, true}};
    QJsonObject answer{{u"action"_s, u"balance"_s}, {u"ok"_s, true}, {u"price"_s, 12}};
    int price = 99;
    CHECK(ChatGeneratorRules::gate(generator, {}, answer, &price) == u"quote"_s);
    CHECK(price == -1);
    answer.insert(u"action"_s, u"quote"_s);
    CHECK(ChatGeneratorRules::gate(generator, {}, answer, &price) == u"quote"_s);
    answer.insert(u"asked"_s, QJsonObject{});
    CHECK(ChatGeneratorRules::gate(generator, {}, answer, &price).isEmpty());
    CHECK(price == 12);
    CHECK(ChatGeneratorRules::gate(generator, {{u"seed"_s, 8}}, answer, &price) == u"quote"_s);
    CHECK(price == -1);
}
