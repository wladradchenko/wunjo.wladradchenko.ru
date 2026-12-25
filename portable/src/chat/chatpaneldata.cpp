// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "layouts/editorcommands.h"
#include "chatpaneldata.h"

#include "acpagents.h"
#include "chatbrain.h"
#include "chatgeneratorrules.h"
#include "chatguidancestore.h"
#include "chathistorystore.h"
#include "core.h"
#include "motion/motionworkspace.h"
#include "plugins/plugineffects.h"
#include "plugins/pluginmanager.h"
#include "plugins/pluginsetstore.h"

#include <KActionCollection>
#include <KLocalizedString>
#include <QClipboard>
#include <QFile>
#include <QFileInfo>
#include <QGuiApplication>
#include <QImageReader>
#include <QRegularExpression>
#include <QTextBlock>
#include <QTextCursor>
#include <QTextDocumentFragment>
#include <QTimer>

using namespace Qt::StringLiterals;
namespace Guidance = ChatGuidanceStore;

namespace {
bool validSessionId(const QString &id)
{
    return !id.isEmpty() && !id.contains(u'/') && !id.contains(u'\\');
}

Guidance::Kind documentKind(bool loops)
{
    return loops ? Guidance::Kind::Loop : Guidance::Kind::Skill;
}

QString translated(const QString &text)
{
    return text.isEmpty() ? text : i18n(text.toUtf8().constData());
}

QString originHint(Guidance::Origin origin, const QString &plugin)
{
    switch (origin) {
    case Guidance::Origin::Builtin:
        return i18n("Built in. Editing it keeps your version; deleting it hides it.");
    case Guidance::Origin::BuiltinEdited:
        return i18n("Built in, edited by you — your version is the one used.");
    case Guidance::Origin::Plugin:
        return i18n("From %1. Editing it keeps your version; deleting it hides it.", plugin);
    case Guidance::Origin::PluginEdited:
        return i18n("From %1, edited by you — your version is the one used.", plugin);
    default:
        return {};
    }
}

void setReplyMarkdown(QTextDocument *document, const QString &source)
{
    document->setIndentWidth(22);
    constexpr auto features = QTextDocument::MarkdownFeatures(QTextDocument::MarkdownDialectGitHub) | QTextDocument::MarkdownNoHTML;
    if (!source.contains(u"![")) {
        document->setMarkdown(source, features);
        return;
    }

    // Remove image objects before the view can load local or remote resources.
    // Let the parser distinguish images from Markdown examples in code blocks.
    QTextDocument draft;
    draft.setLayoutEnabled(false);
    draft.setMarkdown(source, features);
    const QString object(QChar::ObjectReplacementCharacter);
    auto image = draft.find(object);
    while (!image.isNull()) {
        const auto format = image.charFormat();
        if (format.isImageFormat()) {
            const auto alt = format.stringProperty(QTextFormat::ImageAltText);
            image.insertText(alt.isEmpty() ? i18n("Image") : alt, QTextCharFormat());
        }
        image = draft.find(object, image);
    }
    QTextCursor cursor(document);
    cursor.select(QTextCursor::Document);
    cursor.insertFragment(QTextDocumentFragment(&draft));
}

void removeReplyDecorations(QTextDocument *document)
{
    // Filter prose after parsing so code samples and link targets stay intact.
    static const QRegularExpression decoration(uR"((?x)
        (?:
            [0-9#*]\x{FE0F}?\x{20E3}                                      # keycaps
          | (?:\p{Emoji_Presentation}|\p{Extended_Pictographic}\x{FE0F}|[\x{2639}\x{263A}\x{2764}])
            [\x{FE0F}\x{200D}\x{E0020}-\x{E007F}]*                        # selectors, joiners and flag tags
          | (?<!\S)[:;=]-?[()DPp]+(?=\s|$)                                # standalone smileys
        )+
    )"_s);
    auto match = document->find(decoration);
    while (!match.isNull()) {
        if (!match.blockFormat().hasProperty(QTextFormat::BlockCodeLanguage) && !match.charFormat().fontFixedPitch()) {
            const int start = match.selectionStart();
            const int end = match.selectionEnd();
            if (document->characterAt(end) == u' ' && (start == match.block().position() || document->characterAt(start - 1) == u' ')) {
                match.movePosition(QTextCursor::NextCharacter, QTextCursor::KeepAnchor);
            } else if (end == match.block().position() + match.block().length() - 1 && start > 0 && document->characterAt(start - 1) == u' ') {
                match.setPosition(end);
                match.setPosition(start - 1, QTextCursor::KeepAnchor);
            }
            match.removeSelectedText();
        }
        match = document->find(decoration, match);
    }
}
}

ChatPanelData::ChatPanelData(ChatHistoryStore &history, QObject *parent)
    : QObject(parent)
    , m_history(history)
{
    connect(&PluginManager::instance(), &PluginManager::setsChanged, this, &ChatPanelData::voicesChanged);
    connect(&PluginManager::instance(), &PluginManager::pluginsChanged, this, &ChatPanelData::documentsChanged);
}

void ChatPanelData::formatReply(QQuickTextDocument *target, const QString &source) const
{
    auto *document = target ? target->textDocument() : nullptr;
    if (!document) {
        return;
    }
    setReplyMarkdown(document, source);
    QTextCursor edit(document);
    edit.beginEditBlock();
    // Qt marks fenced code as non-breakable even when the TextEdit wraps.
    for (auto block = document->begin(); block.isValid(); block = block.next()) {
        auto format = block.blockFormat();
        if (format.nonBreakableLines()) {
            format.setNonBreakableLines(false);
            if (block.previous().isValid() && !block.previous().blockFormat().hasProperty(QTextFormat::BlockCodeFence)) {
                format.setTopMargin(6);
            }
            if (block.next().isValid() && !block.next().blockFormat().hasProperty(QTextFormat::BlockCodeFence)) {
                format.setBottomMargin(12);
            }
            QTextCursor(block).setBlockFormat(format);
        }
    }

    removeReplyDecorations(document);
    edit.endEditBlock();
}

void ChatPanelData::copyReply(QQuickTextDocument *target) const
{
    if (target && target->textDocument()) {
        QGuiApplication::clipboard()->setText(target->textDocument()->toPlainText());
    }
}

QVariantList ChatPanelData::sessions() const
{
    QVariantList rows;
    const auto sessions = m_history.sessions();
    for (const auto &item : sessions) {
        if (!validSessionId(item.id)) {
            continue;
        }
        rows << QVariantMap{{u"id"_s, item.id}, {u"name"_s, item.title.isEmpty() ? i18n("Untitled chat") : item.title},
                            {u"description"_s, item.updatedAt.toString(u"d MMM yyyy, hh:mm"_s)}};
    }
    return rows;
}

void ChatPanelData::deleteSession(const QString &id)
{
    if (validSessionId(id)) {
        m_history.deleteSession(id);
        Q_EMIT sessionsChanged();
    }
}

QVariantList ChatPanelData::motionSkills() const
{
    auto *workspace = MotionWorkspace::current();
    if (!workspace) {
        return {};
    }
    auto guides = workspace->request({{u"action"_s, u"skills"_s}}).value(u"skills"_s).toList();
    for (auto &entry : guides) {
        auto guide = entry.toMap();
        guide.insert(u"hint"_s, translated(guide.value(u"hint"_s).toString()));
        entry = guide;
    }
    return guides;
}

QVariantList ChatPanelData::documents(bool loops) const
{
    QVariantList rows;
    const auto kind = documentKind(loops);
    const auto selection = loops ? QStringList{Guidance::selectedLoop()} : Guidance::selectedSkills();
    const auto names = Guidance::list(kind);
    for (const auto &name : names) {
        const auto origin = Guidance::origin(kind, name);
        QVariantMap row{{u"name"_s, name}, {u"selected"_s, selection.contains(name)}, {u"builtin"_s, origin == Guidance::Origin::Builtin}};
        QString plugin;
        if (origin == Guidance::Origin::Plugin || origin == Guidance::Origin::PluginEdited) {
            const auto manifest = PluginManager::instance().plugin(Guidance::pluginOf(kind, name));
            plugin = manifest.name();
            row.insert(u"icon"_s, manifest.icon());
        }
        row.insert(u"hint"_s, originHint(origin, plugin));
        rows << row;
    }
    return rows;
}

QString ChatPanelData::readDocument(bool loops, const QString &name) const
{
    return Guidance::read(documentKind(loops), name);
}

bool ChatPanelData::saveDocument(bool loops, const QString &original, const QString &name, const QString &text)
{
    const auto kind = documentKind(loops);
    const QString title = name.trimmed();
    // Keep the original document if the new name or the write fails.
    if (!Guidance::write(kind, title, text)) {
        return false;
    }
    const bool saved = original.isEmpty() || original == title || Guidance::remove(kind, original);
    Q_EMIT documentsChanged();
    return saved;
}

QStringList ChatPanelData::importDocuments(bool loops, const QList<QUrl> &files)
{
    QStringList errors;
    for (const auto &url : files) {
        QFile file(url.toLocalFile());
        const QFileInfo info(file);
        if (!file.open(QIODevice::ReadOnly | QIODevice::Text) || !Guidance::write(documentKind(loops), info.completeBaseName(), QString::fromUtf8(file.readAll()))) {
            errors << info.fileName();
        }
    }
    Q_EMIT documentsChanged();
    return errors;
}

bool ChatPanelData::deleteDocument(bool loops, const QString &name)
{
    const bool removed = Guidance::remove(documentKind(loops), name);
    Q_EMIT documentsChanged();
    return removed;
}

void ChatPanelData::selectDocument(bool loops, const QString &name, bool checked)
{
    if (loops) {
        Guidance::setSelectedLoop(checked ? name : QString());
    } else {
        auto selection = Guidance::selectedSkills();
        selection.removeAll(name);
        if (checked) {
            selection.append(name);
        }
        Guidance::setSelectedSkills(selection);
    }
    Q_EMIT documentsChanged();
}

QVariantList ChatPanelData::models() const
{
    QVariantList rows;
    const auto current = ChatBrain::current();
    const auto options = ChatBrain::localOptions();
    for (const auto &option : options) {
        rows << QVariantMap{{u"id"_s, option.id}, {u"name"_s, option.name}, {u"description"_s, option.description},
                            {u"group"_s, i18n("On this computer")}, {u"installed"_s, option.ready}, {u"selected"_s, current == option.id}};
    }
    const auto agents = AcpAgents::registry();
    for (const auto &agent : agents) {
        const auto id = agent[u"id"_s].toString();
        const QString mode = ChatBrain::AcpPrefix() + id;
        rows << QVariantMap{{u"id"_s, mode}, {u"name"_s, agent[u"name"_s].toString()}, {u"description"_s, agent[u"description"_s].toString()},
                            {u"group"_s, i18n("Agents")}, {u"installed"_s, AcpAgents::isInstalled(agent.toObject())}, {u"selected"_s, current == mode}};
    }
    return rows;
}

QVariantList ChatPanelData::suggestions(const QString &query) const
{
    const QString needle = query.trimmed();
    if (needle.size() < 2 || !pCore) {
        return {};
    }
    QSet<QString> seen;
    QVariantList rows;
    const auto actions = pCore->commands().actionCollection()->actions();
    for (auto *action : actions) {
        if (!action || action->isSeparator()) {
            continue;
        }
        const QString name = KLocalizedString::removeAcceleratorMarker(action->text());
        if (!seen.contains(name) && name.contains(needle, Qt::CaseInsensitive)) {
            seen.insert(name);
            rows << QVariantMap{{u"name"_s, name}, {u"shortcut"_s, action->shortcut().toString(QKeySequence::NativeText)},
                                {u"action"_s, QVariant::fromValue(action)}};
            if (rows.size() == 5) {
                break;
            }
        }
    }
    return rows;
}

void ChatPanelData::triggerSuggestion(QAction *action)
{
    if (!action) {
        return;
    }
    // The composer first returns focus to the panel. A suggestion may have
    // been replaced while the input was open.
    QTimer::singleShot(0, action, [action]() {
        if (pCore && action->isEnabled() && action->isVisible() && pCore->commands().action(action->objectName()) == action) {
            action->trigger();
        }
    });
}

QVariantMap ChatPanelData::attachment(const QString &path) const
{
    static const QStringList audio{u"wav"_s, u"mp3"_s, u"aac"_s, u"m4a"_s, u"flac"_s, u"ogg"_s};
    const QFileInfo file(path);
    const auto icon = audio.contains(file.suffix().toLower()) ? u"audio-x-generic"_s : u"video-x-generic"_s;
    const QUrl thumbnail = file.isFile() && !QImageReader::imageFormat(path).isEmpty() ? QUrl::fromLocalFile(path) : QUrl();
    return {{u"thumbnail"_s, thumbnail}, {u"icon"_s, icon}, {u"name"_s, file.fileName()}};
}

QVariantList ChatPanelData::voices(const QString &plugin, const QString &kind) const
{
    QVariantList rows;
    const auto sets = PluginSets::sets(plugin, kind);
    for (const auto &set : sets) {
        const QFileInfo file(set.file);
        const QString kept = file.absolutePath() + u'/' + file.completeBaseName() + u".wav"_s;
        const auto duration = set.count > 0 ? u"%1:%2"_s.arg(set.count / 60).arg(set.count % 60, 2, 10, u'0') : QString();
        rows << QVariantMap{{u"file"_s, set.file}, {u"name"_s, set.name}, {u"duration"_s, duration}, {u"source"_s, set.source},
                            {u"thumb"_s, QUrl::fromLocalFile(set.thumb)}, {u"sound"_s, QFileInfo::exists(kept) ? kept : set.source}};
    }
    return rows;
}

QVariantMap ChatPanelData::form(const QString &plugin, const QString &generator) const
{
    const auto manifest = PluginManager::instance().plugin(plugin);
    const auto card = manifest.generator(generator);
    if (!manifest.isGenerator() || !card.isValid()) {
        return {};
    }
    QVariantList fields;
    for (const auto &field : card.fields) {
        QStringList labels;
        for (int i = 0; i < field.options.size(); ++i) {
            labels << translated(field.labels.value(i, field.options.at(i)));
        }
        fields << QVariantMap{{u"key"_s, field.key}, {u"label"_s, translated(field.label)}, {u"type"_s, field.type}, {u"options"_s, field.options},
                              {u"labels"_s, labels}, {u"placeholder"_s, translated(field.placeholder)}, {u"compact"_s, field.compact},
                              {u"kind"_s, field.kind}, {u"filter"_s, field.type == u"set" ? manifest.setsUi(field.kind).filter : QString()}, {u"min"_s, field.min}, {u"max"_s, field.max}, {u"step"_s, field.step > 0 ? field.step : 1}};
    }
    QVariantList actions;
    for (const auto &action : card.actions) {
        actions << QVariantMap{{u"id"_s, action.id}, {u"label"_s, translated(action.label)}, {u"gate"_s, action.gate}};
    }
    return {{u"title"_s, translated(card.title)}, {u"icon"_s, manifest.icon()}, {u"fields"_s, fields}, {u"actions"_s, actions},
            {u"example"_s, manifest.preview(generator)}};
}

namespace {
QVariantMap mediaItem(const QString &name, const QJsonValue &value, bool over)
{
    const auto clip = value.toObject();
    const QString path = value.isObject() ? clip[u"path"_s].toString() : value.toString();
    QString label = QFileInfo(path).fileName();
    if (value.isObject()) {
        const double fps = pCore && pCore->getCurrentFps() > 0 ? pCore->getCurrentFps() : 25.0;
        const int frames = clip[u"out"_s].toInt() - clip[u"in"_s].toInt() + 1;
        label = i18n("%1, %2 s", label, QString::number(frames / fps, 'f', 1));
    }
    return {{u"name"_s, name}, {u"path"_s, path}, {u"label"_s, label}, {u"over"_s, over}};
}

QVariantMap mediaOptions(const PluginField &field, const QJsonObject &values)
{
    QVariantList items;
    QVariantList sources;
    const auto value = values.value(field.key);
    if (field.type == u"media") {
        if (value.isObject() || !value.toString().isEmpty()) {
            items << mediaItem({}, value, false);
        }
        sources << QVariantMap{{u"label"_s, translated(field.label)}, {u"accept"_s, field.accept}, {u"name"_s, QString()}};
    } else {
        const auto entries = value.toObject();
        for (const auto &kind : field.kinds) {
            const auto names = ChatGeneratorRules::kindNames(entries, kind);
            const int limit = ChatGeneratorRules::allowed(kind, values);
            for (int i = 0; i < names.size(); ++i) {
                items << mediaItem(names.at(i), entries.value(names.at(i)), i >= limit);
            }
            // References such as @image3 stay valid when @image2 is removed.
            if (names.size() < limit) {
                for (int i = 1; i <= kind.max; ++i) {
                    const QString name = kind.key + QString::number(i);
                    if (!entries.contains(name)) {
                        sources << QVariantMap{{u"label"_s, translated(kind.label)}, {u"accept"_s, kind.accept}, {u"name"_s, name}};
                        break;
                    }
                }
            }
        }
    }
    return {{u"items"_s, items}, {u"sources"_s, sources}};
}
}

QVariantMap ChatPanelData::evaluate(const QJsonObject &payload, const QJsonObject &answer) const
{
    const auto manifest = PluginManager::instance().plugin(payload[u"plugin"_s].toString());
    const auto generator = manifest.generator(payload[u"generator"_s].toString());
    return evaluateGenerator(generator, payload[u"values"_s].toObject(), answer);
}

QVariantMap ChatPanelData::evaluateGenerator(const PluginGenerator &generator, const QJsonObject &input, const QJsonObject &answer)
{
    const auto values = generator.withDefaults(input);
    const bool pending = answer[u"pending"_s].toBool();
    const bool current = !pending && answer.contains(u"asked"_s) && generator.withDefaults(answer[u"asked"_s].toObject()) == values;
    const auto gate = ChatGeneratorRules::gate(generator, values, answer);
    QVariantMap visible;
    QVariantMap media;
    QString summary;
    bool firstText = true;
    for (const auto &field : generator.fields) {
        visible.insert(field.key, field.showIfKey.isEmpty() || values.value(field.showIfKey).toVariant().toString() == field.showIfValue);
        if (field.type == u"media" || field.type == u"media_list") {
            media.insert(field.key, mediaOptions(field, values));
        } else if (firstText && field.type == u"text") {
            firstText = false;
            summary = values.value(field.key).toString().section(u'\n', 0, 0).trimmed();
            if (summary.size() > 70) {
                summary = summary.left(70).trimmed() + u'…';
            }
        }
    }
    const auto message = current ? answer[u"message"_s].toString() : QString();
    return {{u"values"_s, values.toVariantMap()}, {u"visible"_s, visible}, {u"media"_s, media}, {u"summary"_s, summary},
            {u"confirmLabel"_s, current ? answer.value(u"confirm_label"_s).toString() : QString()},
            {u"pending"_s, pending}, {u"gate"_s, gate}, {u"message"_s, message.isEmpty() ? QString() : PluginEffects::linkify(message)},
            {u"missing"_s, ChatGeneratorRules::missing(generator, values)}};
}
