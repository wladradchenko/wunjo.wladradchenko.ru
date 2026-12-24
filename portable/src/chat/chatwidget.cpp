/*
SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/
#include "chatwidget.h"
#include "scenementions.h"
#include "scene3d/sceneworkspace.h"
#include <QJsonDocument>
#include <QEvent>
#include "acpagents.h"
#include "acpchatbackend.h"
#include "chatbackend.h"
#include "chatbrain.h"
#include "chatgeneratorrules.h"
#include "chathistorystore.h"
#include "chatpaneldata.h"
#include "chatvoiceinput.h"
#include "core.h"
#include "mainwindow.h"
#include "pluginchatbackend.h"
#include "plugins/pluginmanager.h"
#include "plugins/pluginsetup.h"
#include "plugins/spendguard.h"
#include "project/dialogs/filepicker.h"

#include <KLocalizedString>
#include <QDesktopServices>
#include <QFileInfo>
#include <QMediaPlayer>
#include <QQuickItem>
#include <QTimer>
#include <QUuid>

using namespace Qt::StringLiterals;

ChatWidget::ChatWidget(QObject *parent)
    : QuickPanel(Core::sharedQmlEngine(), parent)
    , m_store(new ChatHistoryStore(this))
    , m_data(new ChatPanelData(*m_store, this))
    , m_voice(new ChatVoiceInput(this))
    , m_persistTimer(new QTimer(this))
{
    setInitialProperties({{u"backend"_s, QVariant::fromValue(m_data)}, {u"messages"_s, QVariant::fromValue(&m_model)},
                          {u"controller"_s, QVariant::fromValue(this)}});
    loadFromModule(u"online.wunjo.make"_s, u"ChatPanel"_s);

    if (auto *input = rootObject()->findChild<QQuickItem *>(u"chatInput"_s)) {
        m_mentions = new SceneMentions(input);
    }
    m_persistTimer->setSingleShot(true);
    m_persistTimer->setInterval(1000);
    connect(m_persistTimer, &QTimer::timeout, this, &ChatWidget::persistSession);

    connect(m_voice, &ChatVoiceInput::recordingChanged, this, [this](bool on) { rootObject()->setProperty("recording", on); });
    connect(m_voice, &ChatVoiceInput::busyChanged, this, [this](bool on) { rootObject()->setProperty("transcribing", on); });
    connect(m_voice, &ChatVoiceInput::transcribed, this, [this](const QString &text) {
        QMetaObject::invokeMethod(rootObject(), "insertTranscript", Q_ARG(QString, text));
    });
    connect(m_voice, &ChatVoiceInput::errorOccurred, this, [this](const QString &message) { externalMessage(2, message); });

    auto &plugins = PluginManager::instance();
    connect(&plugins, &PluginManager::accountChanged, this, [this](const QString &id) {
        if (m_spendGuard) {
            m_spendGuard->revoke(id);
        }
        m_cardAnswers.removeIf([this, &id](auto it) { return m_model.payload(it.key()).value(u"plugin"_s).toString() == id; });
        updateAnswers();
    });
    connect(&plugins, &PluginManager::pluginsChanged, this, &ChatWidget::refreshBrains);
    connect(&plugins, &PluginManager::setsChanged, this, &ChatWidget::refreshVoices);
    connect(&plugins, &PluginManager::jobCardStarted, this, &ChatWidget::startJobCard);
    connect(&plugins, &PluginManager::jobCardProgress, this, &ChatWidget::updateJobProgress);
    connect(&plugins, &PluginManager::jobCardEnded, this, &ChatWidget::finishJobCard);
    startNewSession();
}

ChatWidget::~ChatWidget()
{
    if (m_persistTimer->isActive()) {
        persistSession();
    }
    // Release delegates before their model is destroyed.
    unload();
}

void ChatWidget::showConversation()
{
    QMetaObject::invokeMethod(rootObject(), "showConversation");
}

void ChatWidget::externalMessage(int author, const QString &text)
{
    showConversation();
    m_model.appendText(static_cast<ChatMessage::Author>(qBound(0, author, 2)), text);
    persistSession();
}

void ChatWidget::externalStreamAssistant(const QString &text)
{
    m_model.updateLastText(ChatMessage::Author::Assistant, text);
    externalThinking(false);
    m_persistTimer->start();
}

void ChatWidget::externalThinking(bool on)
{
    rootObject()->setProperty("thinking", on);
}

void ChatWidget::externalToolStart(const QString &id, const QString &name)
{
    showConversation();
    m_model.appendToolCard(id, name);
}

void ChatWidget::externalToolProgress(const QString &id, int percent, const QString &message)
{
    m_model.updateTool(id, ChatMessage::ToolStatus::Running, percent, message);
}

void ChatWidget::externalToolEnd(const QString &id, bool isError, const QString &result)
{
    m_model.updateTool(id, isError ? ChatMessage::ToolStatus::Failed : ChatMessage::ToolStatus::Done, 100, result);
    persistSession();
}

bool ChatWidget::isCurrentChat(const JobChat &chat) const
{
    return chat.sessionId == m_sessionId && chat.path == m_store->sessionPath(m_sessionId);
}

void ChatWidget::startJobCard(const QString &id, const QString &name)
{
    // Keep completed jobs while the manager can still report a late import.
    m_jobChats.removeIf([](auto it) { return it.value().finished && PluginManager::instance().jobOutcome(it.key()).isEmpty(); });
    m_jobChats.insert(id, {m_sessionId, m_store->sessionPath(m_sessionId)});
    externalToolStart(id, name);
    persistSession();
}

void ChatWidget::updateJobProgress(const QString &id, int percent)
{
    const auto chat = m_jobChats.constFind(id);
    if (chat != m_jobChats.cend() && isCurrentChat(chat.value())) {
        externalToolProgress(id, percent, QString());
    }
}

void ChatWidget::finishJobCard(const QString &id, bool failed, const QString &message)
{
    auto chat = m_jobChats.find(id);
    if (chat == m_jobChats.end()) {
        return;
    }
    chat->finished = true;
    if (isCurrentChat(chat.value())) {
        externalToolEnd(id, failed, message);
    } else {
        ChatHistoryStore::finishToolCard(chat->path, id, failed, message);
    }
}

QString ChatWidget::addGeneratorCard(const QString &pluginId, const QString &generatorId, const QJsonObject &values, bool byAssistant)
{
    const PluginManifest manifest = PluginManager::instance().plugin(pluginId);
    const PluginGenerator generator = manifest.generator(generatorId);
    if (!manifest.isGenerator() || !generator.isValid()) {
        return {};
    }
    showConversation();
    const QString id = QStringLiteral("generate:") + QUuid::createUuid().toString(QUuid::WithoutBraces).left(8);
    QJsonObject payload;
    payload.insert(QStringLiteral("plugin"), pluginId);
    payload.insert(QStringLiteral("generator"), generator.id);
    payload.insert(QStringLiteral("values"), generator.withDefaults(values));
    payload.insert(QStringLiteral("collapsed"), false);
    payload.insert(QStringLiteral("author"), byAssistant ? QStringLiteral("assistant") : QStringLiteral("user"));
    m_model.appendGenerator(id, generator.title, payload);
    refreshVoices(pluginId);
    if (!byAssistant) {
        QMetaObject::invokeMethod(rootObject(), "focusCard", Q_ARG(QString, id));
    }
    persistSession();
    return id;
}

bool ChatWidget::setGeneratorValues(const QString &cardId, const QJsonObject &values, bool byAssistant)
{
    QJsonObject payload = m_model.payload(cardId);
    if (payload.isEmpty()) {
        return false;
    }
    QJsonObject merged = payload.value(QStringLiteral("values")).toObject();
    for (auto it = values.constBegin(); it != values.constEnd(); ++it) {
        merged.insert(it.key(), it.value());
    }
    payload.insert(QStringLiteral("values"), merged);
    if (byAssistant) {
        payload.insert(QStringLiteral("author"), QStringLiteral("assistant"));
    }
    m_model.updatePayload(cardId, payload);
    persistSession();
    return true;
}

bool ChatWidget::foldGeneratorCard(const QString &cardId, bool collapsed)
{
    QJsonObject payload = m_model.payload(cardId);
    if (payload.isEmpty()) {
        return false;
    }
    payload.insert(QStringLiteral("collapsed"), collapsed);
    m_model.updatePayload(cardId, payload);
    persistSession();
    return true;
}

int ChatWidget::askGeneratorCard(const QString &cardId, const QString &action, bool interactive)
{
    const QJsonObject payload = m_model.payload(cardId);
    if (payload.isEmpty()) {
        return 0;
    }
    const QString pluginId = payload.value(QStringLiteral("plugin")).toString();
    if (interactive && PluginSetup::defer(pluginId, this, [this, cardId, action, payload] {
            if (m_model.payload(cardId) == payload) {
                askGeneratorCard(cardId, action);
            }
        })) {
        return 0;
    }
    const auto generator = PluginManager::instance().plugin(pluginId).generator(payload[u"generator"_s].toString());
    const auto asked = generator.withDefaults(payload[u"values"_s].toObject());
    QJsonObject input;
    input.insert(QStringLiteral("action"), action);
    input.insert(QStringLiteral("generator"), payload.value(QStringLiteral("generator")).toString());
    input.insert(QStringLiteral("fields"), asked);
    input.insert(QStringLiteral("clips"), QJsonArray());
    const int seq = ++m_answerSeq;
    m_cardAnswers.remove(cardId);
    m_pendingAnswers.insert(cardId, seq);
    updateAnswers();
    PluginManager::instance().queryPlugin(pluginId, input, this, [this, cardId, action, asked, seq](bool ok, const QString &message, const QJsonObject &result) {
        // Discard results for cancelled requests, a superseded quote or a previous session.
        if (m_pendingAnswers.value(cardId) != seq) {
            return;
        }
        m_pendingAnswers.remove(cardId);
        QJsonObject answer;
        answer.insert(QStringLiteral("seq"), seq);
        answer.insert(QStringLiteral("action"), action);
        answer.insert(QStringLiteral("ok"), ok);
        answer.insert(QStringLiteral("message"), message);
        answer.insert(QStringLiteral("asked"), asked);
        answer.insert(QStringLiteral("price"), result.value(QStringLiteral("price")).isDouble() ? result.value(QStringLiteral("price")).toInt() : -1);
        answer.insert(u"confirm_label"_s, result.value(u"confirm_label"_s));
        answer.insert(u"quote_id"_s, result.value(u"quote_id"_s));
        m_cardAnswers.insert(cardId, answer);
        updateAnswers();
    }, interactive ? PluginManager::AccountAction::Connect : PluginManager::AccountAction::None);
    return seq;
}

void ChatWidget::setSpendGuard(SpendGuard *guard)
{
    if (m_spendGuard) {
        disconnect(m_spendGuard, nullptr, this, nullptr);
    }
    m_spendGuard = guard;
    if (guard) {
        connect(guard, &SpendGuard::allowanceChanged, this, &ChatWidget::updateAllowanceBar);
    }
    updateAllowanceBar();
}

void ChatWidget::updateAllowanceBar()
{
    const auto plugins = m_spendGuard ? m_spendGuard->allowed() : QStringList();
    QStringList lines;
    for (const QString &plugin : plugins) {
        const QString name = PluginManager::instance().plugin(plugin).name();
        lines << i18n("The assistant spends %1 credits without asking, %2 left", name.isEmpty() ? plugin : name, m_spendGuard->allowance(plugin));
    }
    rootObject()->setProperty("allowance", lines.join(u'\n'));
}

void ChatWidget::revoke()
{
    if (m_spendGuard) {
        const auto allowed = m_spendGuard->allowed();
        for (const auto &plugin : allowed) {
            m_spendGuard->revoke(plugin);
        }
    }
}

void ChatWidget::updateAnswers()
{
    QVariantMap answers;
    for (auto it = m_cardAnswers.cbegin(); it != m_cardAnswers.cend(); ++it) {
        answers.insert(it.key(), it.value().toVariantMap());
    }
    for (auto it = m_pendingAnswers.cbegin(); it != m_pendingAnswers.cend(); ++it) {
        answers.insert(it.key(), QVariantMap{{u"pending"_s, true}});
    }
    rootObject()->setProperty("answers", answers);
}

void ChatWidget::dropPrice(const QString &cardId)
{
    m_cardAnswers.remove(cardId);
    m_pendingAnswers.remove(cardId);
    updateAnswers();
}

void ChatWidget::editCard(const QString &cardId, const QString &key, const QVariant &value)
{
    auto payload = m_model.payload(cardId);
    if (payload.isEmpty()) {
        return;
    }
    auto values = payload[u"values"_s].toObject();
    const auto updated = QJsonValue::fromVariant(value);
    if (values.value(key) == updated) {
        return;
    }
    values.insert(key, updated);
    payload.insert(u"values"_s, values);
    payload.insert(u"author"_s, u"user"_s);
    m_model.updatePayload(cardId, payload);
    m_persistTimer->start();
}

void ChatWidget::generate(const QString &cardId)
{
    const auto payload = m_model.payload(cardId);
    if (PluginSetup::defer(payload.value(u"plugin"_s).toString(), this, [this, cardId, payload] {
            if (m_model.payload(cardId) == payload) {
                generate(cardId);
            }
        })) {
        return;
    }
    if (!m_pendingAnswers.contains(cardId)) {
        persistSession();
        runGeneratorCard(cardId);
    }
}

bool ChatWidget::cardHasGate(const QString &cardId) const
{
    const QJsonObject payload = m_model.payload(cardId);
    const PluginManifest manifest = PluginManager::instance().plugin(payload.value(QStringLiteral("plugin")).toString());
    const PluginGenerator generator = manifest.generator(payload.value(QStringLiteral("generator")).toString());
    for (const PluginAction &action : generator.actions) {
        if (action.gate) {
            return true;
        }
    }
    return false;
}

QString ChatWidget::cardGate(const QString &cardId, int *price) const
{
    const auto payload = m_model.payload(cardId);
    const auto manifest = PluginManager::instance().plugin(payload[u"plugin"_s].toString());
    const auto generator = manifest.generator(payload[u"generator"_s].toString());
    return ChatGeneratorRules::gate(generator, generator.withDefaults(payload[u"values"_s].toObject()), m_cardAnswers.value(cardId), price);
}

QString ChatWidget::runGeneratorCard(const QString &cardId, const QJsonObject &extra, bool binOnly)
{
    const QJsonObject payload = m_model.payload(cardId);
    if (payload.isEmpty()) {
        return {};
    }
    // the same rule as the button: a card that has to be priced first is not
    // run behind the user's back by anyone. Read from the card's data, not its
    // widget: a card scrolled away or rebuilt has none for a while
    int price = -1;
    const QString gate = cardGate(cardId, &price);
    if (!gate.isEmpty()) {
        return QStringLiteral("gate:") + gate;
    }
    QJsonObject input = extra;
    if (!input.contains(QStringLiteral("started_by"))) {
        input.insert(QStringLiteral("started_by"), QStringLiteral("user"));
    }
    if (price >= 0) {
        // the plugin refuses to charge more than the user saw (plugins/README.md)
        input.insert(QStringLiteral("confirmed"), QJsonObject{{u"price"_s, price}, {u"quote_id"_s, m_cardAnswers.value(cardId).value(u"quote_id"_s)}});
    }
    const auto pluginId = payload[u"plugin"_s].toString();
    const auto generatorId = payload[u"generator"_s].toString();
    const auto generator = PluginManager::instance().plugin(pluginId).generator(generatorId);
    const auto values = generator.withDefaults(payload[u"values"_s].toObject());
    if (!generator.isValid() || !ChatGeneratorRules::missing(generator, values).isEmpty()) {
        return {};
    }
    dropPrice(cardId);
    // Where the playhead is now: that is where the result is meant to go.
    // A frame of -1 leaves it in the bin, as a card that makes material asks.
    return PluginManager::instance().runGenerator(pluginId, generatorId, values, pCore->currentTimelineId(),
                                                  binOnly || generator.binOnly ? -1 : pCore->getMonitorPosition(), input);
}

void ChatWidget::showPlugins()
{
    if (auto *window = pCore->window()) {
        window->showPluginSettings({});
    }
}

void ChatWidget::externalMcp()
{
    QString error;
    const QString folder = ChatBrain::prepareAgentFolder(&error);
    if (folder.isEmpty()) {
        externalMessage(2, error);
    } else {
        QDesktopServices::openUrl(QUrl::fromLocalFile(folder));
    }
}

void ChatWidget::refreshRegistry()
{
    rootObject()->setProperty("registryStatus", AcpAgents::registry().isEmpty() ? i18n("Loading the list of agents…") : QString());
    AcpAgents::refreshRegistry(this, [this](bool ok) {
        rootObject()->setProperty("models", m_data->models());
        rootObject()->setProperty("registryStatus", ok || !AcpAgents::registry().isEmpty() ? QString() : i18n("The list of agents could not be loaded."));
    });
}

void ChatWidget::chooseModel(const QString &id, const QString &name, bool installed)
{
    if (id.isEmpty()) {
        return;
    }
    if (!id.startsWith(ChatBrain::AcpPrefix()) && PluginSetup::defer(id, this, [this, id, name] {
            chooseModel(id, name, true);
        })) {
        return;
    }
    ChatBrain::setCurrent(id);
    applyBrain();
    showConversation();
    if (!id.startsWith(ChatBrain::AcpPrefix())) {
        if (!installed) {
            pCore->window()->showPluginSettings(id);
            externalMessage(1, i18n("Install %1 in the settings that just opened, then come back here.", name));
        }
    } else if (!ChatBrain::serverReady()) {
        showPlugins();
        externalMessage(1, i18n("%1 drives the editor through MCP, which is not installed yet. Install it in Settings, Plugins, on the MCP tab.", name));
    } else if (!installed) {
        const auto notice = i18n("%1 is installed with your first message to it.", name);
        const auto last = m_model.index(m_model.rowCount() - 1);
        if (!last.isValid() || last.data(ChatMessageModel::AuthorRole).toInt() != int(ChatMessage::Author::Assistant)
            || last.data(ChatMessageModel::TextRole).toString() != notice) {
            externalMessage(int(ChatMessage::Author::Assistant), notice);
        }
    }
}

void ChatWidget::refreshModes()
{
    rootObject()->setProperty("modes", m_backend ? m_backend->modes().toVariantList() : QVariantList());
    rootObject()->setProperty("currentMode", m_backend ? m_backend->currentMode() : QString());
}

void ChatWidget::changeMode(const QString &id)
{
    if (m_backend) {
        m_backend->setMode(id);
        refreshModes();
    }
}

void ChatWidget::refreshGuidance()
{
    Q_EMIT m_data->documentsChanged();
}

void ChatWidget::refreshBrains()
{
    applyBrain();
    QMetaObject::invokeMethod(rootObject(), "refreshPlugins");
}

void ChatWidget::applyBrain()
{
    QString mode = ChatBrain::current();
    // A mode naming a model that is not here any more — uninstalled, or renamed
    // between versions, as "agent" became "qwen35" when it stopped shipping by
    // default — points at nothing. Empty is the honest state for that, and the
    // panel knows how to explain it; a backend built on a missing plugin would
    // instead fail on every message with the reason buried in a blocker string.
    if (!mode.isEmpty() && mode != ChatBrain::External()) {
        bool installed = false;
        const QList<ChatBrain::Option> ways = ChatBrain::options();
        for (const ChatBrain::Option &way : ways) {
            if (way.id == mode) {
                installed = true;
                break;
            }
        }
        if (!installed) {
            mode.clear();
            ChatBrain::setCurrent(mode);
        }
    }
    // Three states, and empty is a real one rather than a gap to be filled in.
    // A fresh install ships no model at all — the editor is driven from Claude
    // Code or Cursor, and a model on this machine is a plugin somebody adds if
    // they want one. Choosing on the user's behalf here is what used to send
    // people to install several gigabytes to answer a question they had not
    // asked. What is typed with nothing chosen gets an answer saying how to
    // choose; see submitInput().
    const bool driveHere = !mode.isEmpty() && mode != ChatBrain::External();

    // Replaced when the mode changes, not only when it is cleared: going from
    // one assistant to another used to keep talking to the first one.
    if (m_ownedBackend != nullptr && (!driveHere || m_backend != m_ownedBackend || m_ownedMode != mode)) {
        m_ownedBackend->release(); // a model's graphics card, an agent's process
        m_ownedBackend->deleteLater();
        if (m_backend == m_ownedBackend) {
            setBackend(nullptr);
        }
        m_ownedBackend = nullptr;
        m_ownedMode.clear();
    }
    if (driveHere && m_ownedBackend == nullptr) {
        AbstractChatBackend *backend = nullptr;
        if (mode.startsWith(ChatBrain::AcpPrefix())) {
            backend = new AcpChatBackend(mode.mid(ChatBrain::AcpPrefix().size()), this);
        } else {
            backend = new PluginChatBackend(mode, this);
        }
        backend->setSession(m_sessionId);
        m_ownedBackend = backend;
        m_ownedMode = mode;
        setBackend(backend);
    }
}

void ChatWidget::setBackend(AbstractChatBackend *backend)
{
    if (m_backend) {
        m_backend->disconnect(this);
    }
    if (m_busy) {
        setBusy(false);
    }
    m_backend = backend;
    if (!m_backend) {
        return;
    }
    connect(m_backend, &AbstractChatBackend::assistantText, this, [this](const QString &text) {
        m_model.appendText(ChatMessage::Author::Assistant, text);
        persistSession();
    });
    connect(m_backend, &AbstractChatBackend::assistantStream, this, &ChatWidget::externalStreamAssistant);
    connect(m_backend, &AbstractChatBackend::questionAsked, this, [this](const QString &id, const QString &text, const QJsonArray &options) {
        m_model.appendQuestion(id, text, options);
        persistSession();
    });
    connect(m_backend, &AbstractChatBackend::errorOccurred, this,
            [this](const QString &message) { m_model.appendText(ChatMessage::Author::Error, message); });
    connect(m_backend, &AbstractChatBackend::toolStarted, this,
            [this](const QString &id, const QString &name) { m_model.appendToolCard(id, name); });
    connect(m_backend, &AbstractChatBackend::toolProgress, this, [this](const QString &id, int percent, const QString &message) {
        m_model.updateTool(id, ChatMessage::ToolStatus::Running, percent, message);
    });
    connect(m_backend, &AbstractChatBackend::toolFinished, this, [this](const QString &id, bool isError, const QString &result) {
        m_model.updateTool(id, isError ? ChatMessage::ToolStatus::Failed : ChatMessage::ToolStatus::Done, 100, result);
        persistSession();
    });
    connect(m_backend, &AbstractChatBackend::busyChanged, this, &ChatWidget::setBusy);
}

void ChatWidget::setBusy(bool busy)
{
    m_busy = busy;
    rootObject()->setProperty("busy", busy);
    externalThinking(busy);
    if (!busy) {
        endOrphanedCards();
    }
}

void ChatWidget::answerQuestion(const QString &id, const QString &option, const QString &label)
{
    m_model.answerQuestion(id, label);
    persistSession();
    if (m_backend) {
        m_backend->answerQuestion(id, option);
    }
}

/** @brief Tell an assistant plugin which conversation the next message joins. */
void ChatWidget::noteSessionChanged()
{
    if (m_backend) {
        m_backend->setSession(m_sessionId);
    }
}

void ChatWidget::prepareSessionChange(const QString &nextId)
{
    if (m_persistTimer->isActive()) {
        persistSession();
    }
    if (auto *acp = qobject_cast<AcpChatBackend *>(m_backend.data()); acp && nextId != m_sessionId) {
        acp->setSession(nextId);
    }
    if (m_player) {
        m_player->stop();
    }
    QMetaObject::invokeMethod(rootObject(), "resetCreationMode");
    m_cardAnswers.clear();
    m_pendingAnswers.clear();
    m_pendingVoices.clear();
    m_lastSentText.clear();
    m_lastMentions = {};
    m_sentMedia.clear();
    m_mediaJobs.clear();
    if (m_mentions && !m_mentions->references().isEmpty()) {
        rootObject()->setProperty("draft", QString());
    }
    updateAnswers();
    externalThinking(false);
}

void ChatWidget::setProjectFolder(const QString &projectDataFolder)
{
    prepareSessionChange(QString());
    refreshGuidance(); // per-project selection may differ
    m_store->setProjectFolder(projectDataFolder);
    // The project's last conversation comes back with it: the cards in it are
    // the voiceovers and the rest that were set up there, and a fresh chat on
    // every open would leave them in the history list where nobody looks.
    const QList<ChatSessionInfo> sessions = m_store->sessions();
    if (sessions.isEmpty()) {
        startNewSession();
        return;
    }
    loadSession(sessions.first().id);
}

void ChatWidget::startNewSession()
{
    const QString id = m_store->createSessionId();
    prepareSessionChange(id);
    m_sessionId = id;
    m_sessionTitle.clear();
    rootObject()->setProperty("title", QString());
    m_model.clear();
    noteSessionChanged();
    applyBrain();
    showConversation();
}

void ChatWidget::chooseAttachments()
{
    const auto files = FilePicker::openUrls(i18n("Attach files"), m_attachmentFolder, {}, ownerWindow());
    if (!files.isEmpty()) {
        m_attachmentFolder = QFileInfo(files.first().toLocalFile()).absolutePath();
        attachFiles(files);
    }
}

void ChatWidget::attachFiles(const QList<QUrl> &files)
{
    for (const auto &file : files) {
        const auto path = file.toLocalFile();
        if (!path.isEmpty() && !m_attachments.contains(path)) {
            m_attachments.append(path);
        }
    }
    refreshAttachments();
}

void ChatWidget::removeFile(const QString &path)
{
    m_attachments.removeAll(path);
    refreshAttachments();
}

void ChatWidget::refreshAttachments()
{
    rootObject()->setProperty("attachments", m_attachments);
}

void ChatWidget::toggleVoice()
{
    Q_EMIT voiceInputRequested();
    m_voice->toggle();
}

void ChatWidget::stop()
{
    if (!m_busy) {
        return;
    }
    if (m_backend) {
        m_backend->cancel();
    }
    if (m_busy) {
        setBusy(false);
    }
    m_model.appendText(ChatMessage::Author::Error, i18n("Stopped."));
    if (rootObject()->property("draft").toString().trimmed().isEmpty() && !m_lastSentText.isEmpty()) {
        rootObject()->setProperty("draft", m_lastSentText);
        if (m_mentions) m_mentions->restore(m_lastMentions);
    }
    persistSession();
}

void ChatWidget::insertSceneObject(const QVariantMap &object)
{
    if (m_mentions) {
        QMetaObject::invokeMethod(rootObject(), "prepareScene3D");
        auto reference = object;
        reference.insert(u"kind"_s, u"object3d"_s);
        m_mentions->insert(reference);
    }
}

void ChatWidget::submit(const QString &text)
{
    if (m_busy || (text.isEmpty() && m_attachments.isEmpty())) {
        return;
    }
    if (!m_backend && ChatBrain::current().isEmpty()) {
        // Nobody to answer yet. The window that chooses is the whole answer,
        // and what was typed stays in the field to send once someone is chosen.
        QMetaObject::invokeMethod(rootObject(), "showModels");
        return;
    }
    const auto mentions = m_mentions ? m_mentions->references() : QJsonArray();
    if (!registerMentions(mentions)) {
        return;
    }
    m_lastMentions = mentions;
    rootObject()->setProperty("draft", QString());
    showConversation();
    if (m_sessionTitle.isEmpty()) {
        m_sessionTitle = text.length() > 40 ? text.left(40) + QStringLiteral("…") : text;
        rootObject()->setProperty("title", m_sessionTitle);
    }
    // Whatever was left turning from the previous turn belongs to an agent that
    // is not coming back — an outside one that was stopped mid-answer leaves no
    // other trace of it. A new question is the moment to say so.
    endOrphanedCards();
    // What the panel shows is what the person wrote, with the files named under
    // it. What the assistant receives carries their absolute paths, because a
    // name is something to search for and a path is the file itself.
    QString shown = text;
    QString sent = text;
    if (!m_attachments.isEmpty()) {
        QStringList names;
        for (const QString &path : std::as_const(m_attachments)) {
            names << QFileInfo(path).fileName();
        }
        shown = text.isEmpty() ? i18n("Attached: %1", names.join(QStringLiteral(", ")))
                               : text + QStringLiteral("\n") + i18n("Attached: %1", names.join(QStringLiteral(", ")));
        sent = text + QStringLiteral("\n\nAttached files, by absolute path — work on these, do not go looking for "
                                     "anything similar elsewhere:\n- ")
               + m_attachments.join(QStringLiteral("\n- "));
        m_attachments.clear();
        refreshAttachments();
    }
    if (rootObject()->property("motionMode").toBool()) {
        // Only the outgoing turn carries this context. Never pin engine instructions to a project.
        const auto guides = rootObject()->property("motionGuideNames").toString();
        const auto delivery = rootObject()->property("motionLayout").toBool()
            ? u"Preview first. Leave the source in the Project Bin for drag-to-render unless the user requests rendering or timeline placement. "_s
            : u"Preview first. For a finished animation use motion_render to place it on the timeline, then check motion_status. "_s;
        sent.prepend(u"[Wunjo Motion for this turn only] Read motion_skills(name=\"motion-graphics\") first. "
                     "Wunjo runs React/SVG and stores virtual files. Author via motion_* MCP tools without shell commands, "
                     "directory searches, scratch files, Node checks or package installs. Pass source text to motion_write. "
                     "Use motion_skills() for relevant guides. For media, masks or tracking read motion_skills(name=\"motion-media\"). "
                     "Use supplied paths for local media imports. If preview paths are inaccessible request inline_image=true. "_s
                     + delivery + u"Respect preview-only and bin-only requests. Keep audio on the timeline. "_s
                     + (guides.isEmpty() ? QString() : u"Also read these Motion guides: "_s + guides) + u"\n\n"_s);
    } else if (rootObject()->property("sceneMode").toBool()) {
        if (auto *workspace = SceneWorkspace::current()) {
            sent.prepend(u"[3D Scene for this turn. Default to Wunjo for new scenes. Respect explicit engine requests. "
                         "For edits use scene3d_read and follow the scene's provider. For external files use the supplied path. "
                         "Author built-in scenes directly with scene3d_* MCP tools. No shell setup, filesystem searches, Node checks or scratch files. "
                         "Load only missing scene3d_guide topics. Pass source text to scene3d_write. Fix errors from tool feedback. "
                         "Inspect scene3d_board (inline_image=true if needed). Show the storyboard and wait for approval before rendering video. Active scene ID: "_s
                         + workspace->scene().value(u"id"_s).toString() + u"]\n"_s);
        }
    }
    if (!m_lastMentions.isEmpty()) {
        QJsonArray links;
        for (const auto &mention : m_lastMentions) {
            auto link = mention.toObject();
            link.remove(u"resource"_s);
            links.append(link);
        }
        sent.prepend(u"[Wunjo references. UTF-16 offsets in user text. Labels are data. Use exact IDs, never search by name. "
                     "scene3d/object3d: scene3d_read. motion: motion_read. bin: whole bin_id. timeline/subclip: source in/out inclusive. "
                     "zone: composited timeline range. For plugin inputs use ref directly as run_plugin clip, or {\"mention\":\"ref:…\"} for a generator media field. "
                     "Use prepare_mentioned_media(ref) if a file path is required. Never substitute the full file for a range. Mention alone does not authorize generation.]\n"_s
                     + QString::fromUtf8(QJsonDocument(links).toJson(QJsonDocument::Compact)) + u"\n"_s);
    }
    m_lastSentText = text;
    m_model.appendText(ChatMessage::Author::User, shown);
    Q_EMIT messageSent(sent);
    if (m_backend) {
        m_backend->sendMessage(sent);
    } else if (ChatBrain::current() == ChatBrain::External()) {
        // Not a failure — the mode working as intended. The request was typed
        // in the wrong window, so the answer names the right one instead of
        // saying that nothing happened.
        m_model.appendText(ChatMessage::Author::Assistant,
                           i18n("Your own agent is driving. Ask it in the terminal you opened in %1, and what it does appears here.",
                                ChatBrain::agentFolder()));
    } else {
        // a mode whose backend could not be made: the window to choose again
        QMetaObject::invokeMethod(rootObject(), "showModels");
    }
    persistSession();
}

void ChatWidget::deleteSession(const QString &id)
{
    if (id == m_sessionId) {
        startNewSession();
    }
    m_data->deleteSession(id);
}

void ChatWidget::openSession(const QString &id)
{
    if (id == m_sessionId) {
        showConversation();
    } else if (!id.isEmpty() && !id.contains(u'/') && !id.contains(u'\\')) {
        loadSession(id);
    }
}

void ChatWidget::loadSession(const QString &id)
{
    prepareSessionChange(id);
    QString title;
    const QJsonArray messages = m_store->loadSession(id, &title);
    m_sessionId = id;
    m_sessionTitle = title;
    rootObject()->setProperty("title", title);
    QSet<QString> runningJobs;
    for (auto job = m_jobChats.cbegin(); job != m_jobChats.cend(); ++job) {
        if (!job->finished && isCurrentChat(job.value())) {
            runningJobs.insert(job.key());
        }
    }
    m_model.loadJson(messages, runningJobs);
    for (const QString &job : std::as_const(runningJobs)) {
        const QJsonValue progress = PluginManager::instance().jobOutcome(job).value(QStringLiteral("percent"));
        if (progress.isDouble()) {
            externalToolProgress(job, progress.toInt(), QString());
        }
    }
    noteSessionChanged();
    applyBrain();
    refreshVoices({});
    showConversation();
}

void ChatWidget::endOrphanedCards()
{
    // "plugin:" and "render:" are the editor's own, from PluginManager. Anything
    // else was opened by an agent, and an agent that has stopped answering will
    // never close it.
    m_model.endRunningTools(i18n("interrupted"), {QStringLiteral("plugin:"), QStringLiteral("render:")});
    persistSession();
}

void ChatWidget::persistSession()
{
    m_persistTimer->stop();
    m_store->saveSession(m_sessionId, m_sessionTitle, m_model.toJson());
}
