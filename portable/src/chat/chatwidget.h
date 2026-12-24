/*
SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "chatmessagemodel.h"

#include <QHash>
#include <QJsonArray>
#include <QPointer>
#include "widgets/quickpanel.h"
#include <QUrl>

class AbstractChatBackend;
class ChatHistoryStore;
class ChatPanelData;
class SceneMentions;
class ChatVoiceInput;
class SpendGuard;
class QMediaPlayer;
class QTimer;

/** Dock host and controller for ChatPanel. All controls live in Qt Quick. */
class ChatWidget : public QuickPanel
{
    Q_OBJECT
public:
    explicit ChatWidget(QObject *parent = nullptr);
    ~ChatWidget() override;

    void insertSceneObject(const QVariantMap &object);
    Q_INVOKABLE void insertReferences(const QString &kind, const QStringList &ids);
    QJsonObject mentionMedia(const QString &id, const QString &jobId);

    /** @brief Attach an assistant backend (may be nullptr). Not owned. */
    void setBackend(AbstractChatBackend *backend);

    // External narration API (driven over the scripting socket by an agent such as Claude
    // Code): mirror the conversation and long-running work into the chat so the
    // user sees the request, the assistant's replies, a "thinking" state and
    // live tool/plugin/whisper progress. Pure main-thread model appends.
    /** @brief Append a bubble. @p author: 0=User, 1=Assistant, 2=Error. */
    void externalMessage(int author, const QString &text);
    /** @brief Update the last assistant bubble in place (streaming text). */
    void externalStreamAssistant(const QString &text);
    /** @brief Show/hide the "assistant is thinking" indicator. */
    void externalThinking(bool on);
    void externalToolStart(const QString &id, const QString &name);
    void externalToolProgress(const QString &id, int percent, const QString &message);
    void externalToolEnd(const QString &id, bool isError, const QString &result);

    // Generators: the form a generator plugin puts in the chat. The user and an
    // assistant fill the same card; a run is a job card of its own below it.
    /** @brief Add the form of @p pluginId with @p values filled in, unfolded and
     *  with the cursor in it. @return The card id, empty if it is no generator. */
    QString addGeneratorCard(const QString &pluginId, const QString &generatorId, const QJsonObject &values = {}, bool byAssistant = false);
    /** @brief Change fields of a card, as an assistant does. */
    bool setGeneratorValues(const QString &cardId, const QJsonObject &values, bool byAssistant = true);
    Q_INVOKABLE bool foldGeneratorCard(const QString &cardId, bool collapsed);
    /** @brief Press Generate on a card. @p extra goes into the job's input
     *  (who started it: "started_by", "confirmed_by"); the price the user
     *  agreed to is added here. @return The id of the run's own card, empty
     *  when there is no such card, or "gate:<action>" when Generate waits for
     *  that action to answer yes first. @p binOnly keeps the result off the
     *  timeline: a voice sample or a trial take is not part of the edit. */
    QString runGeneratorCard(const QString &cardId, const QJsonObject &extra = QJsonObject(), bool binOnly = false);
    /** @brief The price question a run of @p cardId still waits for, empty when
     *  the card can run. Decided from the card's data, so it holds whether the
     *  card is on screen or not. @p price gets the price the plugin named, -1
     *  for none. */
    QString cardGate(const QString &cardId, int *price = nullptr) const;
    /** @brief Whether a run of @p cardId is priced first (its card declares a gate). */
    bool cardHasGate(const QString &cardId) const;
    /** @brief The card's data: plugin, generator, values. */
    QJsonObject generatorCardPayload(const QString &cardId) const { return m_model.payload(cardId); }
    /** @brief Press an action button of a card (Price, Credits). The answer
     *  comes back on the card and through @ref generatorCardAnswer.
     *  @return A number that the answer will carry, 0 when there is no such card. */
    Q_INVOKABLE int askGeneratorCard(const QString &cardId, const QString &action, bool interactive = true);
    /** @brief The last answer an action of @p cardId gave: {seq, action, ok,
     *  message, price, asked}, empty while there is none. */
    QJsonObject generatorCardAnswer(const QString &cardId) const { return m_cardAnswers.value(cardId); }
    /** @brief Where the assistant's spending allowance lives, shown above the input. */
    void setSpendGuard(SpendGuard *guard);
    /** @brief Every card of the session: id, plugin, values, folded. */
    QJsonArray generatorCards() const { return m_model.generators(); }

public Q_SLOTS:
    /** @brief Called when a project (re)connects; points history at it. */
    void setProjectFolder(const QString &projectDataFolder);
    void startNewSession();
    /** @brief Re-read which ways of talking exist and whether the chosen one is
     *  set up (called after a plugin is installed or its environment built). */
    void refreshBrains();
    /** @brief Re-reads the skills/loops library and per-project selection
        (called after MCP-side edits so the UI mirrors them live). */
    void refreshGuidance();

    void submit(const QString &text);
    void stop();
    void toggleVoice();
    void chooseAttachments();
    void removeFile(const QString &path);
    void deleteSession(const QString &id);
    void openSession(const QString &id);
    void showPlugins();
    void externalMcp();
    void refreshRegistry();
    void chooseModel(const QString &id, const QString &name, bool installed);
    void refreshModes();
    void changeMode(const QString &id);
    void revoke();
    void answerQuestion(const QString &id, const QString &option, const QString &label);
    void editCard(const QString &cardId, const QString &key, const QVariant &value);
    void dropPrice(const QString &cardId);
    void generate(const QString &cardId);
    void chooseMedia(const QString &cardId, const QString &key, const QString &entry, const QString &source, const QUrl &file);
    void uploadVoice(const QString &cardId, const QString &key, const QUrl &file);
    void playVoice(const QString &path);
    void deleteVoice(const QString &plugin, const QString &file);

Q_SIGNALS:
    /** @brief Emitted for every user message (also passed to the backend). */
    void messageSent(const QString &text);
    /** @brief Mic button pressed; a Whisper-based voice input hooks in here. */
    void voiceInputRequested();

private:
    void showConversation();
    void applyBrain();
    void noteSessionChanged();
    void prepareSessionChange(const QString &nextId);
    void updateAllowanceBar();
    void setBusy(bool busy);
    void updateAnswers();
    void refreshVoices(const QString &plugin);
    void refreshAttachments();
    /** @brief End the cards an agent opened and never closed. The editor's own
     *  cards — the ones it opens for a plugin run — are left alone: they end
     *  when the work does, however long after the answer that is. */
    void endOrphanedCards();
    void persistSession();
    void loadSession(const QString &id);
    struct JobChat
    {
        QString sessionId;
        QString path;
        bool finished{false};
    };
    bool isCurrentChat(const JobChat &chat) const;
    void startJobCard(const QString &id, const QString &name);
    void updateJobProgress(const QString &id, int percent);
    void finishJobCard(const QString &id, bool failed, const QString &message);
    /** @brief Absolute paths waiting to go with the next message. Cleared as
     *  soon as it is sent: they belong to that request, not to the session. */
    void attachFiles(const QList<QUrl> &files);
    QStringList m_attachments;
    QString m_attachmentFolder;
    /** @brief True while the assistant is answering: the send button is a stop
     *  button then, and Enter stops instead of sending. */
    bool m_busy{false};
    /** @brief The last thing sent, so stopping can put it back in the field to
     *  be corrected rather than retyped. */
    QString m_lastSentText;
    SceneMentions *m_mentions{nullptr};
    QJsonArray m_lastMentions;
    QHash<QString, QJsonObject> m_sentMedia;
    QHash<QString, QJsonObject> m_mediaJobs;
    bool registerMentions(const QJsonArray &mentions);

    ChatMessageModel m_model;
    ChatHistoryStore *m_store;
    ChatPanelData *m_data;
    ChatVoiceInput *m_voice;
    QMediaPlayer *m_player{nullptr};
    QPointer<SpendGuard> m_spendGuard;
    QPointer<AbstractChatBackend> m_backend;
    AbstractChatBackend *m_ownedBackend{nullptr};
    QString m_ownedMode;
    QString m_sessionId;
    QString m_sessionTitle;
    QHash<QString, JobChat> m_jobChats;
    QHash<QString, QJsonObject> m_cardAnswers;
    QHash<QString, int> m_pendingAnswers;
    QHash<QString, QHash<QString, QString>> m_pendingVoices;
    int m_answerSeq{0};
    QTimer *m_persistTimer;
};
