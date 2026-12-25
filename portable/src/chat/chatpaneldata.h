// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QAction>
#include <QJsonObject>
#include <QObject>
#include <QQuickTextDocument>
#include <QUrl>
#include <QVariantList>

class ChatHistoryStore;
struct PluginGenerator;

// The dock owns session lifetime, backend requests and permission checks.
// The view shares the existing history and project document stores.
class ChatPanelData : public QObject
{
    Q_OBJECT
public:
    explicit ChatPanelData(ChatHistoryStore &history, QObject *parent = nullptr);

    Q_INVOKABLE void formatReply(QQuickTextDocument *target, const QString &source) const;
    Q_INVOKABLE void copyReply(QQuickTextDocument *target) const;
    Q_INVOKABLE QVariantList sessions() const;
    Q_INVOKABLE QStringList importDocuments(bool loops, const QList<QUrl> &files);
    Q_INVOKABLE void deleteSession(const QString &id);
    Q_INVOKABLE QVariantList motionSkills() const;
    Q_INVOKABLE QVariantList documents(bool loops) const;
    Q_INVOKABLE QString readDocument(bool loops, const QString &name) const;
    Q_INVOKABLE bool saveDocument(bool loops, const QString &original, const QString &name, const QString &text);
    Q_INVOKABLE bool deleteDocument(bool loops, const QString &name);
    Q_INVOKABLE void selectDocument(bool loops, const QString &name, bool checked);
    Q_INVOKABLE QVariantList models() const;
    Q_INVOKABLE QVariantList suggestions(const QString &query) const;
    Q_INVOKABLE void triggerSuggestion(QAction *action);
    Q_INVOKABLE QVariantMap attachment(const QString &path) const;
    Q_INVOKABLE QVariantList voices(const QString &plugin, const QString &kind) const;
    Q_INVOKABLE QVariantMap form(const QString &plugin, const QString &generator) const;
    Q_INVOKABLE QVariantMap evaluate(const QJsonObject &payload, const QJsonObject &answer) const;

    static QVariantMap evaluateGenerator(const PluginGenerator &generator, const QJsonObject &values, const QJsonObject &answer);

Q_SIGNALS:
    void documentsChanged();
    void sessionsChanged();
    void voicesChanged();

private:
    ChatHistoryStore &m_history;
};
