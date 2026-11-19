/*
SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "chathistorystore.h"
#include "chatmessagemodel.h"

#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSaveFile>
#include <QUuid>

#include <algorithm>

namespace {
void writeSession(const QString &path, const QJsonObject &session)
{
    QSaveFile file(path);
    const QByteArray data = QJsonDocument(session).toJson(QJsonDocument::Compact);
    if (file.open(QIODevice::WriteOnly) && file.write(data) == data.size()) {
        file.commit();
    }
}
} // namespace

ChatHistoryStore::ChatHistoryStore(QObject *parent)
    : QObject(parent)
{
}

void ChatHistoryStore::setProjectFolder(const QString &projectDataFolder)
{
    if (projectDataFolder.isEmpty()) {
        m_folder.clear();
        return;
    }
    m_folder = projectDataFolder + QStringLiteral("/chats");
}

bool ChatHistoryStore::isValid() const
{
    return !m_folder.isEmpty();
}

QString ChatHistoryStore::sessionPath(const QString &id) const
{
    return isValid() && !id.isEmpty() ? QDir(m_folder).absoluteFilePath(id + QStringLiteral(".json")) : QString();
}

QList<ChatSessionInfo> ChatHistoryStore::sessions() const
{
    QList<ChatSessionInfo> result;
    if (!isValid()) {
        return result;
    }
    const QDir dir(m_folder);
    const QStringList files = dir.entryList({QStringLiteral("*.json")}, QDir::Files);
    for (const QString &file : files) {
        QFile f(dir.absoluteFilePath(file));
        if (!f.open(QIODevice::ReadOnly)) {
            continue;
        }
        const QJsonObject o = QJsonDocument::fromJson(f.readAll()).object();
        ChatSessionInfo info;
        info.id = o.value(QStringLiteral("id")).toString(file.chopped(5));
        info.title = o.value(QStringLiteral("title")).toString();
        info.updatedAt = QDateTime::fromString(o.value(QStringLiteral("updatedAt")).toString(), Qt::ISODate);
        result.append(info);
    }
    std::sort(result.begin(), result.end(), [](const ChatSessionInfo &a, const ChatSessionInfo &b) { return a.updatedAt > b.updatedAt; });
    return result;
}

QString ChatHistoryStore::createSessionId() const
{
    return QUuid::createUuid().toString(QUuid::WithoutBraces).left(8) + QLatin1Char('-') +
           QString::number(QDateTime::currentSecsSinceEpoch());
}

QJsonArray ChatHistoryStore::loadSession(const QString &id, QString *title) const
{
    if (!isValid()) {
        return {};
    }
    QFile f(sessionPath(id));
    if (!f.open(QIODevice::ReadOnly)) {
        return {};
    }
    const QJsonObject o = QJsonDocument::fromJson(f.readAll()).object();
    if (title) {
        *title = o.value(QStringLiteral("title")).toString();
    }
    return o.value(QStringLiteral("messages")).toArray();
}

void ChatHistoryStore::saveSession(const QString &id, const QString &title, const QJsonArray &messages) const
{
    if (!isValid() || id.isEmpty() || messages.isEmpty()) {
        return;
    }
    QDir().mkpath(m_folder);
    QJsonObject o;
    o.insert(QStringLiteral("id"), id);
    o.insert(QStringLiteral("title"), title);
    o.insert(QStringLiteral("updatedAt"), QDateTime::currentDateTime().toString(Qt::ISODate));
    o.insert(QStringLiteral("messages"), messages);
    writeSession(sessionPath(id), o);
}

void ChatHistoryStore::finishToolCard(const QString &path, const QString &toolId, bool failed, const QString &text)
{
    if (path.isEmpty()) {
        return;
    }
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        return;
    }
    QJsonObject session = QJsonDocument::fromJson(file.readAll()).object();
    file.close();
    QJsonArray messages = session.value(QStringLiteral("messages")).toArray();
    for (qsizetype row = messages.size(); row > 0; --row) {
        QJsonObject card = messages.at(row - 1).toObject();
        if (card.value(QStringLiteral("kind")).toInt() == int(ChatMessage::Kind::ToolCard)
            && card.value(QStringLiteral("toolId")).toString() == toolId) {
            card.insert(QStringLiteral("toolStatus"), int(failed ? ChatMessage::ToolStatus::Failed : ChatMessage::ToolStatus::Done));
            card.insert(QStringLiteral("toolProgress"), 100);
            if (!text.isEmpty()) {
                card.insert(QStringLiteral("text"), text);
            }
            messages.replace(row - 1, card);
            session.insert(QStringLiteral("messages"), messages);
            writeSession(path, session);
            return;
        }
    }
}

void ChatHistoryStore::deleteSession(const QString &id) const
{
    if (isValid() && !id.isEmpty()) {
        QFile::remove(sessionPath(id));
    }
}
