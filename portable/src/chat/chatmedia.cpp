/*
SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "chatwidget.h"
#include "bin/projectclip.h"
#include "bin/projectitemmodel.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "mainwindow.h"
#include "monitor/monitor.h"
#include "plugins/pluginmanager.h"
#include "plugins/pluginsetstore.h"
#include "timeline2/model/timelineitemmodel.hpp"
#include "timeline2/view/timelinewidget.h"

#include <KLocalizedString>
#include <QAudioOutput>
#include <QDir>
#include <QMediaPlayer>
#include <QQuickItem>
#include <QStandardPaths>

using namespace Qt::StringLiterals;

namespace {
QJsonValue monitorFrame(const QString &plugin)
{
    Monitor *monitor = pCore->getMonitor(Wunjo::ProjectMonitor);
    if (!monitor || !pCore->currentDoc()) {
        return {};
    }
    // into the project, beside what the plugins make: a frame is only worth
    // something to the card it was taken for, but it must outlive the run
    QString folder = pCore->currentDoc()->projectDataFolder();
    if (folder.isEmpty()) {
        folder = QStandardPaths::writableLocation(QStandardPaths::TempLocation);
    }
    folder += QStringLiteral("/plugin-frames/") + plugin;
    QDir().mkpath(folder);
    const QString path = folder + QStringLiteral("/frame-%1.png").arg(QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd-HHmmss-zzz")));
    monitor->extractFrame(path);
    if (!QFileInfo::exists(path)) {
        pCore->displayMessage(i18n("The frame could not be saved."), ErrorMessage);
        return {};
    }
    return path;
}

QJsonValue selectedClip()
{
    TimelineWidget *timeline = pCore->window()->getCurrentTimeline();
    if (!timeline || !timeline->model()) {
        return {};
    }
    const auto model = timeline->model();
    for (int id : model->getCurrentSelection()) {
        if (!model->isClip(id) || model->isAudioTrack(model->getClipTrackId(id))) {
            continue;
        }
        std::shared_ptr<ProjectClip> clip = pCore->projectItemModel()->getClipByBinID(model->getClipBinId(id));
        if (!clip) {
            continue;
        }
        // the part of the source that is on the timeline, in project frames
        const int in = model->getClipIn(id);
        QJsonObject value;
        value.insert(QStringLiteral("path"), clip->url());
        value.insert(QStringLiteral("in"), in);
        value.insert(QStringLiteral("out"), in + qMax(0, model->getClipPlaytime(id) - 1));
        return value;
    }
    pCore->displayMessage(i18n("Select a video clip on the timeline first."), ErrorMessage);
    return {};
}

QString voiceKind(const QJsonObject &card, const QString &key)
{
    const auto manifest = PluginManager::instance().plugin(card[u"plugin"_s].toString());
    const auto generator = manifest.generator(card[u"generator"_s].toString());
    for (const auto &field : generator.fields) {
        if (field.key == key && field.type == u"set") {
            return field.kind;
        }
    }
    return {};
}
}

void ChatWidget::chooseMedia(const QString &cardId, const QString &key, const QString &entry, const QString &source, const QUrl &file)
{
    const auto card = m_model.payload(cardId);
    if (card.isEmpty()) {
        return;
    }
    QJsonValue item;
    if (source == u"file" && file.isLocalFile()) {
        item = file.toLocalFile();
    } else if (source == u"timeline") {
        item = selectedClip();
    } else if (source == u"monitor") {
        item = monitorFrame(card[u"plugin"_s].toString());
    }
    if (item.isNull() || item.isUndefined()) {
        return;
    }
    if (entry.isEmpty()) {
        editCard(cardId, key, item.toVariant());
    } else {
        auto references = card[u"values"_s][key].toObject();
        references.insert(entry, item);
        editCard(cardId, key, references.toVariantMap());
    }
}

void ChatWidget::uploadVoice(const QString &cardId, const QString &key, const QUrl &file)
{
    const auto card = m_model.payload(cardId);
    if (!file.isLocalFile() || card.isEmpty()) {
        return;
    }
    const auto path = file.toLocalFile();
    m_pendingVoices[cardId].insert(key, path);
    PluginManager::instance().registerSet(card[u"plugin"_s].toString(), path, voiceKind(card, key));
}

// Selection also belongs to folded cards and cards outside ListView's viewport.
void ChatWidget::refreshVoices(const QString &plugin)
{
    const auto cards = m_model.generators();
    for (const auto &card : cards) {
        const auto pluginId = card[u"plugin"_s].toString();
        if (!plugin.isEmpty() && pluginId != plugin) {
            continue;
        }
        const auto cardId = card[u"id"_s].toString();
        const auto generator = PluginManager::instance().plugin(pluginId).generator(card[u"generator"_s].toString());
        auto values = card[u"values"_s].toObject();
        bool changed = false;
        for (const auto &field : generator.fields) {
            if (field.type != u"set") {
                continue;
            }
            const auto sets = PluginSets::sets(pluginId, field.kind);
            const auto pending = m_pendingVoices.value(cardId).value(field.key);
            const auto current = values.value(field.key).toString();
            QString selected = sets.isEmpty() ? QString() : sets.first().file;
            for (const auto &voice : sets) {
                if (!pending.isEmpty() && voice.source == pending) {
                    selected = voice.file;
                    m_pendingVoices[cardId].remove(field.key);
                    break;
                }
                if (voice.file == current) {
                    selected = current;
                }
            }
            if (current != selected) {
                values.insert(field.key, selected);
                changed = true;
            }
        }
        if (changed) {
            auto payload = m_model.payload(cardId);
            payload.insert(u"values"_s, values);
            m_model.updatePayload(cardId, payload);
            m_persistTimer->start();
        }
    }
}

void ChatWidget::playVoice(const QString &path)
{
    if (!m_player) {
        m_player = new QMediaPlayer(this);
        m_player->setAudioOutput(new QAudioOutput(m_player));
        connect(m_player, &QMediaPlayer::playbackStateChanged, this, [this](QMediaPlayer::PlaybackState state) {
            rootObject()->setProperty("playing", state == QMediaPlayer::PlayingState ? m_player->source().toLocalFile() : QString());
        });
        connect(m_player, &QMediaPlayer::errorOccurred, this, [this](QMediaPlayer::Error, const QString &message) {
            externalMessage(2, message);
        });
    }
    const auto url = QUrl::fromLocalFile(path);
    if (m_player->isPlaying() && m_player->source() == url) {
        m_player->stop();
        return;
    }
    m_player->stop();
    m_player->setSource(url);
    m_player->play();
}

void ChatWidget::deleteVoice(const QString &plugin, const QString &file)
{
    const auto voices = PluginSets::sets(plugin);
    for (const auto &voice : voices) {
        if (voice.file == file) {
            if (m_player) {
                m_player->stop();
            }
            if (PluginSets::remove(file)) {
                PluginManager::instance().noteSetsChanged(plugin);
            } else {
                externalMessage(2, i18n("Could not remove %1.", voice.name));
            }
            return;
        }
    }
}
