/*
SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#include "pluginsetpanel.h"

#include "pluginmanager.h"
#include "pluginsetstore.h"

#include <KLocalizedString>
#include "effects/effectstack/view/stackdialog.hpp"
#include <QAudioOutput>
#include <QDesktopServices>
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonObject>
#include <QLocale>
#include <QMediaPlayer>
#include <QPointer>
#include <QUrl>
#include <QtConcurrent/QtConcurrentRun>

PluginSetPanel::PluginSetPanel(QObject *parent)
    : StackItem(parent)
{
    load(QStringLiteral("PluginSets"));
    connect(this, &StackItem::command, this, &PluginSetPanel::handleCommand);
}

void PluginSetPanel::handleCommand(const QString &action, const QVariant &value)
{
    if (action == "close") {
        stopPlayback();
        Q_EMIT closeRequested();
    } else if (action == "source") {
        stopPlayback();
        m_source = value.toUrl().toLocalFile();
        setField("source", m_source);
        setField("filename", QFileInfo(m_source).fileName());
    } else if (action == "analyse") {
        analyse();
    } else if (action == "listen") {
        togglePlay(m_source);
    } else if (action == "import") {
        importSet(value.toUrl().toLocalFile());
    } else {
        const int index = field("selected").toInt();
        if (index < 0 || index >= m_sets.size()) {
            return;
        }
        const auto set = m_sets.at(index);
        if (action == "open") {
            if (isAudioKind()) {
                togglePlay(set.source);
            } else if (!set.source.isEmpty() && QFileInfo::exists(set.source)) {
                QDesktopServices::openUrl(QUrl::fromLocalFile(set.source));
            } else {
                showStatus(i18n("The file this preset was made from is gone."), true);
            }
        } else if (action == "delete") {
            deleteSet(set.file, set.name);
        } else if (action == "rename") {
            renameSet(set.file, value.toString().trimmed());
        } else if (action == "export") {
            exportSet(set.file, value.toUrl().toLocalFile());
        }
    }
}

PluginSetPanel::~PluginSetPanel()
{
    // the picture job holds only copies and a guarded pointer back here, but
    // it reads the project's media: let it finish rather than pull the project
    // out from under it
    m_thumbJob.waitForFinished();
}

void PluginSetPanel::setPlugin(const QString &pluginId, const QString &kind)
{
    stopPlayback();
    if (pluginId != m_pluginId || kind != m_kind) {
        m_source.clear();
        setField("source", QString());
        setField("filename", QString());
        setField("message", QString());
        setField("selected", -1);
    }
    m_pluginId = pluginId;
    m_kind = kind;
    const PluginManifest manifest = PluginManager::instance().plugin(pluginId);
    // What a preset is differs per plugin — one records a performance, another
    // registers a face — so the plugin supplies the wording and the filter.
    const PluginSetsUi ui = manifest.setsUi(kind);
    const QString name = manifest.isValid() ? manifest.name() : pluginId;
    m_sourceFilter = ui.filter.isEmpty() ? i18n("Video and image files (*.mp4 *.mov *.avi *.webm *.mkv *.png *.jpg *.jpeg *.webp);;All files (*)") : ui.filter;
    setField("plugin", name);
    setField("description", ui.label.isEmpty() ? i18n("Analyse a video or a photo to record how it moves, then pick the set in the effect.") : ui.label);
    setField("analyseLabel", ui.action.isEmpty() ? i18n("Analyse") : ui.action);
    setField("chooseLabel", ui.filter.isEmpty() ? i18n("Video or photo…") : i18n("Choose file…"));
    setField("detail", ui.detail.isEmpty() ? i18n("Frames") : ui.detail);
    setField("audio", isAudioKind());
    setField("filters", m_sourceFilter.split(QStringLiteral(";;")));
    refresh();
}

void PluginSetPanel::analyse()
{
    if (m_source.isEmpty() || m_pluginId.isEmpty() || m_running) {
        return;
    }
    if (PluginSets::folder(m_pluginId).isEmpty()) {
        showStatus(i18n("Save the project first — sets are stored next to it."), true);
        return;
    }
    m_running = true;
    setField("running", true);
    setField("progress", 0);
    const QString filename = QFileInfo(m_source).fileName();
    showStatus(QStringLiteral("%1: %2…").arg(field("analyseLabel").toString(), filename), false);

    QJsonObject input;
    input.insert(QStringLiteral("action"), QStringLiteral("analyse"));
    input.insert(QStringLiteral("source"), m_source);
    if (!m_kind.isEmpty()) {
        // which of its presets the plugin is being asked for
        input.insert(QStringLiteral("kind"), m_kind);
    }
    const QString name = QFileInfo(m_source).completeBaseName();
    PluginManager::instance().runPluginJob(
        m_pluginId, input, this, [this](int progress) { setField("progress", progress); },
        [this, name, filename, pluginId = m_pluginId, kind = m_kind](const QJsonObject &result, const QString &error) {
            m_running = false;
            setField("running", false);
            if (!error.isEmpty()) {
                showStatus(error, true);
                return;
            }
            // Everything the plugin handed back goes to the store: the set, and
            // the pictures of it when the plugin drew some.
            const QJsonArray outputs = result.value(QStringLiteral("outputs")).toArray();
            const QString file = outputs.isEmpty() ? QString() : outputs.first().toObject().value(QStringLiteral("path")).toString();
            if (file.isEmpty()) {
                showStatus(i18n("Nothing came back for %1.", filename), true);
                return;
            }
            QString storeError;
            const PluginSets::Set stored = PluginSets::store(pluginId, name, kind, outputs, &storeError);
            if (!stored.isValid()) {
                showStatus(storeError.isEmpty() ? i18n("The set could not be saved.") : storeError, true);
                return;
            }
            showStatus(i18n("Recorded '%1' — %2 frames.", stored.name, stored.count), false);
            refresh();
            Q_EMIT setsChanged();
        });
}

void PluginSetPanel::refresh()
{
    const QString current = m_sets.value(field("selected").toInt()).file;
    m_sets = PluginSets::sets(m_pluginId, m_kind);
    QVector<PluginSets::Set> withoutPicture;
    QVariantList rows;
    int selected = -1;
    for (const auto &set : std::as_const(m_sets)) {
        if (set.thumb.isEmpty() && !set.source.isEmpty() && !m_thumbTried.contains(set.file)) {
            withoutPicture.append(set);
        }
        if (set.file == current) {
            selected = rows.size();
        }
        const QString recorded = QLocale().toString(QFileInfo(set.file).lastModified(), QLocale::ShortFormat);
        const auto tip = set.source.isEmpty() ? i18n("Recorded %1", recorded) : i18n("%1\nRecorded %2", set.source, recorded);
        const auto preview = QFileInfo::exists(set.preview) ? QUrl::fromLocalFile(set.preview) : QUrl();
        rows << QVariantMap{{"name", set.name}, {"count", set.count}, {"source", set.source}, {"thumb", QUrl::fromLocalFile(set.thumb)},
                            {"preview", preview}, {"tip", tip}, {"destination", QUrl::fromLocalFile(QFileInfo(set.file).dir().filePath(set.name + ".json"))}};
    }
    setField("rows", rows);
    setField("selected", selected);
    makeMissingThumbnails(withoutPicture);
}

void PluginSetPanel::makeMissingThumbnails(const QVector<PluginSets::Set> &sets)
{
    if (sets.isEmpty() || m_thumbJob.isRunning()) {
        return;
    }
    for (const PluginSets::Set &set : sets) {
        m_thumbTried.insert(set.file);
    }
    QPointer<PluginSetPanel> guard(this);
    m_thumbJob = QtConcurrent::run([guard, sets]() {
        for (const PluginSets::Set &set : sets) {
            PluginSets::makeThumbnail(set);
        }
        if (guard) {
            QMetaObject::invokeMethod(
                guard.data(),
                [guard]() {
                    if (guard) {
                        guard->refresh();
                        Q_EMIT guard->setsChanged();
                    }
                },
                Qt::QueuedConnection);
        }
    });
}

bool PluginSetPanel::isAudioKind() const
{
    // The plugin says what it collects: either by naming the kind, or — for a
    // plugin with a single kind — by the file filter it asked the dialog for.
    return m_kind == QLatin1String("audio") || m_sourceFilter.contains(QLatin1String("*.mp3"), Qt::CaseInsensitive)
        || m_sourceFilter.contains(QLatin1String("*.wav"), Qt::CaseInsensitive);
}

void PluginSetPanel::togglePlay(const QString &path)
{
    if (path.isEmpty() || !QFileInfo::exists(path)) {
        showStatus(i18n("The track this preset was made from is gone."), true);
        return;
    }
    if (m_player && m_playing == path && m_player->playbackState() == QMediaPlayer::PlayingState) {
        stopPlayback();
        return;
    }
    if (!m_player) {
        m_player = new QMediaPlayer(this);
        m_audioOut = new QAudioOutput(this);
        m_player->setAudioOutput(m_audioOut);
        connect(m_player, &QMediaPlayer::playbackStateChanged, this, [this](QMediaPlayer::PlaybackState state) {
            if (state != QMediaPlayer::PlayingState) {
                m_playing.clear();
            }
            setField("playing", m_playing);
        });
    }
    m_player->setSource(QUrl::fromLocalFile(path));
    m_playing = path;
    m_player->play();
}

void PluginSetPanel::stopPlayback()
{
    if (m_player) {
        m_player->stop();
    }
    m_playing.clear();
}

void PluginSetPanel::showStatus(const QString &message, bool error)
{
    setField("warning", error);
    setField("message", message);
}

void PluginSetPanel::deleteSet(const QString &file, const QString &name)
{
    if (!StackDialog::confirm(ownerWindow(), i18n("Delete the set %1? This cannot be undone.", name), i18n("Delete"))) {
        return;
    }
    if (!PluginSets::remove(file)) {
        showStatus(i18n("The set could not be deleted."), true);
        return;
    }
    refresh();
    Q_EMIT setsChanged();
}

void PluginSetPanel::renameSet(const QString &file, const QString &name)
{
    if (name.isEmpty()) {
        return;
    }
    QString error;
    if (!PluginSets::rename(file, name, &error)) {
        showStatus(error.isEmpty() ? i18n("The set could not be renamed.") : error, true);
        return;
    }
    refresh();
    Q_EMIT setsChanged();
}

void PluginSetPanel::importSet(const QString &path)
{
    QString error;
    if (PluginSets::importSet(m_pluginId, path, &error).isEmpty()) {
        showStatus(error, true);
        return;
    }
    refresh();
    Q_EMIT setsChanged();
}

void PluginSetPanel::exportSet(const QString &file, const QString &path)
{
    QString error;
    if (!PluginSets::exportSet(file, path, &error)) {
        showStatus(error, true);
    }
}
