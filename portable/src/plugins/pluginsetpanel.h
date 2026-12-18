/*
SPDX-FileCopyrightText: 2026 Vladislav Radchenko <i@wladradchenko.ru>
SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
*/

#pragma once

#include "pluginsetstore.h"

#include <QFuture>
#include <QSet>
#include <QString>
#include "assets/stackitem.hpp"

class QAudioOutput;
class QMediaPlayer;

/** @class PluginSetPanel
    @brief Records the parameter sets an effect picks from — the pen next to
    "Expression source" opens this.

    It sits where the effect stack is, like the mask panel: choose a video or a
    photo, analyse it (the plugin measures a value per frame), and the result is
    kept as a named set next to the project (see PluginSets). Sets can be
    renamed, deleted, imported from another project and exported, so the same
    performance never has to be analysed twice.

    A set is shown, not only named: a face or a recorded expression gets its
    picture in the list and a larger one below it, a track gets a listen
    button — whichever tells the sets apart.
 */
class PluginSetPanel : public StackItem
{
    Q_OBJECT
public:
    explicit PluginSetPanel(QObject *parent = nullptr);
    ~PluginSetPanel() override;

    /** @brief Show the sets of @p pluginId — the plugin that owns the effect
     *  being edited. */
    void setPlugin(const QString &pluginId, const QString &kind = QString());
    QString pluginId() const { return m_pluginId; }
    /** @brief Nothing here holds the interface hostage: the job belongs to the
     *  plugin manager and keeps running when this panel is hidden, so the user
     *  is free to walk to another clip or effect meanwhile. */
    bool isLocked() const { return false; }

Q_SIGNALS:
    /** @brief The recorded sets changed; parameter lists showing them are stale. */
    void setsChanged();
    /** @brief The user is done — go back to the effect stack. */
    void closeRequested();

private:
    void handleCommand(const QString &action, const QVariant &value);
    void analyse();
    void refresh();
    void importSet(const QString &path);
    void exportSet(const QString &file, const QString &path);
    void renameSet(const QString &file, const QString &name);
    void deleteSet(const QString &file, const QString &name);
    /** @brief Give the sets recorded before pictures existed one, from their
     *  source, off the GUI thread; the list is refreshed when they are done. */
    void makeMissingThumbnails(const QVector<PluginSets::Set> &sets);
    void showStatus(const QString &message, bool error);
    /** @brief True when the presets here are sound — a track cannot be told
     *  apart from another by its name alone, so those get a listen button. */
    bool isAudioKind() const;
    /** @brief Play @p path, or stop if it is already the one playing. */
    void togglePlay(const QString &path);
    void stopPlayback();

    QString m_pluginId;
    /** @brief Which sort of preset this panel is recording right now. */
    QString m_kind;
    QString m_source;
    bool m_running{false};
    QString m_sourceFilter;
    QVector<PluginSets::Set> m_sets;
    /** @brief Built on first use — most plugins never play anything. */
    QMediaPlayer *m_player{nullptr};
    QAudioOutput *m_audioOut{nullptr};
    QString m_playing;
    /** @brief Sets a picture was already attempted for; one that cannot be
     *  made (source gone, unreadable) is not tried again on every refresh. */
    QSet<QString> m_thumbTried;
    QFuture<void> m_thumbJob;
};
