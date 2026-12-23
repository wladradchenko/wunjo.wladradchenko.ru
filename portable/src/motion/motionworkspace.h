// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "motionselection.h"
#include <QObject>
#include <QHash>
#include <QJsonObject>
#include <QUrl>
#include <QPointer>
#include <QVariantMap>
#include <QTemporaryDir>
#include <QSet>
#include <QTimer>

class QQuickItem;
class QProcess;
class QTextDocument;
class MotionPlayback;
class WunjoDoc;

class MotionWorkspace : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap timelineUpdate READ timelineUpdate NOTIFY timelineUpdateChanged)
    Q_PROPERTY(QVariantList pendingScenes READ pendingScenes NOTIFY pendingScenesChanged)
public:
    static MotionWorkspace *current();
    Q_INVOKABLE QString pickElement(const QString &jobId, double x, double y) const;
    Q_INVOKABLE bool exportScene(const QString &sceneId, const QUrl &parent) const;
    void mount(QQuickItem *host, const QVariantMap &surfaces, QQuickItem *chat = nullptr);
    void setEditing(bool editing);
    QVariantMap timelineUpdate() const { return m_timelineUpdate; }
    Q_INVOKABLE bool previewFromBin(const QString &sceneId);
    Q_INVOKABLE void show(const QString &sceneId = {});
    bool hasDraft() const;
    bool saveDraft();
    QVariantList pendingScenes() const;
    QString staleScene(const QString &binId) const;
    Q_INVOKABLE QVariantMap dropScene(const QString &sceneId, int track, int position);
    static QString sceneIdFromMedia(const QString &path);
    Q_INVOKABLE QVariantMap request(const QVariantMap &args);
    Q_INVOKABLE QString startPlayback(const QString &sceneId, int frame, bool singleFrame = false);
    Q_INVOKABLE void stopPlayback();
    Q_INVOKABLE bool editSource(const QString &sceneId, const QString &path, bool discard = false);
    Q_INVOKABLE void closeSource(const QString &path);
    Q_INVOKABLE QString saveSources(const QString &sceneId, const QStringList &paths);

Q_SIGNALS:
    void pendingScenesChanged();
    void timelineUpdateChanged();
    void playbackInterrupted();
    void sourceModified(const QString &path, bool modified);
    void sourceHistoryChanged(bool canUndo, bool canRedo);
    void filesChanged(const QString &sceneId);
    void sceneSelected(const QString &sceneId, const QString &binId);
    void openScene(const QString &sceneId);
    void playbackFrame(int frame, const QUrl &url);
    void playbackEnded(const QString &error);

private:
    explicit MotionWorkspace(WunjoDoc *doc);
    void updateTimelineClips();
    void setTimelineUpdate(const QString &phase, const QString &name = {}, int progress = 0, const QString &error = {});
    QVariantMap render(const QString &sceneId, const QVariantMap &options, int dropTrack = -1, bool updateOnly = false);
    void finishImport(const QUuid &sequence, int position, int playhead, int attempts = 0);
    void placeOnTimeline(const QUuid &sequence, int position, int playhead, const QStringList &ids);
    QHash<QString, QStringList> binClips() const;
    void ensureEditor();
    void prepareThumbnail();
    void setThumbnail(const QString &sceneId, const QString &path, int frame);
    void saveScenes(const QString &sceneId);
    struct Thumbnail {
        QUrl url;
        int frame = 0;
    };
    QHash<QString, Thumbnail> m_thumbnails;
    QPointer<QProcess> m_thumbnailWorker;
    QTimer *m_thumbnailTimer = nullptr;
    QString m_base;
    QJsonObject m_scenes;
    QString m_runtime;
    QPointer<QQuickItem> m_host;
    QPointer<QQuickItem> m_chat;
    QSet<QString> m_changed;
    QSet<QString> m_updates;
    QTimer m_updateTimer;
    QVariantMap m_timelineUpdate;
    QString m_updating;
    bool m_editing = false;
    QVariantMap m_surfaces;
    QPointer<QQuickItem> m_editor;
    QJsonObject m_renders;
    struct SourceTab {
        QTextDocument *document = nullptr;
        QString revision;
    };
    QHash<QString, SourceTab> m_tabs;
    QString m_editingScene;
    QTemporaryDir m_preview;
    MotionPlayback *m_playback{nullptr};
    QVariantMap m_job;
    MotionSelection m_selection;
    QString m_previewId;
};
