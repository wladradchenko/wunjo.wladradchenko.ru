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

class QWindow;
class QTextDocument;
class MotionPlayback;
class WunjoDoc;

class MotionWorkspace : public QObject
{
    Q_OBJECT
public:
    static MotionWorkspace *current();
    Q_INVOKABLE QString pickElement(const QString &jobId, double x, double y) const;
    Q_INVOKABLE bool exportScene(const QString &sceneId, const QUrl &parent) const;
    void show(QWindow *owner, const QString &sceneId = {});
    static QString sceneIdFromMedia(const QString &path);
    Q_INVOKABLE QVariantMap request(const QVariantMap &args);
    Q_INVOKABLE QString startPlayback(const QString &sceneId, int frame);
    Q_INVOKABLE void stopPlayback();
    Q_INVOKABLE bool editSource(const QString &sceneId, const QString &path, bool discard = false);
    Q_INVOKABLE void closeSource(const QString &path);
    Q_INVOKABLE QString saveSources(const QString &sceneId, const QStringList &paths);

Q_SIGNALS:
    void sourceModified(const QString &path, bool modified);
    void sourceHistoryChanged(bool canUndo, bool canRedo);
    void filesChanged(const QString &sceneId);
    void openScene(const QString &sceneId);
    void playbackFrame(int frame, const QUrl &url);
    void playbackEnded(const QString &error);

private:
    explicit MotionWorkspace(WunjoDoc *doc);
    QVariantMap render(const QString &sceneId, const QVariantMap &options);
    void finishImport(const QUuid &sequence, int position, int playhead, int attempts = 0);
    void placeOnTimeline(const QUuid &sequence, int position, int playhead, const QStringList &ids);
    QStringList binClips(const QString &sceneId) const;
    void saveScenes(const QString &sceneId);
    QString m_base;
    QJsonObject m_scenes;
    QString m_runtime;
    QPointer<QWindow> m_window;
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
