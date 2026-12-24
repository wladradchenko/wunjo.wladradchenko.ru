// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include <QJsonArray>
#include <QJsonObject>
#include <QObject>
#include <QPointer>
#include <QProcess>
#include <QQuickItem>
#include <QUrl>
#include <QVariantList>

class QQuickItemGrabResult;

// A document's source files are independent of the media model. Only a finished
// movie or a captured image crosses into that model, always as a new clip.
class SceneWorkspace final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantList sources READ sources NOTIFY sourcesChanged)
    Q_PROPERTY(QVariantMap scene READ scene NOTIFY sceneChanged)
    Q_PROPERTY(QStringList filters READ filters NOTIFY providersChanged)
    Q_PROPERTY(bool busy READ busy NOTIFY jobChanged)
    Q_PROPERTY(int progress READ progress NOTIFY jobChanged)
    Q_PROPERTY(QString message READ message NOTIFY jobChanged)
public:
    static SceneWorkspace *current();
    explicit SceneWorkspace(const QString &folder, const QString &state, double fps, QObject *parent = nullptr);
    void configure(const QString &cache, const QString &runtime, const QSize &size, const QString &python, const QStringList &args,
                   const QProcessEnvironment &env, const QString &ffmpeg);
    QJsonObject request(const QJsonObject &input);
    void setProjectFormat(const QSize &size, double fps);
    void setProviders(const QMap<QString, QJsonObject> &providers);
    bool accepts(const QUrl &url) const;
    bool registerSource(const QString &plugin, const QJsonObject &source, bool activate = false);
    QString serialize() const;
    QVariantList sources() const;
    QVariantMap scene() const;
    QStringList filters() const;
    bool busy() const { return !m_action.isEmpty(); }
    int progress() const { return m_progress; }
    QString message() const { return m_message; }
    void updateProgress(int percent);
    void finishJob(const QJsonObject &result, const QString &error);

    Q_INVOKABLE void importFiles(const QList<QUrl> &urls);
    Q_INVOKABLE void show(const QString &id);
    Q_INVOKABLE void remove(const QString &id);
    Q_INVOKABLE void refresh();
    Q_INVOKABLE void duplicate(const QString &id);
    Q_INVOKABLE void history(bool redo);
    Q_INVOKABLE void exportScene(const QString &id, const QUrl &url, bool source);
    Q_INVOKABLE void openWith(const QString &plugin);
    Q_INVOKABLE void mention(const QString &objectId);
    Q_INVOKABLE void render();
    Q_INVOKABLE void openExternal();
    Q_INVOKABLE void cancel();
    Q_INVOKABLE QVariantMap playbackObjects(QObject *loader) const;
    Q_INVOKABLE void snapshot(QQuickItem *viewport);

Q_SIGNALS:
    void sourcesChanged();
    void scenesMentioned(const QStringList &ids);
    void objectMentioned(const QVariantMap &object);
    void sceneChanged();
    void providersChanged();
    void showRequested();
    void fileReady(const QString &path);
    void jobChanged();
    void jobRequested(const QString &plugin, const QJsonObject &input);
    void cancelRequested();

private:
    struct Source {
        QString id;
        QString plugin;
        QString path;
        QString preview;
        QString name;
        int frames{0};
        double fps{0};
        double aspect{0};
        QJsonArray verticalFov;
        QJsonObject embedded;
        bool builtin() const { return !embedded.isEmpty(); }
        QString revision() const { return embedded.value(QStringLiteral("revision")).toString(); }
    };
    const Source *selected() const;
    const Source *find(const QString &id) const;
    void process(Source next, const QString &action);
    void publish(Source next, const QString &action);
    QString cacheFile(const Source &source) const;
    QJsonObject describe(const Source &source) const;
    QProcessEnvironment m_env;
    QString m_python, m_runtime, m_cache, m_ffmpeg;
    QStringList m_args;
    QSize m_size;
    QPointer<QProcess> m_worker;
    QJsonObject m_job;
    QMap<QString, QList<Source>> m_undo, m_redo;
    QString providerFor(const QString &extension) const;
    bool supports(const QString &plugin, const QString &path) const;
    void run(const QString &action);
    void complete(const QString &message);
    QString newMediaPath(const QString &suffix) const;
    QString m_folder;
    double m_fps;
    QVector<Source> m_sources;
    QMap<QString, QJsonObject> m_providers;
    QString m_selected;
    QString m_handle;
    QString m_handleProvider;
    QString m_action;
    QString m_message;
    bool m_cancelling{false};
    int m_progress{-1};
    int m_revision{0};
    QSharedPointer<QQuickItemGrabResult> m_snapshot;
};
