// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#pragma once

#include "abstractmodel/treeproxymodel.h"
#include "render/renderqueue.h"
#include "renderpresetdialog.h"
#include "renderpresets/tree/renderpresettreemodel.hpp"

#include <QTimer>
class QQuickWindow;
class QWindow;

class RenderWidget final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap values READ values NOTIFY valuesChanged)
    Q_PROPERTY(QAbstractItemModel *presets READ presets CONSTANT)
    Q_PROPERTY(RenderPresetEditor *editor READ editor CONSTANT)
    Q_PROPERTY(RenderQueue *queue READ queue CONSTANT)
    Q_PROPERTY(QVariantList scripts READ scripts NOTIFY scriptsChanged)
    Q_PROPERTY(QString memoryWarning READ memoryWarning NOTIFY memoryChanged)

public:
    explicit RenderWidget(bool enableProxy, QObject *parent);
    ~RenderWidget() override;
    void show(QWindow *owner);
    QStringList queueScriptRender(const QString &outputFile, QString *error);
    void setGuides(std::weak_ptr<MarkerListModel> guidesModel);
    void setRenderProfile(const QMap<QString, QString> &props);
    void updateDocumentPath();
    void updateProxyConfig(bool enabled);
    void resetRenderPath(const QString &path);
    void updateMetadataToolTip();
    void updateMissingClipsCount(int total, int used);
    void updateRenderOffset();
    void adjustViewToProfile();
    void projectDurationChanged(int duration);
    void zoneDurationChanged();
    void showRenderDuration(int projectLength = -1);
    int waitingJobsCount() const { return m_queue.waitingCount(); }
    int runningJobsCount() const { return m_queue.runningCount(); }
    bool startWaitingRenderJobs() { return m_queue.startWaitingOnExit(); }
    bool isRendering() const { return runningJobsCount() > 0; }
    void setRenderProgress(const QString &dest, int progress, int frame) { m_queue.progress(dest, progress, frame); }
    void setRenderStatus(const QString &dest, int status, const QString &error) { m_queue.finish(dest, status, error); }
    void slotAbortCurrentJob();

    QVariantMap values() const { return m_values; }
    QVariantList scripts() const { return m_scripts; }
    QString memoryWarning() const { return m_memoryWarning; }
    RenderQueue *queue() { return &m_queue; }
    RenderPresetEditor *editor() { return &m_editor; }
    QAbstractItemModel *presets() { return &m_filter; }
    Q_INVOKABLE void setValue(const QString &key, const QVariant &value);
    Q_INVOKABLE void selectPreset(const QString &name);
    Q_INVOKABLE void filterPresets(const QString &text);
    Q_INVOKABLE QModelIndex currentPreset() const;
    Q_INVOKABLE void managePresets();
    Q_INVOKABLE void deletePreset();
    Q_INVOKABLE void editMetadata();
    Q_INVOKABLE void transcode();
    Q_INVOKABLE void requestExport(const QString &script, bool allowVariableFps, bool overwrite);
    Q_INVOKABLE QString suggestedScript() const;
    Q_INVOKABLE void loadScripts(const QString &selected = {});
    Q_INVOKABLE void startScript(int row, bool overwrite);
    Q_INVOKABLE void removeScript(int row);
    Q_INVOKABLE void saveConfig();
    Q_INVOKABLE void selectJob(int row) { m_selectedJob = row; }

Q_SIGNALS:
    void valuesChanged();
    void scriptsChanged();
    void memoryChanged();
    void focusPreset();
    void showTab(int tab, int row);
    void warning(const QString &message);
    void confirmExport(const QString &script, const QStringList &existingFiles);
    void confirmScript(int row);
    void abortProcess(const QString &url);
    void selectedRenderProfile(const QMap<QString, QString> &renderProps);
    void shutdown();

private:
    void parseProfiles(const QString &preferred);
    void refreshParams();
    void setOutputFile(const QString &path);
    void saveRenderProfile();
    void reloadGuides();
    QPair<int, int> bounds(int length) const;
    void updateInfo();
    void checkDriveSpace();
    void checkMemory();
    QString scriptFolder() const;
    QStringList prepareExport(const QString &output, const QString &script, bool allowVariableFps, bool overwrite, QString *error);
    QStringList processRequest(const QString &output, const QString &scriptPath, bool overwrite, QString *error);

    QQuickWindow *m_window{nullptr};
    RenderQueue m_queue;
    RenderPresetEditor m_editor;
    std::shared_ptr<RenderPresetTreeModel> m_tree;
    TreeProxyModel m_filter;
    RenderPresetParams m_params;
    QVariantMap m_values;
    QVariantList m_scripts;
    std::weak_ptr<MarkerListModel> m_guidesModel;
    QList<CommentedTime> m_markers;
    int m_selectedJob{-1};
    int m_missingClips{0};
    int m_missingUsedClips{0};
    int m_duration{0};
    QString m_driveWarning;
    QString m_memoryWarning;
    QTimer m_spaceTimer;
    QTimer m_memoryTimer;
    int m_memoryLevel{0};
};
