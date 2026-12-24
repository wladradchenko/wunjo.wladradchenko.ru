// SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
#include "sceneworkspace.h"
#include "core.h"
#include "doc/wunjodoc.h"
#include "mainwindow.h"
#include "plugins/pluginmanager.h"
#include <KLocalizedString>
#include "pythoninterfaces/abstractpythoninterface.h"
#include "wunjosettings.h"
#include <QStandardPaths>

using namespace Qt::StringLiterals;

SceneWorkspace *SceneWorkspace::current()
{
    auto *doc = pCore->currentDoc();
    if (!doc || doc->closing) {
        return nullptr;
    }
    if (auto *workspace = doc->findChild<SceneWorkspace *>(Qt::FindDirectChildrenOnly)) {
        return workspace;
    }
    auto *workspace = new SceneWorkspace(doc->projectDataFolder(), doc->getDocumentProperty(u"scene3dSources"_s), pCore->getCurrentFps(), doc);
    const auto cache = QStandardPaths::writableLocation(QStandardPaths::CacheLocation) + u"/scene3d/"_s + doc->uuid().toString(QUuid::Id128);
    const auto runtime = QStandardPaths::locate(QStandardPaths::AppDataLocation, u"scene3d"_s, QStandardPaths::LocateDirectory);
    auto env = QProcessEnvironment::systemEnvironment();
    const auto uv = AbstractPythonInterface::uvExec();
    QStringList args;
    if (!uv.isEmpty()) {
        args << u"run"_s << u"--no-config"_s << u"--no-project"_s << u"--no-env-file"_s << u"--script"_s;
        env.insert(u"UV_CACHE_DIR"_s,AbstractPythonInterface::uvCacheDir());
        env.insert(u"UV_PYTHON_INSTALL_DIR"_s,AbstractPythonInterface::uvPythonDir());
    }
    workspace->configure(cache,runtime,pCore->getCurrentFrameSize(),uv.isEmpty() ? u"python3"_s : uv,args,env,WunjoSettings::ffmpegpath());
    connect(pCore.get(), &Core::updateProjectTimecode, workspace, [workspace] {
        workspace->setProjectFormat(pCore->getCurrentFrameSize(),pCore->getCurrentFps());
    });
    auto &manager = PluginManager::instance();
    const auto providers = [workspace, &manager] {
        QMap<QString, QJsonObject> formats;
        const auto installed = manager.installedPlugins();
        for (const auto &plugin : installed) {
            auto info = plugin.scene3d();
            if (!info.isEmpty()) {
                info.insert(u"name"_s, plugin.name());
                formats.insert(plugin.id(), info);
            }
        }
        workspace->setProviders(formats);
    };
    providers();
    connect(&manager, &PluginManager::pluginsChanged, workspace, providers);
    connect(workspace, &SceneWorkspace::sourcesChanged, workspace, [workspace, doc] {
        doc->setDocumentProperty(u"scene3dSources"_s, workspace->serialize());
        doc->setModified();
    });
    connect(workspace, &SceneWorkspace::fileReady, workspace, [doc](const QString &path) {
        if (doc == pCore->currentDoc() && !doc->closing) {
            pCore->window()->addProjectClip(path);
        }
    });

    // Bind the job and its cancellation to this document, even when the user
    // changes layouts or opens a different project during a render.
    connect(workspace, &SceneWorkspace::cancelRequested, workspace, [workspace, &manager] {
        if (!workspace->m_handle.isEmpty()) {
            manager.cancelPluginJob(workspace->m_handle);
        }
    });
    connect(workspace, &SceneWorkspace::jobRequested, workspace, [workspace, doc, &manager](const QString &id, const QJsonObject &input) {
        if (doc != pCore->currentDoc() || doc->closing || manager.plugin(id).scene3d().isEmpty()) {
            workspace->finishJob({}, i18n("The 3D scene plugin is unavailable."));
            return;
        }
        // A preview stays available on project reload. The finished video
        // has its own permanent path by the time the result callback returns.
        const bool scratch = input.value(u"action"_s).toString() != u"scene_preview" && input.value(u"action"_s).toString() != u"scene_receive";
        workspace->m_handle = manager.runPluginJob(
            id, input, workspace,
            [guard = QPointer<SceneWorkspace>(workspace)](int percent) {
                if (guard) {
                    guard->updateProgress(percent);
                }
            },
            [workspace, doc](const QJsonObject &result, const QString &error) {
                if (doc == pCore->currentDoc() && !doc->closing) {
                    workspace->finishJob(result, error);
                }
            }, scratch);
    });
    return workspace;
}
